/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights
 * reserved. SPDX-License-Identifier: LicenseRef-NvidiaProprietary
 *
 * NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
 * property and proprietary rights in and to this material, related
 * documentation and any modifications thereto. Any use, reproduction,
 * disclosure or distribution of this material and related documentation
 * without an express license agreement from NVIDIA CORPORATION or
 * its affiliates is strictly prohibited.
 */

#include "row_comparator.hpp"
#include "short_circuit.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/llvm/expression_compiler.hpp>

#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Type.h>

#include <cstdint>
#include <limits>
#include <string>

namespace dbcompiler {

namespace {

// Howard Hinnant's civil-from-days algorithm, matching nvrtc/datetime.cuh. DATE values are signed
// int32 epoch days; the intermediate arithmetic is int64 so dates before 1970 and the full input
// range are handled without overflow.
llvm::Value* emit_year_from_epoch_days(llvm::IRBuilder<>& builder, llvm::Value* epoch_days)
{
  llvm::LLVMContext& context = builder.getContext();
  llvm::Type* i64_type       = llvm::Type::getInt64Ty(context);
  llvm::Value* days          = builder.CreateSExt(epoch_days, i64_type, "date_days_i64");
  llvm::Value* z =
    builder.CreateAdd(days, llvm::ConstantInt::get(i64_type, 719468), "civil_days_from_origin");

  llvm::Value* adjusted_negative_z =
    builder.CreateSub(z, llvm::ConstantInt::get(i64_type, 146096), "civil_negative_era_adjustment");
  llvm::Value* era_numerator = builder.CreateSelect(
    builder.CreateICmpSGE(z, llvm::ConstantInt::get(i64_type, 0), "civil_nonnegative"),
    z,
    adjusted_negative_z,
    "civil_era_numerator");
  llvm::Value* era =
    builder.CreateSDiv(era_numerator, llvm::ConstantInt::get(i64_type, 146097), "civil_era");
  llvm::Value* day_of_era = builder.CreateSub(
    z, builder.CreateMul(era, llvm::ConstantInt::get(i64_type, 146097)), "civil_day_of_era");

  llvm::Value* year_of_era_numerator = builder.CreateSub(
    day_of_era, builder.CreateUDiv(day_of_era, llvm::ConstantInt::get(i64_type, 1460)));
  year_of_era_numerator = builder.CreateAdd(
    year_of_era_numerator, builder.CreateUDiv(day_of_era, llvm::ConstantInt::get(i64_type, 36524)));
  year_of_era_numerator =
    builder.CreateSub(year_of_era_numerator,
                      builder.CreateUDiv(day_of_era, llvm::ConstantInt::get(i64_type, 146096)));
  llvm::Value* year_of_era = builder.CreateUDiv(
    year_of_era_numerator, llvm::ConstantInt::get(i64_type, 365), "civil_year_of_era");
  llvm::Value* year = builder.CreateAdd(
    year_of_era, builder.CreateMul(era, llvm::ConstantInt::get(i64_type, 400)), "civil_year");

  llvm::Value* day_of_year = builder.CreateSub(
    day_of_era,
    builder.CreateAdd(
      builder.CreateSub(builder.CreateMul(llvm::ConstantInt::get(i64_type, 365), year_of_era),
                        builder.CreateUDiv(year_of_era, llvm::ConstantInt::get(i64_type, 100))),
      builder.CreateUDiv(year_of_era, llvm::ConstantInt::get(i64_type, 4))),
    "civil_day_of_year");
  llvm::Value* month_prime = builder.CreateUDiv(
    builder.CreateAdd(builder.CreateMul(llvm::ConstantInt::get(i64_type, 5), day_of_year),
                      llvm::ConstantInt::get(i64_type, 2)),
    llvm::ConstantInt::get(i64_type, 153),
    "civil_month_prime");
  llvm::Value* month = builder.CreateSelect(
    builder.CreateICmpULT(
      month_prime, llvm::ConstantInt::get(i64_type, 10), "civil_month_before_january"),
    builder.CreateAdd(month_prime, llvm::ConstantInt::get(i64_type, 3)),
    builder.CreateSub(month_prime, llvm::ConstantInt::get(i64_type, 9)),
    "civil_month");
  llvm::Value* january_or_february = builder.CreateZExt(
    builder.CreateICmpULE(month, llvm::ConstantInt::get(i64_type, 2), "civil_january_or_february"),
    i64_type);
  return builder.CreateAdd(year, january_or_february, "date_year");
}

int64_t decimal_scale_factor(int64_t exponent)
{
  DBCOMPILER_EXPECTS(exponent >= 0 && exponent <= 18,
                     "decimal scale-factor exponent must be between 0 and 18");
  int64_t factor = 1;
  for (int64_t decimal_place = 0; decimal_place < exponent; ++decimal_place) {
    factor *= 10;
  }
  return factor;
}

}  // namespace

ExpressionCompiler::ExpressionCompiler(llvm::IRBuilder<>& builder, DualIndexAccess const& access)
  : builder_{builder}, default_access_{&access}
{
}

ExpressionCompiler::ExpressionCompiler(llvm::IRBuilder<>& builder,
                                       DualIndexAccess const& left_access,
                                       DualIndexAccess const& right_access)
  : builder_{builder}, left_access_{&left_access}, right_access_{&right_access}
{
}

ExpressionCompiler::ExpressionCompiler(llvm::IRBuilder<>& builder,
                                       DualIndexAccess const& left_access,
                                       DualIndexAccess const& right_access,
                                       ExpressionInputSide override_side,
                                       SizeType override_column_idx,
                                       llvm::Value* override_value)
  : builder_{builder},
    left_access_{&left_access},
    right_access_{&right_access},
    column_value_override_{ColumnValueOverride{override_side, override_column_idx, override_value}}
{
  DBCOMPILER_EXPECTS(override_side != ExpressionInputSide::unscoped,
                     "join column value override must select left or right");
  DBCOMPILER_EXPECTS(override_value != nullptr, "join column value override must not be null");
}

llvm::Value* ExpressionCompiler::compile(Expression const& expr)
{
  expr.accept(*this);
  return result_;
}

llvm::Value* ExpressionCompiler::overridden_column_value(ColumnRefExpression const& node) const
{
  if (!column_value_override_.has_value() || node.input_side() != column_value_override_->side ||
      node.column_idx() != column_value_override_->column_idx) {
    return nullptr;
  }
  return column_value_override_->value;
}

void ExpressionCompiler::visit(LiteralExpression const& node)
{
  auto& context = builder_.getContext();
  switch (node.type().type_id()) {
    case DataType::INT32:
      result_ = llvm::ConstantInt::getSigned(llvm::Type::getInt32Ty(context), node.value());
      break;
    case DataType::INT64:
      result_ = llvm::ConstantInt::getSigned(llvm::Type::getInt64Ty(context), node.int64_value());
      break;
    case DataType::DATE:
      // DATE is stored as int32 days since epoch, so the constant materializes as i32.
      result_ = llvm::ConstantInt::getSigned(llvm::Type::getInt32Ty(context), node.date_value());
      break;
    case DataType::DECIMAL64:
      // DECIMAL64 is stored as a raw int64; the scale lives on the literal's DataType and
      // is not part of the IR value. Two operands with matching scales produce a result
      // whose scale follows the BinaryExpression::result_type rules without any rescaling at
      // the IR level.
      result_ =
        llvm::ConstantInt::getSigned(llvm::Type::getInt64Ty(context), node.decimal64_value());
      break;
    default:
      throw NotImplementedError{
        "ExpressionCompiler: LiteralExpression of this type not supported in v1"};
  }
}

DualIndexAccess const& ExpressionCompiler::resolve_access(ColumnRefExpression const& node) const
{
  switch (node.input_side()) {
    case ExpressionInputSide::unscoped:
      DBCOMPILER_EXPECTS(default_access_ != nullptr,
                         "join residual column references must explicitly select left or right");
      return *default_access_;
    case ExpressionInputSide::left:
      DBCOMPILER_EXPECTS(left_access_ != nullptr,
                         "left-scoped column reference is only valid in a join residual");
      return *left_access_;
    case ExpressionInputSide::right:
      DBCOMPILER_EXPECTS(right_access_ != nullptr,
                         "right-scoped column reference is only valid in a join residual");
      return *right_access_;
  }
  return *default_access_;
}

void ExpressionCompiler::visit(ColumnRefExpression const& node)
{
  result_ = overridden_column_value(node);
  if (result_ == nullptr) { result_ = resolve_access(node).emit_column_data(builder_, node); }
  // BOOL columns use one byte in tables, while conditions use i1 inside generated fragments.
  if (node.type().type_id() == DataType::BOOL) {
    result_ = builder_.CreateICmpNE(
      result_, llvm::ConstantInt::get(result_->getType(), 0), "bool_column_value");
  }
}

ExpressionCompiler::StringOperand ExpressionCompiler::compile_string_operand(
  Expression const& expression)
{
  if (LiteralExpression const* literal = dynamic_cast<LiteralExpression const*>(&expression)) {
    DBCOMPILER_EXPECTS(literal->type().type_id() == DataType::STRING,
                       "string operation received a non-STRING literal");
    return StringOperand{.literal_value = &literal->string_value()};
  }

  if (SubstringExpression const* substring =
        dynamic_cast<SubstringExpression const*>(&expression)) {
    return emit_substring(*substring);
  }

  ColumnRefExpression const* column = dynamic_cast<ColumnRefExpression const*>(&expression);
  DBCOMPILER_EXPECTS(
    column != nullptr,
    "STRING expressions currently support only column references, literals, and substrings",
    NotImplementedError);
  DBCOMPILER_EXPECTS(column->type().type_id() == DataType::STRING,
                     "string operation received a non-STRING column");
  DualIndexAccess const& access = resolve_access(*column);
  return StringOperand{.word            = access.emit_column_data(builder_, *column),
                       .varlen_slot_ptr = access.emit_column_varlen_slot_ptr(builder_, *column)};
}

void ExpressionCompiler::reject_view_layout(StringOperand const& operand, char const* operation)
{
  DBCOMPILER_EXPECTS(operand.layout != StringLayout::view,
                     "STRING expression cannot be consumed directly by " + std::string{operation} +
                       "; project it into a column first",
                     NotImplementedError);
}

// Returns a normal inline string word containing up to six bytes of `source`, starting at
// zero-based `start_byte`. The low 16 bits hold `result_length`. The remaining bits hold the string
// bytes and unused capacity is zero.
llvm::Value* ExpressionCompiler::emit_substring_inline_word(StringOperand const& source,
                                                            llvm::Value* source_length,
                                                            llvm::Value* result_length,
                                                            int32_t start_byte)
{
  llvm::LLVMContext& context      = builder_.getContext();
  llvm::Type* i32_type            = llvm::Type::getInt32Ty(context);
  llvm::Type* i64_type            = llvm::Type::getInt64Ty(context);
  llvm::PointerType* pointer_type = llvm::PointerType::get(context, /*AddrSpace=*/0);
  llvm::Function* function        = builder_.GetInsertBlock()->getParent();

  auto emit_inline_source_bytes = [&]() -> llvm::Value* {
    // A start at or past the inline capacity leaves nothing to take.
    // Otherwise, the bytes sit above the 16-bit length. A short source already holds its bytes in
    // the word, so a shift suffices.
    return start_byte >= string_inline_max_bytes
             ? llvm::ConstantInt::get(i64_type, 0)
             : builder_.CreateLShr(source.word,
                                   llvm::ConstantInt::get(i64_type, 16 + 8 * start_byte),
                                   "substring_inline_bytes");
  };

  // inline_word = ((bytes & byte_mask) << 16) | result_length
  auto emit_inline_word = [&](llvm::Value* bytes) -> llvm::Value* {
    llvm::Value* inline_length = builder_.CreateSelect(
      builder_.CreateICmpULT(result_length,
                             llvm::ConstantInt::get(i64_type, string_inline_max_bytes)),
      result_length,
      llvm::ConstantInt::get(i64_type, string_inline_max_bytes),
      "substring_inline_length");
    llvm::Value* byte_mask = builder_.CreateSub(
      builder_.CreateShl(llvm::ConstantInt::get(i64_type, 1),
                         builder_.CreateMul(inline_length, llvm::ConstantInt::get(i64_type, 8))),
      llvm::ConstantInt::get(i64_type, 1),
      "substring_byte_mask");
    return builder_.CreateOr(builder_.CreateShl(builder_.CreateAnd(bytes, byte_mask),
                                                llvm::ConstantInt::get(i64_type, 16)),
                             result_length,
                             "substring_inline_word");
  };

  if (source.layout == StringLayout::inline_only) {
    return emit_inline_word(emit_inline_source_bytes());
  }

  llvm::BasicBlock* short_block = llvm::BasicBlock::Create(context, "substring_short", function);
  llvm::BasicBlock* long_block  = llvm::BasicBlock::Create(context, "substring_long", function);
  llvm::BasicBlock* merge_block = llvm::BasicBlock::Create(context, "substring_merge", function);
  // checks source_length <= 6
  llvm::Value* is_short = builder_.CreateICmpULE(
    source_length, llvm::ConstantInt::get(i64_type, string_inline_max_bytes), "substring_is_short");
  builder_.CreateCondBr(is_short, short_block, long_block);

  // canonical source with a short source for a particular row
  builder_.SetInsertPoint(short_block);
  llvm::Value* from_short = emit_inline_source_bytes();
  builder_.CreateBr(merge_block);

  // A long source is read from its varlen slot with aligned 32-bit loads: the slot starts 4-byte
  // aligned and spans `align4(length)` bytes, so word indices are clamped to the slot and never
  // read past it. The requested bytes begin at a compile-time byte offset within the first word, so
  // realigning them is a constant funnel shift across at most three loaded words, all in registers.
  builder_.SetInsertPoint(long_block);
  llvm::Value* varlen =
    builder_.CreateLoad(pointer_type, source.varlen_slot_ptr, "substring_varlen");
  llvm::Value* offset =
    builder_.CreateLShr(source.word, llvm::ConstantInt::get(i64_type, 16), "substring_offset");
  llvm::Value* slot_words =
    builder_.CreateInBoundsGEP(llvm::Type::getInt8Ty(context), varlen, offset, "substring_slot");
  // Highest word index inside the source string's padded slot.
  llvm::Value* last_word_idx = builder_.CreateLShr(
    builder_.CreateAdd(source_length, llvm::ConstantInt::get(i64_type, 3)), 2, "substring_words");
  last_word_idx = builder_.CreateSub(
    last_word_idx, llvm::ConstantInt::get(i64_type, 1), "substring_last_word_idx");
  int32_t const first_word_idx = start_byte / 4;
  int32_t const shift_bits     = 8 * (start_byte % 4);
  auto load_word               = [&](int32_t relative_idx) -> llvm::Value* {
    llvm::Value* wanted_idx = llvm::ConstantInt::get(i64_type, first_word_idx + relative_idx);
    llvm::Value* clamped_idx =
      builder_.CreateSelect(builder_.CreateICmpULT(wanted_idx, last_word_idx),
                            wanted_idx,
                            last_word_idx,
                            "substring_word_idx");
    return builder_.CreateLoad(
      i32_type,
      builder_.CreateInBoundsGEP(i32_type, slot_words, clamped_idx, "substring_word_ptr"),
      "substring_word");
  };
  llvm::Value* word0 = load_word(0);
  llvm::Value* word1 = load_word(1);
  llvm::Value* low   = word0;
  llvm::Value* high  = word1;
  if (shift_bits != 0) {
    // Funnel shift: the low output word takes the tail of word0 and the head of word1, and the high
    // output word takes the tail of word1 and the head of word2.
    llvm::Value* word2   = load_word(2);
    llvm::Value* shift   = llvm::ConstantInt::get(i32_type, shift_bits);
    llvm::Value* inverse = llvm::ConstantInt::get(i32_type, 32 - shift_bits);
    low                  = builder_.CreateOr(
      builder_.CreateLShr(word0, shift), builder_.CreateShl(word1, inverse), "substring_low_word");
    high = builder_.CreateOr(
      builder_.CreateLShr(word1, shift), builder_.CreateShl(word2, inverse), "substring_high_word");
  }
  llvm::Value* from_long = builder_.CreateOr(
    builder_.CreateZExt(low, i64_type),
    builder_.CreateShl(builder_.CreateZExt(high, i64_type), llvm::ConstantInt::get(i64_type, 32)),
    "substring_varlen_bytes");
  builder_.CreateBr(merge_block);

  builder_.SetInsertPoint(merge_block);
  llvm::PHINode* bytes = builder_.CreatePHI(i64_type, 2, "substring_bytes");
  bytes->addIncoming(from_short, short_block);
  bytes->addIncoming(from_long, long_block);
  return emit_inline_word(bytes);
}

ExpressionCompiler::StringOperand ExpressionCompiler::emit_substring(
  SubstringExpression const& node)
{
  StringOperand const source = compile_string_operand(node.child());
  DBCOMPILER_EXPECTS(source.literal_value == nullptr,
                     "substring of a STRING literal is not supported; write the literal directly",
                     NotImplementedError);
  reject_view_layout(source, "substring");

  llvm::LLVMContext& context = builder_.getContext();
  llvm::Type* i64_type       = llvm::Type::getInt64Ty(context);
  int32_t const start_byte   = node.start() - 1;

  // result_length = min(length, max(source_length - start_byte, 0))
  llvm::Value* source_length = builder_.CreateAnd(
    source.word, llvm::ConstantInt::get(i64_type, 0xFFFFu), "substring_source_length");
  llvm::Value* start_value = llvm::ConstantInt::get(i64_type, start_byte);
  llvm::Value* available = builder_.CreateSelect(builder_.CreateICmpUGT(source_length, start_value),
                                                 builder_.CreateSub(source_length, start_value),
                                                 llvm::ConstantInt::get(i64_type, 0),
                                                 "substring_available");
  llvm::Value* requested = llvm::ConstantInt::get(i64_type, node.length());
  llvm::Value* result_length = builder_.CreateSelect(
    builder_.CreateICmpULT(available, requested), available, requested, "substring_length");

  llvm::Value* inline_word =
    emit_substring_inline_word(source, source_length, result_length, start_byte);
  if (node.result_always_inline()) {
    return StringOperand{.word            = inline_word,
                         .varlen_slot_ptr = source.varlen_slot_ptr,
                         .layout          = StringLayout::inline_only};
  }

  // A result that may exceed the inline limit stays a view into the source bytes.
  // When length <= 6, the upper 48 bits contain inline bytes.
  // When length > 6, the upper 48 bits contain an offset into the source varlen buffer.
  llvm::Value* view_word = builder_.CreateOr(
    builder_.CreateShl(
      builder_.CreateAdd(builder_.CreateLShr(source.word, llvm::ConstantInt::get(i64_type, 16)),
                         start_value),
      llvm::ConstantInt::get(i64_type, 16)),
    result_length,
    "substring_view_word");
  llvm::Value* is_inline = builder_.CreateICmpULE(
    result_length, llvm::ConstantInt::get(i64_type, string_inline_max_bytes), "substring_fits");
  // TODO: Would it lead to better performance if we use branches instead of a branchless select?
  return StringOperand{
    .word            = builder_.CreateSelect(is_inline, inline_word, view_word, "substring_word"),
    .varlen_slot_ptr = source.varlen_slot_ptr,
    .layout          = StringLayout::view};
}

void ExpressionCompiler::visit(SubstringExpression const& node)
{ result_ = emit_substring(node).word; }

llvm::Value* ExpressionCompiler::emit_string_column_literal_equal(StringOperand const& column,
                                                                  std::string const& literal)
{
  llvm::LLVMContext& context = builder_.getContext();
  llvm::Type* i8_type        = llvm::Type::getInt8Ty(context);
  llvm::Type* i64_type       = llvm::Type::getInt64Ty(context);
  uint64_t const length      = literal.size();

  if (length <= 6) {
    uint64_t packed_literal = length;
    for (uint64_t byte_idx = 0; byte_idx < length; ++byte_idx) {
      packed_literal |= static_cast<uint64_t>(static_cast<uint8_t>(literal[byte_idx]))
                        << (16 + 8 * byte_idx);
    }
    unsigned int const meaningful_bits = 16 + 8 * static_cast<unsigned int>(length);
    uint64_t const mask      = meaningful_bits == 64 ? std::numeric_limits<uint64_t>::max()
                                                     : (uint64_t{1} << meaningful_bits) - 1;
    llvm::Value* masked_word = builder_.CreateAnd(
      column.word, llvm::ConstantInt::get(i64_type, mask), "string_literal_masked");
    return builder_.CreateICmpEQ(
      masked_word, llvm::ConstantInt::get(i64_type, packed_literal), "string_literal_equal");
  }

  llvm::Function* function       = builder_.GetInsertBlock()->getParent();
  llvm::BasicBlock* length_block = builder_.GetInsertBlock();
  llvm::BasicBlock* compare_block =
    llvm::BasicBlock::Create(context, "string_literal_compare", function);
  llvm::BasicBlock* mismatch_block =
    llvm::BasicBlock::Create(context, "string_literal_mismatch", function);
  llvm::BasicBlock* merge_block =
    llvm::BasicBlock::Create(context, "string_literal_merge", function);

  llvm::Value* input_length =
    builder_.CreateAnd(column.word, llvm::ConstantInt::get(i64_type, 0xFFFFu), "string_length");
  builder_.CreateCondBr(
    builder_.CreateICmpEQ(
      input_length, llvm::ConstantInt::get(i64_type, length), "string_literal_length_equal"),
    compare_block,
    merge_block);

  builder_.SetInsertPoint(compare_block);
  llvm::PointerType* pointer_type = llvm::PointerType::get(context, /*AddrSpace=*/0);
  llvm::Value* varlen = builder_.CreateLoad(pointer_type, column.varlen_slot_ptr, "string_varlen");
  llvm::Value* offset =
    builder_.CreateLShr(column.word, llvm::ConstantInt::get(i64_type, 16), "string_offset");
  llvm::Value* chars       = builder_.CreateInBoundsGEP(i8_type, varlen, offset, "string_chars");
  llvm::Value* bytes_equal = emit_short_circuit_and_terms(
    builder_,
    length,
    mismatch_block,
    "string_literal_next_byte",
    [&](std::size_t byte_idx) -> llvm::Value* {
      llvm::Value* input_byte = builder_.CreateLoad(
        i8_type,
        builder_.CreateInBoundsGEP(
          i8_type, chars, llvm::ConstantInt::get(i64_type, byte_idx), "string_byte_ptr"),
        "string_byte");
      return builder_.CreateICmpEQ(
        input_byte,
        llvm::ConstantInt::get(i8_type, static_cast<uint8_t>(literal[byte_idx])),
        "string_byte_equal");
    });
  llvm::BasicBlock* compare_end_block = builder_.GetInsertBlock();
  builder_.CreateCondBr(bytes_equal, merge_block, mismatch_block);

  builder_.SetInsertPoint(mismatch_block);
  builder_.CreateBr(merge_block);

  builder_.SetInsertPoint(merge_block);
  llvm::PHINode* equal =
    builder_.CreatePHI(llvm::Type::getInt1Ty(context), 3, "string_literal_equal");
  equal->addIncoming(llvm::ConstantInt::getFalse(context), length_block);
  equal->addIncoming(llvm::ConstantInt::getTrue(context), compare_end_block);
  equal->addIncoming(llvm::ConstantInt::getFalse(context), mismatch_block);
  return equal;
}

llvm::Value* ExpressionCompiler::emit_string_equal(BinaryExpression const& node)
{
  StringOperand left  = compile_string_operand(node.left());
  StringOperand right = compile_string_operand(node.right());
  reject_view_layout(left, "string equality");
  reject_view_layout(right, "string equality");
  if (left.literal_value != nullptr && right.literal_value != nullptr) {
    return llvm::ConstantInt::getBool(builder_.getContext(),
                                      *left.literal_value == *right.literal_value);
  }
  if (left.literal_value != nullptr) {
    return emit_string_column_literal_equal(right, *left.literal_value);
  }
  if (right.literal_value != nullptr) {
    return emit_string_column_literal_equal(left, *right.literal_value);
  }

  llvm::Module* module         = builder_.GetInsertBlock()->getParent()->getParent();
  llvm::Function* equal_helper = emit_string_column_equal(*module);
  return builder_.CreateCall(equal_helper,
                             {left.word, left.varlen_slot_ptr, right.word, right.varlen_slot_ptr},
                             "string_equal");
}

llvm::Value* ExpressionCompiler::emit_string_contains(BinaryExpression const& node)
{
  StringOperand haystack = compile_string_operand(node.left());
  StringOperand pattern  = compile_string_operand(node.right());
  reject_view_layout(haystack, "contains");
  DBCOMPILER_EXPECTS(pattern.literal_value != nullptr,
                     "STRING CONTAINS requires a literal pattern",
                     NotImplementedError);
  std::string const& pattern_value = *pattern.literal_value;
  if (haystack.literal_value != nullptr) {
    return llvm::ConstantInt::getBool(
      builder_.getContext(), haystack.literal_value->find(pattern_value) != std::string::npos);
  }
  if (pattern_value.empty()) { return llvm::ConstantInt::getTrue(builder_.getContext()); }

  llvm::LLVMContext& context     = builder_.getContext();
  llvm::Type* i8_type            = llvm::Type::getInt8Ty(context);
  llvm::Type* i64_type           = llvm::Type::getInt64Ty(context);
  llvm::Function* function       = builder_.GetInsertBlock()->getParent();
  llvm::BasicBlock* length_block = builder_.GetInsertBlock();
  llvm::BasicBlock* choose_block = llvm::BasicBlock::Create(context, "contains_choose", function);
  llvm::BasicBlock* short_loop   = llvm::BasicBlock::Create(context, "contains_short", function);
  llvm::BasicBlock* short_next = llvm::BasicBlock::Create(context, "contains_short_next", function);
  llvm::BasicBlock* long_setup = llvm::BasicBlock::Create(context, "contains_long_setup", function);
  llvm::BasicBlock* long_loop  = llvm::BasicBlock::Create(context, "contains_long", function);
  llvm::BasicBlock* long_next  = llvm::BasicBlock::Create(context, "contains_long_next", function);
  llvm::BasicBlock* merge_block = llvm::BasicBlock::Create(context, "contains_merge", function);

  llvm::Value* input_length =
    builder_.CreateAnd(haystack.word, llvm::ConstantInt::get(i64_type, 0xFFFFu), "contains_length");
  llvm::Value* pattern_length = llvm::ConstantInt::get(i64_type, pattern_value.size());
  llvm::Value* last_start = builder_.CreateSub(input_length, pattern_length, "contains_last_start");
  builder_.CreateCondBr(builder_.CreateICmpUGE(input_length, pattern_length, "contains_can_match"),
                        choose_block,
                        merge_block);

  builder_.SetInsertPoint(choose_block);
  builder_.CreateCondBr(
    builder_.CreateICmpULE(input_length, llvm::ConstantInt::get(i64_type, 6), "contains_is_short"),
    short_loop,
    long_setup);

  builder_.SetInsertPoint(short_loop);
  llvm::PHINode* short_start = builder_.CreatePHI(i64_type, 2, "contains_short_start");
  short_start->addIncoming(llvm::ConstantInt::get(i64_type, 0), choose_block);
  llvm::Value* short_matches = emit_short_circuit_and_terms(
    builder_,
    pattern_value.size(),
    short_next,
    "contains_short_next_byte",
    [&](std::size_t pattern_idx) -> llvm::Value* {
      llvm::Value* byte_idx = builder_.CreateAdd(
        short_start, llvm::ConstantInt::get(i64_type, pattern_idx), "contains_short_byte_idx");
      llvm::Value* bit_idx = builder_.CreateAdd(
        llvm::ConstantInt::get(i64_type, 16),
        builder_.CreateMul(
          byte_idx, llvm::ConstantInt::get(i64_type, 8), "contains_short_bit_offset"),
        "contains_short_bit_idx");
      llvm::Value* input_byte =
        builder_.CreateTrunc(builder_.CreateLShr(haystack.word, bit_idx), i8_type, "contains_byte");
      return builder_.CreateICmpEQ(
        input_byte,
        llvm::ConstantInt::get(i8_type, static_cast<uint8_t>(pattern_value[pattern_idx])),
        "contains_byte_equal");
    });
  llvm::BasicBlock* short_match_block = builder_.GetInsertBlock();
  builder_.CreateCondBr(short_matches, merge_block, short_next);

  builder_.SetInsertPoint(short_next);
  llvm::Value* short_start_next = builder_.CreateAdd(
    short_start, llvm::ConstantInt::get(i64_type, 1), "contains_short_start_next");
  short_start->addIncoming(short_start_next, short_next);
  builder_.CreateCondBr(
    builder_.CreateICmpULE(short_start_next, last_start, "contains_short_has_next"),
    short_loop,
    merge_block);

  builder_.SetInsertPoint(long_setup);
  llvm::PointerType* pointer_type = llvm::PointerType::get(context, /*AddrSpace=*/0);
  llvm::Value* varlen =
    builder_.CreateLoad(pointer_type, haystack.varlen_slot_ptr, "contains_varlen");
  llvm::Value* offset =
    builder_.CreateLShr(haystack.word, llvm::ConstantInt::get(i64_type, 16), "contains_offset");
  llvm::Value* chars = builder_.CreateInBoundsGEP(i8_type, varlen, offset, "contains_chars");
  builder_.CreateBr(long_loop);

  builder_.SetInsertPoint(long_loop);
  llvm::PHINode* long_start = builder_.CreatePHI(i64_type, 2, "contains_long_start");
  long_start->addIncoming(llvm::ConstantInt::get(i64_type, 0), long_setup);
  llvm::Value* long_matches = emit_short_circuit_and_terms(
    builder_,
    pattern_value.size(),
    long_next,
    "contains_long_next_byte",
    [&](std::size_t pattern_idx) -> llvm::Value* {
      llvm::Value* byte_idx = builder_.CreateAdd(
        long_start, llvm::ConstantInt::get(i64_type, pattern_idx), "contains_long_byte_idx");
      llvm::Value* input_byte = builder_.CreateLoad(
        i8_type, builder_.CreateInBoundsGEP(i8_type, chars, byte_idx), "contains_byte");
      return builder_.CreateICmpEQ(
        input_byte,
        llvm::ConstantInt::get(i8_type, static_cast<uint8_t>(pattern_value[pattern_idx])),
        "contains_byte_equal");
    });
  llvm::BasicBlock* long_match_block = builder_.GetInsertBlock();
  builder_.CreateCondBr(long_matches, merge_block, long_next);

  builder_.SetInsertPoint(long_next);
  llvm::Value* long_start_next =
    builder_.CreateAdd(long_start, llvm::ConstantInt::get(i64_type, 1), "contains_long_start_next");
  long_start->addIncoming(long_start_next, long_next);
  builder_.CreateCondBr(
    builder_.CreateICmpULE(long_start_next, last_start, "contains_long_has_next"),
    long_loop,
    merge_block);

  builder_.SetInsertPoint(merge_block);
  llvm::PHINode* contains =
    builder_.CreatePHI(llvm::Type::getInt1Ty(context), 5, "string_contains");
  contains->addIncoming(llvm::ConstantInt::getFalse(context), length_block);
  contains->addIncoming(llvm::ConstantInt::getTrue(context), short_match_block);
  contains->addIncoming(llvm::ConstantInt::getFalse(context), short_next);
  contains->addIncoming(llvm::ConstantInt::getTrue(context), long_match_block);
  contains->addIncoming(llvm::ConstantInt::getFalse(context), long_next);
  return contains;
}

llvm::Value* ExpressionCompiler::emit_string_starts_with(BinaryExpression const& node)
{
  StringOperand input  = compile_string_operand(node.left());
  StringOperand prefix = compile_string_operand(node.right());
  reject_view_layout(input, "starts_with");
  DBCOMPILER_EXPECTS(prefix.literal_value != nullptr,
                     "STRING STARTS_WITH requires a literal prefix",
                     NotImplementedError);
  std::string const& prefix_value = *prefix.literal_value;
  if (input.literal_value != nullptr) {
    return llvm::ConstantInt::getBool(builder_.getContext(),
                                      input.literal_value->starts_with(prefix_value));
  }
  if (prefix_value.empty()) { return llvm::ConstantInt::getTrue(builder_.getContext()); }

  llvm::LLVMContext& context     = builder_.getContext();
  llvm::Type* i8_type            = llvm::Type::getInt8Ty(context);
  llvm::Type* i64_type           = llvm::Type::getInt64Ty(context);
  llvm::Function* function       = builder_.GetInsertBlock()->getParent();
  llvm::BasicBlock* length_block = builder_.GetInsertBlock();
  llvm::BasicBlock* choose_block =
    llvm::BasicBlock::Create(context, "starts_with_choose", function);
  llvm::BasicBlock* short_block = llvm::BasicBlock::Create(context, "starts_with_short", function);
  llvm::BasicBlock* short_mismatch_block =
    llvm::BasicBlock::Create(context, "starts_with_short_mismatch", function);
  llvm::BasicBlock* long_block = llvm::BasicBlock::Create(context, "starts_with_long", function);
  llvm::BasicBlock* long_mismatch_block =
    llvm::BasicBlock::Create(context, "starts_with_long_mismatch", function);
  llvm::BasicBlock* merge_block = llvm::BasicBlock::Create(context, "starts_with_merge", function);

  llvm::Value* input_length =
    builder_.CreateAnd(input.word, llvm::ConstantInt::get(i64_type, 0xFFFFu), "starts_with_length");
  llvm::Value* prefix_length = llvm::ConstantInt::get(i64_type, prefix_value.size());
  builder_.CreateCondBr(
    builder_.CreateICmpUGE(input_length, prefix_length, "starts_with_can_match"),
    choose_block,
    merge_block);

  builder_.SetInsertPoint(choose_block);
  builder_.CreateCondBr(
    builder_.CreateICmpULE(
      input_length, llvm::ConstantInt::get(i64_type, 6), "starts_with_is_short"),
    short_block,
    long_block);

  builder_.SetInsertPoint(short_block);
  llvm::Value* short_matches = emit_short_circuit_and_terms(
    builder_,
    prefix_value.size(),
    short_mismatch_block,
    "starts_with_short_next_byte",
    [&](std::size_t prefix_idx) -> llvm::Value* {
      llvm::Value* bit_idx = builder_.CreateAdd(llvm::ConstantInt::get(i64_type, 16),
                                                llvm::ConstantInt::get(i64_type, 8 * prefix_idx),
                                                "starts_with_short_bit_idx");
      llvm::Value* input_byte =
        builder_.CreateTrunc(builder_.CreateLShr(input.word, bit_idx), i8_type, "starts_with_byte");
      return builder_.CreateICmpEQ(
        input_byte,
        llvm::ConstantInt::get(i8_type, static_cast<uint8_t>(prefix_value[prefix_idx])),
        "starts_with_byte_equal");
    });
  llvm::BasicBlock* short_match_block = builder_.GetInsertBlock();
  builder_.CreateCondBr(short_matches, merge_block, short_mismatch_block);

  builder_.SetInsertPoint(short_mismatch_block);
  builder_.CreateBr(merge_block);

  builder_.SetInsertPoint(long_block);
  llvm::PointerType* pointer_type = llvm::PointerType::get(context, /*AddrSpace=*/0);
  llvm::Value* varlen =
    builder_.CreateLoad(pointer_type, input.varlen_slot_ptr, "starts_with_varlen");
  llvm::Value* offset =
    builder_.CreateLShr(input.word, llvm::ConstantInt::get(i64_type, 16), "starts_with_offset");
  llvm::Value* chars = builder_.CreateInBoundsGEP(i8_type, varlen, offset, "starts_with_chars");
  llvm::Value* long_matches = emit_short_circuit_and_terms(
    builder_,
    prefix_value.size(),
    long_mismatch_block,
    "starts_with_long_next_byte",
    [&](std::size_t prefix_idx) -> llvm::Value* {
      llvm::Value* input_byte = builder_.CreateLoad(
        i8_type,
        builder_.CreateInBoundsGEP(
          i8_type, chars, llvm::ConstantInt::get(i64_type, prefix_idx), "starts_with_byte_ptr"),
        "starts_with_byte");
      return builder_.CreateICmpEQ(
        input_byte,
        llvm::ConstantInt::get(i8_type, static_cast<uint8_t>(prefix_value[prefix_idx])),
        "starts_with_byte_equal");
    });
  llvm::BasicBlock* long_match_block = builder_.GetInsertBlock();
  builder_.CreateCondBr(long_matches, merge_block, long_mismatch_block);

  builder_.SetInsertPoint(long_mismatch_block);
  builder_.CreateBr(merge_block);

  builder_.SetInsertPoint(merge_block);
  llvm::PHINode* starts_with =
    builder_.CreatePHI(llvm::Type::getInt1Ty(context), 5, "string_starts_with");
  starts_with->addIncoming(llvm::ConstantInt::getFalse(context), length_block);
  starts_with->addIncoming(llvm::ConstantInt::getTrue(context), short_match_block);
  starts_with->addIncoming(llvm::ConstantInt::getFalse(context), short_mismatch_block);
  starts_with->addIncoming(llvm::ConstantInt::getTrue(context), long_match_block);
  starts_with->addIncoming(llvm::ConstantInt::getFalse(context), long_mismatch_block);
  return starts_with;
}

llvm::Value* ExpressionCompiler::emit_string_ends_with(BinaryExpression const& node)
{
  StringOperand input  = compile_string_operand(node.left());
  StringOperand suffix = compile_string_operand(node.right());
  reject_view_layout(input, "ends_with");
  DBCOMPILER_EXPECTS(suffix.literal_value != nullptr,
                     "STRING ENDS_WITH requires a literal suffix",
                     NotImplementedError);
  std::string const& suffix_value = *suffix.literal_value;
  if (input.literal_value != nullptr) {
    return llvm::ConstantInt::getBool(builder_.getContext(),
                                      input.literal_value->ends_with(suffix_value));
  }
  if (suffix_value.empty()) { return llvm::ConstantInt::getTrue(builder_.getContext()); }

  llvm::LLVMContext& context     = builder_.getContext();
  llvm::Type* i8_type            = llvm::Type::getInt8Ty(context);
  llvm::Type* i64_type           = llvm::Type::getInt64Ty(context);
  llvm::Function* function       = builder_.GetInsertBlock()->getParent();
  llvm::BasicBlock* length_block = builder_.GetInsertBlock();
  llvm::BasicBlock* choose_block = llvm::BasicBlock::Create(context, "ends_with_choose", function);
  llvm::BasicBlock* short_block  = llvm::BasicBlock::Create(context, "ends_with_short", function);
  llvm::BasicBlock* short_mismatch_block =
    llvm::BasicBlock::Create(context, "ends_with_short_mismatch", function);
  llvm::BasicBlock* long_block = llvm::BasicBlock::Create(context, "ends_with_long", function);
  llvm::BasicBlock* long_mismatch_block =
    llvm::BasicBlock::Create(context, "ends_with_long_mismatch", function);
  llvm::BasicBlock* merge_block = llvm::BasicBlock::Create(context, "ends_with_merge", function);

  llvm::Value* input_length =
    builder_.CreateAnd(input.word, llvm::ConstantInt::get(i64_type, 0xFFFFu), "ends_with_length");
  llvm::Value* suffix_length = llvm::ConstantInt::get(i64_type, suffix_value.size());
  llvm::Value* suffix_start =
    builder_.CreateSub(input_length, suffix_length, "ends_with_suffix_start");
  builder_.CreateCondBr(builder_.CreateICmpUGE(input_length, suffix_length, "ends_with_can_match"),
                        choose_block,
                        merge_block);

  builder_.SetInsertPoint(choose_block);
  builder_.CreateCondBr(
    builder_.CreateICmpULE(input_length, llvm::ConstantInt::get(i64_type, 6), "ends_with_is_short"),
    short_block,
    long_block);

  builder_.SetInsertPoint(short_block);
  llvm::Value* short_matches = emit_short_circuit_and_terms(
    builder_,
    suffix_value.size(),
    short_mismatch_block,
    "ends_with_short_next_byte",
    [&](std::size_t suffix_idx) -> llvm::Value* {
      llvm::Value* byte_idx = builder_.CreateAdd(
        suffix_start, llvm::ConstantInt::get(i64_type, suffix_idx), "ends_with_short_byte_idx");
      llvm::Value* bit_idx = builder_.CreateAdd(
        llvm::ConstantInt::get(i64_type, 16),
        builder_.CreateMul(
          byte_idx, llvm::ConstantInt::get(i64_type, 8), "ends_with_short_bit_offset"),
        "ends_with_short_bit_idx");
      llvm::Value* input_byte =
        builder_.CreateTrunc(builder_.CreateLShr(input.word, bit_idx), i8_type, "ends_with_byte");
      return builder_.CreateICmpEQ(
        input_byte,
        llvm::ConstantInt::get(i8_type, static_cast<uint8_t>(suffix_value[suffix_idx])),
        "ends_with_byte_equal");
    });
  llvm::BasicBlock* short_match_block = builder_.GetInsertBlock();
  builder_.CreateCondBr(short_matches, merge_block, short_mismatch_block);

  builder_.SetInsertPoint(short_mismatch_block);
  builder_.CreateBr(merge_block);

  builder_.SetInsertPoint(long_block);
  llvm::PointerType* pointer_type = llvm::PointerType::get(context, /*AddrSpace=*/0);
  llvm::Value* varlen =
    builder_.CreateLoad(pointer_type, input.varlen_slot_ptr, "ends_with_varlen");
  llvm::Value* offset =
    builder_.CreateLShr(input.word, llvm::ConstantInt::get(i64_type, 16), "ends_with_offset");
  llvm::Value* chars = builder_.CreateInBoundsGEP(i8_type, varlen, offset, "ends_with_chars");
  llvm::Value* suffix_chars =
    builder_.CreateInBoundsGEP(i8_type, chars, suffix_start, "ends_with_suffix_chars");
  llvm::Value* long_matches = emit_short_circuit_and_terms(
    builder_,
    suffix_value.size(),
    long_mismatch_block,
    "ends_with_long_next_byte",
    [&](std::size_t suffix_idx) -> llvm::Value* {
      llvm::Value* input_byte =
        builder_.CreateLoad(i8_type,
                            builder_.CreateInBoundsGEP(i8_type,
                                                       suffix_chars,
                                                       llvm::ConstantInt::get(i64_type, suffix_idx),
                                                       "ends_with_byte_ptr"),
                            "ends_with_byte");
      return builder_.CreateICmpEQ(
        input_byte,
        llvm::ConstantInt::get(i8_type, static_cast<uint8_t>(suffix_value[suffix_idx])),
        "ends_with_byte_equal");
    });
  llvm::BasicBlock* long_match_block = builder_.GetInsertBlock();
  builder_.CreateCondBr(long_matches, merge_block, long_mismatch_block);

  builder_.SetInsertPoint(long_mismatch_block);
  builder_.CreateBr(merge_block);

  builder_.SetInsertPoint(merge_block);
  llvm::PHINode* ends_with =
    builder_.CreatePHI(llvm::Type::getInt1Ty(context), 5, "string_ends_with");
  ends_with->addIncoming(llvm::ConstantInt::getFalse(context), length_block);
  ends_with->addIncoming(llvm::ConstantInt::getTrue(context), short_match_block);
  ends_with->addIncoming(llvm::ConstantInt::getFalse(context), short_mismatch_block);
  ends_with->addIncoming(llvm::ConstantInt::getTrue(context), long_match_block);
  ends_with->addIncoming(llvm::ConstantInt::getFalse(context), long_mismatch_block);
  return ends_with;
}

void ExpressionCompiler::visit(BinaryExpression const& node)
{
  // LOGICAL_AND / LOGICAL_OR short-circuit: the RHS subtree is only emitted on the path
  // where the LHS does not already determine the result. The arithmetic / comparison ops
  // below evaluate both children unconditionally.
  if (node.op() == BinaryOperator::LOGICAL_AND || node.op() == BinaryOperator::LOGICAL_OR) {
    auto& context     = builder_.getContext();
    auto* int1_ty     = llvm::Type::getInt1Ty(context);
    bool const is_and = node.op() == BinaryOperator::LOGICAL_AND;

    // Evaluate LHS in the current block. Sub-expressions (e.g. IS NULL) may create their
    // own basic blocks and leave the insert point on a different block, so capture the
    // post-LHS block as the phi predecessor for the short-circuit path.
    node.left().accept(*this);
    auto* lhs           = result_;
    auto* lhs_end_block = builder_.GetInsertBlock();

    auto* func           = lhs_end_block->getParent();
    auto* eval_rhs_block = llvm::BasicBlock::Create(context, is_and ? "and_rhs" : "or_rhs", func);
    auto* merge_block = llvm::BasicBlock::Create(context, is_and ? "and_merge" : "or_merge", func);

    // AND short-circuits to false when LHS is false; OR short-circuits to true when LHS
    // is true. CondBr's true/false destinations select which side evaluates RHS.
    if (is_and) {
      builder_.CreateCondBr(lhs, eval_rhs_block, merge_block);
    } else {
      builder_.CreateCondBr(lhs, merge_block, eval_rhs_block);
    }

    // RHS may itself create blocks; capture its terminal block as the second phi
    // predecessor.
    builder_.SetInsertPoint(eval_rhs_block);
    node.right().accept(*this);
    auto* rhs           = result_;
    auto* rhs_end_block = builder_.GetInsertBlock();
    builder_.CreateBr(merge_block);

    builder_.SetInsertPoint(merge_block);
    auto* phi = builder_.CreatePHI(int1_ty, /*NumReservedValues=*/2, is_and ? "and" : "or");
    auto* short_circuit_value =
      is_and ? llvm::ConstantInt::getFalse(context) : llvm::ConstantInt::getTrue(context);
    phi->addIncoming(short_circuit_value, lhs_end_block);
    phi->addIncoming(rhs, rhs_end_block);
    result_ = phi;
    return;
  }

  if (node.op() == BinaryOperator::CONTAINS) {
    result_ = emit_string_contains(node);
    return;
  }
  if (node.op() == BinaryOperator::STARTS_WITH) {
    result_ = emit_string_starts_with(node);
    return;
  }
  if (node.op() == BinaryOperator::ENDS_WITH) {
    result_ = emit_string_ends_with(node);
    return;
  }
  if ((node.op() == BinaryOperator::EQUAL || node.op() == BinaryOperator::NOT_EQUAL) &&
      node.left().type().type_id() == DataType::STRING) {
    llvm::Value* equal = emit_string_equal(node);
    result_ = node.op() == BinaryOperator::EQUAL ? equal : builder_.CreateNot(equal, "string_neq");
    return;
  }

  node.left().accept(*this);
  auto* lhs = result_;
  node.right().accept(*this);
  auto* rhs = result_;

  switch (node.op()) {
    case BinaryOperator::ADD: result_ = builder_.CreateAdd(lhs, rhs, "add"); break;
    case BinaryOperator::SUB: result_ = builder_.CreateSub(lhs, rhs, "sub"); break;
    case BinaryOperator::MUL: result_ = builder_.CreateMul(lhs, rhs, "mul"); break;
    case BinaryOperator::DIV: result_ = builder_.CreateSDiv(lhs, rhs, "div"); break;
    case BinaryOperator::GREATER: result_ = builder_.CreateICmpSGT(lhs, rhs, "gt"); break;
    case BinaryOperator::LESS: result_ = builder_.CreateICmpSLT(lhs, rhs, "lt"); break;
    case BinaryOperator::GREATER_EQUAL: result_ = builder_.CreateICmpSGE(lhs, rhs, "gte"); break;
    case BinaryOperator::LESS_EQUAL: result_ = builder_.CreateICmpSLE(lhs, rhs, "lte"); break;
    case BinaryOperator::EQUAL: result_ = builder_.CreateICmpEQ(lhs, rhs, "eq"); break;
    case BinaryOperator::NOT_EQUAL: result_ = builder_.CreateICmpNE(lhs, rhs, "neq"); break;
    case BinaryOperator::LOGICAL_AND:
    case BinaryOperator::LOGICAL_OR:
      // Handled above via short-circuit emission.
      break;
    case BinaryOperator::CONTAINS: break;     // Handled above as a STRING operation.
    case BinaryOperator::STARTS_WITH: break;  // Handled above as a STRING operation.
    case BinaryOperator::ENDS_WITH: break;    // Handled above as a STRING operation.
  }
}

void ExpressionCompiler::visit(CastExpression const& node)
{
  node.child().accept(*this);
  llvm::LLVMContext& context         = builder_.getContext();
  llvm::Type* i64_type               = llvm::Type::getInt64Ty(context);
  DataType::TypeId const source_type = node.child().type().type_id();
  llvm::Value* raw_value = source_type == DataType::INT32
                             ? builder_.CreateSExt(result_, i64_type, "cast_decimal_i64")
                             : result_;
  int32_t const source_scale =
    source_type == DataType::DECIMAL64 ? node.child().type().scale() : int32_t{0};
  int64_t const scale_delta = int64_t{node.type().scale()} - int64_t{source_scale};
  if (scale_delta > 0) {
    result_ =
      builder_.CreateMul(raw_value,
                         llvm::ConstantInt::getSigned(i64_type, decimal_scale_factor(scale_delta)),
                         "cast_decimal_rescale_up");
    return;
  }
  if (scale_delta < 0) {
    result_ = builder_.CreateSDiv(
      raw_value,
      llvm::ConstantInt::getSigned(i64_type, decimal_scale_factor(-scale_delta)),
      "cast_decimal_rescale_down");
    return;
  }
  result_ = raw_value;
}

void ExpressionCompiler::visit(IfThenElseExpression const& node)
{
  // The branches are separate basic blocks so only the selected expression is evaluated. This is
  // observable for expressions that perform memory accesses or contain their own short-circuit
  // control flow, and matches SQL CASE/IF semantics rather than LLVM select semantics.
  node.condition().accept(*this);
  llvm::Value* condition                = result_;
  llvm::BasicBlock* condition_end_block = builder_.GetInsertBlock();
  llvm::Function* function              = condition_end_block->getParent();
  llvm::LLVMContext& context            = builder_.getContext();
  llvm::BasicBlock* then_block          = llvm::BasicBlock::Create(context, "if_then", function);
  llvm::BasicBlock* else_block          = llvm::BasicBlock::Create(context, "if_else", function);
  llvm::BasicBlock* merge_block         = llvm::BasicBlock::Create(context, "if_merge", function);
  builder_.CreateCondBr(condition, then_block, else_block);

  builder_.SetInsertPoint(then_block);
  node.then_expression().accept(*this);
  llvm::Value* then_value          = result_;
  llvm::BasicBlock* then_end_block = builder_.GetInsertBlock();
  builder_.CreateBr(merge_block);

  builder_.SetInsertPoint(else_block);
  node.else_expression().accept(*this);
  llvm::Value* else_value          = result_;
  llvm::BasicBlock* else_end_block = builder_.GetInsertBlock();
  builder_.CreateBr(merge_block);

  builder_.SetInsertPoint(merge_block);
  llvm::PHINode* selected_value =
    builder_.CreatePHI(then_value->getType(), /*NumReservedValues=*/2, "if_result");
  selected_value->addIncoming(then_value, then_end_block);
  selected_value->addIncoming(else_value, else_end_block);
  result_ = selected_value;
}

void ExpressionCompiler::visit(UnaryExpression const& node)
{
  if (node.op() == UnaryOperator::YEAR) {
    node.child().accept(*this);
    result_ = emit_year_from_epoch_days(builder_, result_);
    return;
  }

  // IS NULL on a derived expression has different SQL semantics (any input NULL
  // propagates) and is not implemented.
  auto const* column_ref = dynamic_cast<ColumnRefExpression const*>(&node.child());
  if (column_ref == nullptr) {
    throw NotImplementedError{"IS NULL / IS NOT NULL is only supported on column references"};
  }

  // The scalar override is a non-nullable key value. Otherwise the access strategy computes
  // whether the current row is valid (not null).
  llvm::Value* is_valid =
    overridden_column_value(*column_ref) != nullptr
      ? llvm::ConstantInt::getTrue(builder_.getContext())
      : resolve_access(*column_ref).emit_column_validity(builder_, *column_ref);
  switch (node.op()) {
    case UnaryOperator::IS_NOT_NULL: result_ = is_valid; break;
    case UnaryOperator::IS_NULL: result_ = builder_.CreateNot(is_valid, "is_null"); break;
    case UnaryOperator::YEAR: break;  // Handled above as a DATE operation.
  }
}

}  // namespace dbcompiler
