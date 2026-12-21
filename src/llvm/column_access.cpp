/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "types.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/llvm/column_access.hpp>
#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/plan/expression.hpp>

#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Type.h>

#include <cstdint>
#include <optional>
#include <string>
#include <utility>

namespace dbcompiler {

llvm::StructType* column_layout_struct_type(llvm::LLVMContext& context)
{
  auto* ptr_ty       = llvm::PointerType::get(context, /*AddrSpace=*/0);
  auto* i32_ty       = llvm::Type::getInt32Ty(context);
  auto* i64_ty       = llvm::Type::getInt64Ty(context);
  unsigned const len = column_layout_max_slots;
  // Metadata is 24 bytes: reference, bit width, reserved padding, and codec-specific data.
  auto* meta_ty = llvm::StructType::get(context, {i64_ty, i32_ty, i32_ty, i64_ty});
  return llvm::StructType::get(context,
                               {llvm::ArrayType::get(ptr_ty, len),
                                llvm::ArrayType::get(i32_ty, len),
                                llvm::ArrayType::get(meta_ty, len),
                                i32_ty});
}

namespace {

/// Loads the FOR metadata {packed.min_val (i64), packed.bit_width (i32)}.
std::pair<llvm::Value*, llvm::Value*> load_comp_metadata(llvm::IRBuilder<>& builder,
                                                         llvm::Value* cols,
                                                         unsigned slot_idx)
{
  auto& context   = builder.getContext();
  auto* i32_ty    = llvm::Type::getInt32Ty(context);
  auto* i64_ty    = llvm::Type::getInt64Ty(context);
  auto* layout_ty = column_layout_struct_type(context);
  auto* zero      = llvm::ConstantInt::get(i32_ty, 0);
  auto* one       = llvm::ConstantInt::get(i32_ty, 1);
  auto* two       = llvm::ConstantInt::get(i32_ty, 2);
  auto* slot      = llvm::ConstantInt::get(i32_ty, slot_idx);

  // comp_metadata is struct field 2
  // min_val = comp_metadata[slot_idx].packed.min_val (0)
  auto* min_ptr =
    builder.CreateInBoundsGEP(layout_ty, cols, {zero, two, slot, zero}, "comp_min_ptr");
  auto* min_val = builder.CreateLoad(i64_ty, min_ptr, "comp_min_val");
  // bit_width = comp_metadata[slot_idx].packed.bit_width (1)
  auto* bit_width_ptr =
    builder.CreateInBoundsGEP(layout_ty, cols, {zero, two, slot, one}, "comp_bit_width_ptr");
  auto* bit_width = builder.CreateLoad(i32_ty, bit_width_ptr, "comp_bit_width");
  return {min_val, bit_width};
}

/// Unpacks an unsigned bit-packed residual as i64. FOR and LINEAR decoders share this layout.
/// A zero-width residual returns zero without reading the empty payload.
llvm::Value* emit_bitpacked_residual(llvm::IRBuilder<>& builder,
                                     llvm::Value* packed_base,
                                     llvm::Value* idx,
                                     llvm::Value* bit_width,
                                     bool is_wide)
{
  auto& context = builder.getContext();
  auto* i32_ty  = llvm::Type::getInt32Ty(context);
  auto* i64_ty  = llvm::Type::getInt64Ty(context);
  auto* func    = builder.GetInsertBlock()->getParent();

  auto const i64 = [&](std::int64_t value) { return llvm::ConstantInt::get(i64_ty, value); };

  // bit_width == 0 means every value equals its reference and the packed region is empty.
  // Short-circuit before any load so a zero-payload constant column is never dereferenced.
  auto* bit_width_is_zero =
    builder.CreateICmpEQ(bit_width, llvm::ConstantInt::get(i32_ty, 0), "fbp_bit_width_is_zero");
  auto* entry_block  = builder.GetInsertBlock();
  auto* decode_block = llvm::BasicBlock::Create(context, "fbp_decode", func);
  // The third-word block only exists for the i64 path. The i32 path never needs it.
  auto* third_block = is_wide ? llvm::BasicBlock::Create(context, "fbp_third_word", func) : nullptr;
  auto* merge_block = llvm::BasicBlock::Create(context, "fbp_merge", func);
  builder.CreateCondBr(bit_width_is_zero, merge_block, decode_block);

  // decode_block: the low two 32-bit words cover a delta of up to 63 bits at any in-word offset.
  builder.SetInsertPoint(decode_block);
  // bit_start = idx * bit_width
  auto* idx64       = builder.CreateZExt(idx, i64_ty, "fbp_idx64");
  auto* bit_width64 = builder.CreateZExt(bit_width, i64_ty, "fbp_bit_width64");
  auto* bit_start   = builder.CreateMul(idx64, bit_width64, "fbp_bit_start");
  // word_idx = bit_start >> 5
  auto* word_idx = builder.CreateLShr(bit_start, i64(5), "fbp_word_idx");
  // bit_in_word = bit_start & 31
  auto* bit_in_word = builder.CreateAnd(bit_start, i64(31), "fbp_bit_in_word");
  // word0 = packed_base[word_idx]
  auto* word0_ptr = builder.CreateInBoundsGEP(i32_ty, packed_base, word_idx, "fbp_word0_ptr");
  auto* word0     = builder.CreateLoad(i32_ty, word0_ptr, "fbp_word0");
  // word1 = packed_base[word_idx + 1]
  auto* word_idx_1 = builder.CreateAdd(word_idx, i64(1), "fbp_word_idx_1");
  auto* word1_ptr  = builder.CreateInBoundsGEP(i32_ty, packed_base, word_idx_1, "fbp_word1_ptr");
  auto* word1      = builder.CreateLoad(i32_ty, word1_ptr, "fbp_word1");
  // low_shifted = (word0 | (word1 << 32)) >> bit_in_word
  auto* word0_64    = builder.CreateZExt(word0, i64_ty, "fbp_word0_64");
  auto* word1_64    = builder.CreateZExt(word1, i64_ty, "fbp_word1_64");
  auto* word1_hi    = builder.CreateShl(word1_64, i64(32), "fbp_word1_hi");
  auto* low_pair    = builder.CreateOr(word0_64, word1_hi, "fbp_low_pair");
  auto* low_shifted = builder.CreateLShr(low_pair, bit_in_word, "fbp_low_shifted");

  llvm::Value* with_third = nullptr;
  if (is_wide) {
    // carried_bits = 64 - bit_in_word
    auto* carried_bits = builder.CreateSub(i64(64), bit_in_word, "fbp_carried_bits");
    // A 64-bit delta wider than the low pair's valid bits pulls its high bits from the third word.
    // needs_third = bit_width > carried_bits
    auto* needs_third = builder.CreateICmpUGT(bit_width64, carried_bits, "fbp_needs_third");
    builder.CreateCondBr(needs_third, third_block, merge_block);

    // third_block: bit_in_word is in [1, 31] when reached, so carried_bits is in [33, 63] and the
    // shift stays in range.
    builder.SetInsertPoint(third_block);
    // word2_hi = packed_base[word_idx + 2] << carried_bits
    auto* word_idx_2 = builder.CreateAdd(word_idx, i64(2), "fbp_word_idx_2");
    auto* word2_ptr  = builder.CreateInBoundsGEP(i32_ty, packed_base, word_idx_2, "fbp_word2_ptr");
    auto* word2      = builder.CreateLoad(i32_ty, word2_ptr, "fbp_word2");
    auto* word2_64   = builder.CreateZExt(word2, i64_ty, "fbp_word2_64");
    auto* word2_hi   = builder.CreateShl(word2_64, carried_bits, "fbp_word2_hi");
    // with_third = low_shifted | word2_hi
    with_third = builder.CreateOr(low_shifted, word2_hi, "fbp_with_third");
    builder.CreateBr(merge_block);
  } else {
    // i32: a <=32-bit delta always fits in the low two words, so go straight to the merge.
    builder.CreateBr(merge_block);
  }

  // merge_block: pick the raw field from whichever path ran and mask it to bit_width.
  builder.SetInsertPoint(merge_block);
  auto* raw_delta = builder.CreatePHI(i64_ty, is_wide ? 3 : 2, "fbp_raw_delta");
  raw_delta->addIncoming(i64(0), entry_block);
  raw_delta->addIncoming(low_shifted, decode_block);
  if (is_wide) { raw_delta->addIncoming(with_third, third_block); }

  // bit_width_ge_64 = bit_width >= 64
  // Effectively only when bit_width == 64
  auto* bit_width64_merge = builder.CreateZExt(bit_width, i64_ty, "fbp_bit_width64_merge");
  auto* bit_width_ge_64 =
    builder.CreateICmpUGE(bit_width, llvm::ConstantInt::get(i32_ty, 64), "fbp_bit_width_ge_64");
  // mask = bit_width_ge_64 ? -1 : ((1 << bit_width) - 1)
  auto* safe_shift  = builder.CreateAnd(bit_width64_merge, i64(63), "fbp_safe_shift");
  auto* one_shifted = builder.CreateShl(i64(1), safe_shift, "fbp_one_shifted");
  auto* mask_small  = builder.CreateSub(one_shifted, i64(1), "fbp_mask_small");
  auto* mask        = builder.CreateSelect(bit_width_ge_64, i64(-1), mask_small, "fbp_mask");
  // delta = raw_delta & mask
  return builder.CreateAnd(raw_delta, mask, "fbp_delta");
}

/// Decodes a FOR-bitpacked i32 or i64 value as `min_val + residual`.
llvm::Value* emit_for_bitpack_decode(llvm::IRBuilder<>& builder,
                                     llvm::Value* packed_base,
                                     llvm::Value* idx,
                                     llvm::Value* min_val,
                                     llvm::Value* bit_width,
                                     llvm::Type* elem_ty)
{
  auto& context = builder.getContext();
  auto* i32_ty  = llvm::Type::getInt32Ty(context);
  auto* i64_ty  = llvm::Type::getInt64Ty(context);
  // The FOR-bitpack codec only encodes 32-bit and 64-bit values, so only those element types
  // decode.
  DBCOMPILER_EXPECTS(elem_ty == i32_ty || elem_ty == i64_ty,
                     "FOR-bitpack decode supports only 32-bit and 64-bit element types",
                     NotImplementedError);

  // Only an i64 delta can cross a third 32-bit word.
  bool const is_wide = (elem_ty == i64_ty);
  llvm::Value* delta = emit_bitpacked_residual(builder, packed_base, idx, bit_width, is_wide);
  // full = min_val + delta
  auto* full = builder.CreateAdd(min_val, delta, "fbp_full");
  if (is_wide) { return full; }
  return builder.CreateTrunc(full, elem_ty, "fbp_value");
}

/// Runtime parameters for LINEAR.
struct LinearParams {
  llvm::Value* intercept;  ///< i64: b in `a * row + b`.
  llvm::Value* bit_width;  ///< i32: bits per packed residual; 0 for an exactly linear column.
  llvm::Value* slope;      ///< i64: a in `a * row + b`.
};

/// Loads LINEAR parameters from the LLVM `ColumnLayout` mirror.
LinearParams load_linear_metadata(llvm::IRBuilder<>& builder, llvm::Value* cols, unsigned slot_idx)
{
  auto& context   = builder.getContext();
  auto* i32_ty    = llvm::Type::getInt32Ty(context);
  auto* i64_ty    = llvm::Type::getInt64Ty(context);
  auto* layout_ty = column_layout_struct_type(context);
  auto* zero      = llvm::ConstantInt::get(i32_ty, 0);
  auto* one       = llvm::ConstantInt::get(i32_ty, 1);
  auto* two       = llvm::ConstantInt::get(i32_ty, 2);
  auto* three     = llvm::ConstantInt::get(i32_ty, 3);
  auto* slot      = llvm::ConstantInt::get(i32_ty, slot_idx);

  auto* intercept_ptr =
    builder.CreateInBoundsGEP(layout_ty, cols, {zero, two, slot, zero}, "lin_intercept_ptr");
  auto* bit_width_ptr =
    builder.CreateInBoundsGEP(layout_ty, cols, {zero, two, slot, one}, "lin_bit_width_ptr");
  auto* slope_ptr =
    builder.CreateInBoundsGEP(layout_ty, cols, {zero, two, slot, three}, "lin_slope_ptr");
  return {builder.CreateLoad(i64_ty, intercept_ptr, "lin_intercept"),
          builder.CreateLoad(i32_ty, bit_width_ptr, "lin_bit_width"),
          builder.CreateLoad(i64_ty, slope_ptr, "lin_slope")};
}

/// Decodes a LINEAR i32 or i64 value as `slope * row_idx + intercept + residual`.
llvm::Value* emit_linear_decode(llvm::IRBuilder<>& builder,
                                llvm::Value* payload_base,
                                llvm::Value* residual_idx,
                                llvm::Value* row_idx,
                                LinearParams const& params,
                                llvm::Type* elem_ty)
{
  auto& context = builder.getContext();
  auto* i32_ty  = llvm::Type::getInt32Ty(context);
  auto* i64_ty  = llvm::Type::getInt64Ty(context);
  DBCOMPILER_EXPECTS(elem_ty == i32_ty || elem_ty == i64_ty,
                     "LINEAR decode supports only 32-bit and 64-bit element types",
                     NotImplementedError);
  bool const is_wide = (elem_ty == i64_ty);

  llvm::Value* residual =
    emit_bitpacked_residual(builder, payload_base, residual_idx, params.bit_width, is_wide);

  auto* idx64     = builder.CreateZExt(row_idx, i64_ty, "lin_idx64");
  auto* scaled    = builder.CreateMul(params.slope, idx64, "lin_scaled");
  auto* reference = builder.CreateAdd(scaled, params.intercept, "lin_reference");
  // value = reference + residual, at the element's own width: a 32-bit column's line is evaluated
  // in 64 bits but wraps at 32, so it is narrowed before the residual is added.
  if (is_wide) { return builder.CreateAdd(reference, residual, "lin_value"); }
  auto* reference32 = builder.CreateTrunc(reference, i32_ty, "lin_reference32");
  auto* residual32  = builder.CreateTrunc(residual, i32_ty, "lin_residual32");
  return builder.CreateAdd(reference32, residual32, "lin_value");
}

}  // namespace

DualIndexAccess::DualIndexAccess(llvm::Value* cols,
                                 llvm::Value* shared_base,
                                 llvm::Value* local_idx,
                                 llvm::Value* global_idx,
                                 std::vector<std::optional<AccessPlan>> access_plans)
  : cols_{cols},
    shared_base_{shared_base},
    local_idx_{local_idx},
    global_idx_{global_idx},
    access_plans_{std::move(access_plans)}
{
  // A column needs at least one slot, so the plan count bounds the slot count from below. The
  // exact assignment is `make_slot_map`'s to check; routing validity itself is established by
  // `resolve_access`, which is the only way to build a plan.
  DBCOMPILER_EXPECTS(access_plans_.size() <= column_layout_max_slots,
                     "DualIndexAccess: plan count exceeds column_layout_max_slots");
}

AccessPlan const& DualIndexAccess::column_plan(SizeType column_idx) const
{
  DBCOMPILER_EXPECTS(column_idx < access_plans_.size(),
                     "DualIndexAccess: column reference has no access plan");
  std::optional<AccessPlan> const& plan = access_plans_[column_idx];
  // An unreadable column may pass through, but generated code cannot reference it.
  DBCOMPILER_EXPECTS(plan.has_value(),
                     "DualIndexAccess: no generated read exists for the shape of column " +
                       std::to_string(column_idx) +
                       "; materialize it before the operator that reads it",
                     NotImplementedError);
  return *plan;
}

llvm::Value* DualIndexAccess::emit_slot_value(llvm::IRBuilder<>& builder,
                                              SlotAccess const& slot_access,
                                              llvm::Type* elem_ty) const
{
  auto& context   = builder.getContext();
  auto* ptr_ty    = llvm::PointerType::get(context, /*AddrSpace=*/0);
  auto* i32_ty    = llvm::Type::getInt32Ty(context);
  auto* i8_ty     = llvm::Type::getInt8Ty(context);
  auto* layout_ty = column_layout_struct_type(context);
  auto* zero      = llvm::ConstantInt::get(i32_ty, 0);
  auto* slot      = llvm::ConstantInt::get(i32_ty, slot_access.slot_idx);

  llvm::Value* base_ptr = nullptr;
  llvm::Value* row_idx  = nullptr;
  if (slot_access.preloaded) {
    // base_ptr = shared_base + (cols->shared_offset[slot_idx] & ~column_layout_alias_flag).
    // 0: struct object, 1: .shared_offset, slot: [slot_idx].
    auto* one = llvm::ConstantInt::get(i32_ty, 1);
    auto* off_ptr =
      builder.CreateInBoundsGEP(layout_ty, cols_, {zero, one, slot}, "shared_off_ptr");
    auto* off_raw = builder.CreateLoad(i32_ty, off_ptr, "shared_off_raw");
    auto* off     = builder.CreateAnd(
      off_raw, llvm::ConstantInt::get(i32_ty, ~column_layout_alias_flag), "shared_off");
    base_ptr = builder.CreateInBoundsGEP(i8_ty, shared_base_, off, "preload_base");
    row_idx  = local_idx_;
  } else {
    // base_ptr = cols->buffer_ptr[slot_idx].
    // 0: struct object, 0: .buffer_ptr, slot: [slot_idx].
    auto* slot_ptr =
      builder.CreateInBoundsGEP(layout_ty, cols_, {zero, zero, slot}, "global_slot_ptr");
    base_ptr = builder.CreateLoad(ptr_ty, slot_ptr, "global_data_ptr");
    row_idx  = global_idx_;
  }

  switch (slot_access.codec) {
    case CodecKind::plain: {
      auto* elem_ptr = builder.CreateInBoundsGEP(elem_ty, base_ptr, row_idx, "col_elem_ptr");
      return builder.CreateLoad(elem_ty, elem_ptr, "col_value");
    }
    case CodecKind::for_bitpack: {
      auto const metadata = load_comp_metadata(builder, cols_, slot_access.slot_idx);
      return emit_for_bitpack_decode(
        builder, base_ptr, row_idx, metadata.first, metadata.second, elem_ty);
    }
    case CodecKind::linear: {
      LinearParams const params = load_linear_metadata(builder, cols_, slot_access.slot_idx);
      return emit_linear_decode(builder, base_ptr, row_idx, global_idx_, params, elem_ty);
    }
    case CodecKind::rle:
    case CodecKind::delta_bitpack: break;
  }
  throw NotImplementedError{"DualIndexAccess: unsupported slot codec"};
}

llvm::Value* DualIndexAccess::emit_column_data(llvm::IRBuilder<>& builder,
                                               ColumnRefExpression const& column_ref_expr) const
{
  // CASE and short-circuit expressions may switch to a block where a previous value is
  // undefined. Reuse only along the current evaluation path. A builder positioned before the end
  // of its block may also sit ahead of a cached value's definition, so reuse only while appending.
  bool const appending = builder.GetInsertPoint() == builder.GetInsertBlock()->end();
  if (!appending || builder.GetInsertBlock() != row_values_block_) { row_values_.clear(); }
  for (RowValue const& cached : row_values_) {
    if (cached.column_idx == column_ref_expr.column_idx() &&
        cached.type == column_ref_expr.type()) {
      return cached.value;
    }
  }
  llvm::Value* value = load_column_data(builder, column_ref_expr);
  // A decode can branch internally, but every path rejoins at this block. Values available
  // before the decode still dominate subsequent reads here.
  row_values_block_ = builder.GetInsertBlock();
  row_values_.push_back({column_ref_expr.column_idx(), column_ref_expr.type(), value});
  return value;
}

llvm::Value* DualIndexAccess::load_column_data(llvm::IRBuilder<>& builder,
                                               ColumnRefExpression const& column_ref_expr) const
{
  DBCOMPILER_EXPECTS(
    !column_ref_expr.type().nullable() || column_ref_expr.type().type_id() == DataType::FLOAT64,
    "DualIndexAccess: nullable column loads require FLOAT64",
    NotImplementedError);

  auto& context       = builder.getContext();
  llvm::Type* elem_ty = column_ref_expr.type().type_id() == DataType::BOOL
                          ? llvm::Type::getInt8Ty(context)
                          : fixed_width_llvm_type(context, column_ref_expr.type());
  auto* ptr_ty        = llvm::PointerType::get(context, /*AddrSpace=*/0);
  auto* i32_ty        = llvm::Type::getInt32Ty(context);
  auto* i64_ty        = llvm::Type::getInt64Ty(context);
  auto* layout_ty     = column_layout_struct_type(context);

  SizeType const column_idx = column_ref_expr.column_idx();
  AccessPlan const& plan    = column_plan(column_idx);

  if (plan.route == AccessRoute::direct) {
    // Plain column: the value lives in the data slot.
    return emit_slot_value(builder, plan.row_slot, elem_ty);
  } else {
    // Position-list-backed column: read the i32 value index from the position-list slot, then
    // gather the value from the uncompressed data buffer in global memory.
    llvm::Value* value_index = emit_slot_value(builder, plan.row_slot, i32_ty);
    // data_ptr = cols->buffer_ptr[plan.data_slot]
    // 0: struct object, 0: .buffer_ptr, data_slot: [plan.data_slot].
    auto* zero      = llvm::ConstantInt::get(i32_ty, 0);
    auto* data_slot = llvm::ConstantInt::get(i32_ty, plan.data_slot);
    auto* data_slot_ptr =
      builder.CreateInBoundsGEP(layout_ty, cols_, {zero, zero, data_slot}, "dict_data_slot_ptr");
    auto* data_ptr = builder.CreateLoad(ptr_ty, data_slot_ptr, "dict_data_ptr");
    // value = data_ptr[value_index]
    // Value indices are unsigned, but CreateInBoundsGEP treats all indices as signed integers, so
    // widen with zext before the GEP (which sign-extends its index).
    auto* value_index64 = builder.CreateZExt(value_index, i64_ty, "dict_value_index64");
    auto* value_ptr = builder.CreateInBoundsGEP(elem_ty, data_ptr, value_index64, "dict_value_ptr");
    return builder.CreateLoad(elem_ty, value_ptr, "dict_value");
  }
}

llvm::Value* DualIndexAccess::emit_column_physical_row_index(
  llvm::IRBuilder<>& builder, ColumnRefExpression const& column_ref_expr) const
{
  AccessPlan const& plan = column_plan(column_ref_expr.column_idx());
  if (plan.route == AccessRoute::gather_pos_list) {
    llvm::Type* i32_ty = llvm::Type::getInt32Ty(builder.getContext());
    return emit_slot_value(builder, plan.row_slot, i32_ty);
  }

  DBCOMPILER_EXPECTS(plan.row_slot.codec == CodecKind::plain,
                     "DualIndexAccess: physical row requested for a compressed data buffer",
                     NotImplementedError);
  return global_idx_;
}

llvm::Value* DualIndexAccess::emit_column_varlen_slot_ptr(
  llvm::IRBuilder<>& builder, ColumnRefExpression const& column_ref_expr) const
{
  DBCOMPILER_EXPECTS(column_ref_expr.type().type_id() == DataType::STRING,
                     "DualIndexAccess: varlen base requested for a non-STRING column");

  AccessPlan const& plan = column_plan(column_ref_expr.column_idx());
  // Never turn `no_slot` into an i32 GEP index: its 0xFFFFFFFF bit pattern would address
  // buffer_ptr[-1].
  DBCOMPILER_EXPECTS(plan.varlen_slot != no_slot,
                     "DualIndexAccess: STRING column has no varlen slot");

  auto& context   = builder.getContext();
  auto* i32_ty    = llvm::Type::getInt32Ty(context);
  auto* layout_ty = column_layout_struct_type(context);
  auto* zero      = llvm::ConstantInt::get(i32_ty, 0);
  auto* slot      = llvm::ConstantInt::get(i32_ty, plan.varlen_slot);

  // varlen_slot_ptr = &cols->buffer_ptr[plan.varlen_slot]
  // 0: struct object, 0: .buffer_ptr, slot: [plan.varlen_slot].
  return builder.CreateInBoundsGEP(layout_ty, cols_, {zero, zero, slot}, "str_varlen_slot_ptr");
}

llvm::Value* DualIndexAccess::emit_column_validity(llvm::IRBuilder<>& builder,
                                                   ColumnRefExpression const& column_ref_expr) const
{
  SizeType const column_idx = column_ref_expr.column_idx();
  AccessPlan const& plan    = column_plan(column_idx);

  // A column whose type is not nullable owns no validity slot, so there is nothing to load and
  // every row is valid. Returning the constant here is not just an optimization: `no_slot` as a
  // GEP index would address `buffer_ptr[-1]` and read the bytes in front of the layout object.
  // Nullability is read off the slot assignment rather than the expression's type, because the
  // slot exists only if the *table* column is nullable and a caller may reference it through a
  // non-nullable ColumnRefExpression.
  if (plan.validity_slot == no_slot) {
    return llvm::ConstantInt::get(llvm::Type::getInt1Ty(builder.getContext()), 1);
  }

  auto& context   = builder.getContext();
  auto* int1_ty   = llvm::Type::getInt1Ty(context);
  auto* int8_ty   = llvm::Type::getInt8Ty(context);
  auto* i32_ty    = llvm::Type::getInt32Ty(context);
  auto* ptr_ty    = llvm::PointerType::get(context, /*AddrSpace=*/0);
  auto* layout_ty = column_layout_struct_type(context);

  // validity_ptr = cols->buffer_ptr[plan.validity_slot]
  auto* zero = llvm::ConstantInt::get(i32_ty, 0);
  auto* slot = llvm::ConstantInt::get(i32_ty, plan.validity_slot);
  auto* validity_slot_ptr =
    builder.CreateInBoundsGEP(layout_ty, cols_, {zero, zero, slot}, "validity_slot_ptr");
  auto* validity_ptr = builder.CreateLoad(ptr_ty, validity_slot_ptr, "validity_ptr");

  // A null pointer means the column has no materialized mask -- all rows are valid by convention.
  auto* null_ptr = llvm::ConstantPointerNull::get(ptr_ty);
  auto* has_mask = builder.CreateICmpNE(validity_ptr, null_ptr, "has_mask");

  // Resolve the physical row before branching. A positioned column's validity covers the
  // underlying data, so it uses the same decoded position-list entry as a value gather.
  llvm::Value* validity_row_idx = plan.route == AccessRoute::gather_pos_list
                                    ? emit_slot_value(builder, plan.row_slot, i32_ty)
                                    : global_idx_;

  // Block layout: (current block) -> {check_validity, no_mask} -> merge.
  auto* func          = builder.GetInsertBlock()->getParent();
  auto* check_block   = llvm::BasicBlock::Create(context, "check_validity", func);
  auto* no_mask_block = llvm::BasicBlock::Create(context, "no_mask", func);
  auto* merge_block   = llvm::BasicBlock::Create(context, "validity_merge", func);

  builder.CreateCondBr(has_mask, check_block, no_mask_block);

  // check_validity: load the physical row's validity byte. The mask is never staged.
  builder.SetInsertPoint(check_block);
  auto* validity_byte_ptr =
    builder.CreateInBoundsGEP(int8_ty, validity_ptr, validity_row_idx, "validity_byte_ptr");
  auto* validity_byte      = builder.CreateLoad(int8_ty, validity_byte_ptr, "validity_byte");
  auto* zero_byte          = llvm::ConstantInt::get(int8_ty, 0);
  auto* is_valid_from_mask = builder.CreateICmpNE(validity_byte, zero_byte, "is_valid_from_mask");
  builder.CreateBr(merge_block);

  // no_mask: by convention, an absent mask means all rows are valid.
  builder.SetInsertPoint(no_mask_block);
  auto* is_valid_constant = llvm::ConstantInt::get(int1_ty, 1);
  builder.CreateBr(merge_block);

  // merge: phi the two is_valid values.
  builder.SetInsertPoint(merge_block);
  auto* is_valid_phi = builder.CreatePHI(int1_ty, /*NumReservedValues=*/2, "is_valid");
  is_valid_phi->addIncoming(is_valid_from_mask, check_block);
  is_valid_phi->addIncoming(is_valid_constant, no_mask_block);
  return is_valid_phi;
}

}  // namespace dbcompiler
