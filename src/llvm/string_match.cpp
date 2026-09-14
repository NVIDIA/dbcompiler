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

#include <dbcompiler/llvm/expression_compiler.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/IntrinsicsNVPTX.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/Alignment.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace dbcompiler {
namespace {

// Find the earliest literal occurrence in [start, last_start], returning its exclusive end or -1.
//
// `read_word` is a function specifying how to read a 32-bit word from the input string.
// Conceptually, it has the following signature:
//
//    llvm::Value* read_word(llvm::Value* word_index, bool tail) -> llvm::Value*
//
// word_index: an LLVM i32 runtime value identifying a four-byte chunk relative to the beginning of
//             the string: 0 for byte 0-3, 1 for byte 4-7, 2 for byte 8-11, etc.
// tail:       a code-generation time boolean indicating whether this read is speculative lookahead
//             for the final pattern word. It can be used to prevent out-of-bounds load.
// It returns a LLVM i32 containing those four bytes, in little-endian order.
template <typename ReadWord>
llvm::Value* emit_find_segment(llvm::IRBuilder<>& builder,
                               std::string const& pattern,
                               llvm::Value* start,
                               llvm::Value* last_start,
                               ReadWord read_word)
{
  if (pattern.empty()) { return start; }
  llvm::LLVMContext& context = builder.getContext();
  llvm::Type* i32_type       = builder.getInt32Ty();
  llvm::Function* function   = builder.GetInsertBlock()->getParent();
  llvm::Module* module       = function->getParent();
  llvm::BasicBlock* entry    = builder.GetInsertBlock();
  llvm::BasicBlock* loop     = llvm::BasicBlock::Create(context, "match_loop", function);
  llvm::BasicBlock* next     = llvm::BasicBlock::Create(context, "match_next", function);
  llvm::BasicBlock* found    = llvm::BasicBlock::Create(context, "match_found", function);
  llvm::BasicBlock* merge    = llvm::BasicBlock::Create(context, "match_end", function);
  // start & ~3u clears the lowest two bits, rounding start down to a multiple of four.
  llvm::Value* first_group = builder.CreateAnd(start, builder.getInt32(~3u));
  // Test start <= last_start. If not, branch to the merge block with "not found".
  builder.CreateCondBr(builder.CreateICmpSLE(start, last_start), loop, merge);

  builder.SetInsertPoint(loop);
  llvm::PHINode* group = builder.CreatePHI(i32_type, 2, "match_group");
  group->addIncoming(first_group, entry);

  // For each candidate position in group + 0 to group + 3, the prefix mask tests candidates not
  // before `start`, and the suffix mask tests candidates not after `last_start`. Each mask is an
  // i32, but only the lowest 4 bits are used.
  llvm::Value* prefix_mask = builder.getInt32(0);
  llvm::Value* suffix_mask = builder.getInt32(0);
  for (uint32_t candidate_idx = 0; candidate_idx < 4; ++candidate_idx) {
    llvm::Value* position    = builder.CreateAdd(group, builder.getInt32(candidate_idx));
    llvm::Value* after_start = builder.CreateICmpSGE(position, start);
    llvm::Value* before_end  = builder.CreateICmpSLE(position, last_start);
    prefix_mask              = builder.CreateOr(
      prefix_mask, builder.CreateShl(builder.CreateZExt(after_start, i32_type), candidate_idx));
    suffix_mask = builder.CreateOr(
      suffix_mask, builder.CreateShl(builder.CreateZExt(before_end, i32_type), candidate_idx));
  }
  llvm::Value* candidates = builder.CreateAnd(prefix_mask, suffix_mask, "match_candidates");

  llvm::Value* word_index   = builder.CreateLShr(group, 2);
  llvm::Value* current_word = read_word(word_index, false);
  uint32_t const word_count = divide_round_up(pattern.size(), std::size_t{4});
  llvm::Function* permute =
    llvm::Intrinsic::getOrInsertDeclaration(module, llvm::Intrinsic::nvvm_prmt);
  // Process the pattern in 4B chunks. Because pattern is known during code generation, this is a
  // code-generation-time loop.
  for (uint32_t pattern_word_idx = 0; pattern_word_idx < word_count; ++pattern_word_idx) {
    uint32_t const byte_count = std::min<std::size_t>(4, pattern.size() - 4 * pattern_word_idx);
    // Pack four pattern bytes into a word at code-generation time.
    uint32_t pattern_word = 0;
    for (uint32_t byte_idx = 0; byte_idx < byte_count; ++byte_idx) {
      pattern_word |= uint32_t{static_cast<uint8_t>(pattern[4 * pattern_word_idx + byte_idx])}
                      << (8 * byte_idx);
    }
    bool const last_word   = pattern_word_idx + 1 == word_count;
    llvm::Value* next_word = builder.getInt32(0);
    if (byte_count > 1) {
      next_word =
        read_word(builder.CreateAdd(word_index, builder.getInt32(pattern_word_idx + 1)), last_word);
    }
    // Suppose current_word = [c0 c1 c2 c3], next_word = [n0 n1 n2 n3]
    // candidate 0: [c0 c1 c2 c3]
    // candidate 1: [c1 c2 c3 n0]
    // candidate 2: [c2 c3 n0 n1]
    // candidate 3: [c3 n0 n1 n2]
    llvm::Value* matching_mask = builder.getInt32(0);
    for (uint32_t candidate_idx = 0; candidate_idx < 4; ++candidate_idx) {
      uint32_t const selector = (0x76543210u >> (4 * candidate_idx)) & 0xffffu;
      llvm::Value* window     = builder.CreateCall(
        permute, {current_word, next_word, builder.getInt32(selector)}, "match_window");
      if (byte_count < 4) {
        // Clears bytes in window beyond the current partial pattern chunk, so that they do not
        // affect comparison with `pattern_word`.
        window = builder.CreateAnd(window, builder.getInt32((1u << (8 * byte_count)) - 1));
      }
      llvm::Value* equal = builder.CreateICmpEQ(window, builder.getInt32(pattern_word));
      matching_mask      = builder.CreateOr(
        matching_mask, builder.CreateShl(builder.CreateZExt(equal, i32_type), candidate_idx));
    }
    candidates = builder.CreateAnd(candidates, matching_mask, "match_survivors");
    llvm::BasicBlock* more =
      last_word ? found : llvm::BasicBlock::Create(context, "match_word", function);
    builder.CreateCondBr(builder.CreateICmpNE(candidates, builder.getInt32(0)), more, next);
    if (!last_word) { builder.SetInsertPoint(more); }
    current_word = next_word;
  }

  builder.SetInsertPoint(found);
  llvm::Function* count_zeros =
    llvm::Intrinsic::getOrInsertDeclaration(module, llvm::Intrinsic::cttz, {i32_type});
  llvm::Value* candidate_idx =
    builder.CreateCall(count_zeros, {candidates, builder.getFalse()}, "match_first_candidate");
  llvm::Value* match_end =
    builder.CreateAdd(builder.CreateAdd(group, candidate_idx), builder.getInt32(pattern.size()));
  builder.CreateBr(merge);

  builder.SetInsertPoint(next);
  llvm::Value* next_group = builder.CreateAdd(group, builder.getInt32(4));
  group->addIncoming(next_group, next);
  builder.CreateCondBr(builder.CreateICmpSLE(next_group, last_start), loop, merge);

  builder.SetInsertPoint(merge);
  llvm::PHINode* result = builder.CreatePHI(i32_type, 3, "match_segment_end");
  result->addIncoming(builder.getInt32(-1), entry);
  result->addIncoming(builder.getInt32(-1), next);
  result->addIncoming(match_end, found);
  return result;
}

// Emit a search for all nonempty segments, short-circuiting on failure for each segment. Choosing
// the earliest occurrence leaves the largest suffix for every subsequent segment, so no
// backtracking is needed. All segments are known during code generation. Only the searches loop at
// runtime.
template <typename ReadWord>
llvm::Value* emit_match_segments(llvm::IRBuilder<>& builder,
                                 std::vector<std::string> const& segments,
                                 uint32_t total_segment_length,
                                 llvm::Value* length,
                                 ReadWord read_word)
{
  if (total_segment_length == 0) { return builder.getTrue(); }
  llvm::BasicBlock* entry  = builder.GetInsertBlock();
  llvm::Function* function = entry->getParent();
  llvm::BasicBlock* merge =
    llvm::BasicBlock::Create(builder.getContext(), "match_segments_end", function);
  builder.SetInsertPoint(merge);
  llvm::PHINode* result = builder.CreatePHI(builder.getInt1Ty(), 2, "match_segments");
  builder.SetInsertPoint(entry);

  llvm::Value* cursor       = builder.getInt32(0);
  uint32_t remaining_length = total_segment_length;
  for (std::string const& segment : segments) {
    if (segment.empty()) { continue; }
    cursor = emit_find_segment(builder,
                               segment,
                               cursor,
                               builder.CreateSub(length, builder.getInt32(remaining_length)),
                               read_word);
    remaining_length -= segment.size();
    llvm::Value* found = builder.CreateICmpSGE(cursor, builder.getInt32(0));
    if (remaining_length == 0) {
      // This is the last nonempty segment.
      result->addIncoming(found, builder.GetInsertBlock());
      builder.CreateBr(merge);
      break;
    }
    llvm::BasicBlock* next =
      llvm::BasicBlock::Create(builder.getContext(), "match_next_segment", function);
    // If not found, branch to the "merge" block and returns false.
    result->addIncoming(builder.getFalse(), builder.GetInsertBlock());
    builder.CreateCondBr(found, next, merge);
    builder.SetInsertPoint(next);
  }
  builder.SetInsertPoint(merge);
  return result;
}

}  // namespace

void ExpressionCompiler::visit(StringMatchExpression const& node)
{
  DBCOMPILER_EXPECTS(!node.child().type().nullable(),
                     "StringMatchExpression codegen does not support a nullable operand",
                     NotImplementedError);
  StringOperand const input = compile_string_operand(node.child());
  reject_view_layout(input, "string_match");
  if (input.literal_value != nullptr) {
    // When the input is a known string literal, we can search the pattern at compile time.
    std::size_t cursor = 0;
    for (std::string const& segment : node.segments()) {
      std::size_t const position = input.literal_value->find(segment, cursor);
      if (position == std::string::npos) {
        result_ = builder_.getFalse();
        return;
      }
      cursor = position + segment.size();
    }
    result_ = builder_.getTrue();
    return;
  }
  uint32_t total_segment_length = 0;
  for (std::string const& segment : node.segments()) {
    // No stored string can fit these segments. Check before addition to avoid length overflow.
    if (segment.size() > 65535 - total_segment_length) {
      result_ = builder_.getFalse();
      return;
    }
    total_segment_length += segment.size();
  }
  if (total_segment_length == 0) {
    result_ = builder_.getTrue();
    return;
  }
  if (input.layout == StringLayout::inline_only && total_segment_length > string_inline_max_bytes) {
    result_ = builder_.getFalse();
    return;
  }

  llvm::LLVMContext& context = builder_.getContext();
  llvm::Function* function   = builder_.GetInsertBlock()->getParent();
  llvm::BasicBlock* entry    = builder_.GetInsertBlock();
  llvm::BasicBlock* choose   = llvm::BasicBlock::Create(context, "string_match_choose", function);
  llvm::BasicBlock* merge    = llvm::BasicBlock::Create(context, "string_match_end", function);
  // Extracts the string length stored in the low 16 bits
  llvm::Value* length =
    builder_.CreateTrunc(builder_.CreateAnd(input.word, builder_.getInt64(0xffff)),
                         builder_.getInt32Ty(),
                         "string_match_length");
  // Tests whether the length is greater than or equal to the minimum length. If not, set the result
  // to false.
  builder_.CreateCondBr(
    builder_.CreateICmpUGE(length, builder_.getInt32(total_segment_length)), choose, merge);
  builder_.SetInsertPoint(merge);
  llvm::PHINode* result = builder_.CreatePHI(builder_.getInt1Ty(), 3, "string_match");
  result->addIncoming(builder_.getFalse(), entry);
  builder_.SetInsertPoint(choose);

  bool const inline_only = input.layout == StringLayout::inline_only;
  llvm::BasicBlock* long_setup =
    inline_only ? nullptr : llvm::BasicBlock::Create(context, "string_match_long", function);
  if (total_segment_length <= string_inline_max_bytes) {
    // If both the pattern and the input are inline, we branch to `short_setup`.
    llvm::BasicBlock* short_setup =
      llvm::BasicBlock::Create(context, "string_match_inline", function);
    if (inline_only) {
      builder_.CreateBr(short_setup);
    } else {
      builder_.CreateCondBr(
        builder_.CreateICmpULE(length, builder_.getInt32(string_inline_max_bytes)),
        short_setup,
        long_setup);
    }
    builder_.SetInsertPoint(short_setup);
    // payload = input.word >> 16, removing the length field, leaving the inline string bytes.
    llvm::Value* payload = builder_.CreateLShr(input.word, 16);
    llvm::Value* matches = emit_match_segments(
      builder_,
      node.segments(),
      total_segment_length,
      length,
      [&](llvm::Value* word_index, bool) -> llvm::Value* {
        // Clamping makes the shift defined even when the speculative lookahead is word two.
        llvm::Value* in_range   = builder_.CreateICmpULT(word_index, builder_.getInt32(2));
        llvm::Value* safe_index = builder_.CreateSelect(in_range, word_index, builder_.getInt32(0));
        llvm::Value* shift =
          builder_.CreateZExt(builder_.CreateShl(safe_index, 5), builder_.getInt64Ty());
        llvm::Value* word =
          builder_.CreateTrunc(builder_.CreateLShr(payload, shift), builder_.getInt32Ty());
        return builder_.CreateSelect(in_range, word, builder_.getInt32(0));
      });
    result->addIncoming(matches, builder_.GetInsertBlock());
    builder_.CreateBr(merge);
  } else {
    builder_.CreateBr(long_setup);
  }

  if (long_setup != nullptr) {
    builder_.SetInsertPoint(long_setup);
    llvm::Type* pointer_type = llvm::PointerType::get(context, 0);
    llvm::Value* varlen =
      builder_.CreateLoad(pointer_type, input.varlen_slot_ptr, "string_match_varlen");
    llvm::Value* chars = builder_.CreateGEP(
      builder_.getInt8Ty(), varlen, builder_.CreateLShr(input.word, 16), "string_match_chars");
    llvm::Value* address = builder_.CreatePtrToInt(chars, builder_.getInt64Ty());
    llvm::Value* end =
      builder_.CreateAdd(address, builder_.CreateZExt(length, builder_.getInt64Ty()));
    // Like TMA preload, exploit the allocation slack up to the next 256-byte boundary. An extra
    // lookahead word can START at that boundary, so only the final pattern word needs clamping.
    // Reusing the last readable word is sufficient: candidates that would consume it outside the
    // logical string are excluded by their start bounds. No extra varlen padding is required.
    llvm::Value* readable_end = builder_.CreateAnd(builder_.CreateAdd(end, builder_.getInt64(255)),
                                                   builder_.getInt64(~uint64_t{255}));
    llvm::Value* readable_words = builder_.CreateTrunc(
      builder_.CreateLShr(builder_.CreateSub(readable_end, address), 2), builder_.getInt32Ty());
    llvm::Value* last_word = builder_.CreateSub(readable_words, builder_.getInt32(1));
    llvm::Value* matches   = emit_match_segments(
      builder_,
      node.segments(),
      total_segment_length,
      length,
      [&](llvm::Value* word_index, bool tail) -> llvm::Value* {
        if (tail) {
          word_index = builder_.CreateSelect(builder_.CreateICmpULT(word_index, readable_words),
                                             word_index,
                                             last_word,
                                             "string_match_bounded_lookahead");
        }
        llvm::Value* pointer = builder_.CreateGEP(builder_.getInt32Ty(), chars, word_index);
        return builder_.CreateAlignedLoad(builder_.getInt32Ty(), pointer, llvm::Align{4});
      });
    result->addIncoming(matches, builder_.GetInsertBlock());
    builder_.CreateBr(merge);
  }
  builder_.SetInsertPoint(merge);
  result_ = result;
}

}  // namespace dbcompiler
