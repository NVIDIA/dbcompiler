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

#include <algorithm>
#include <cstdint>
#include <utility>

namespace dbcompiler {

namespace {

/// LLVM struct type mirroring `dbcompiler::ColumnLayout`.
llvm::StructType* column_layout_struct_type(llvm::LLVMContext& context)
{
  // Mirrors:
  //   struct ColumnLayout {
  //     void const* buffer_ptr[4 * column_layout_max_columns];
  //     unsigned int shared_offset[4 * column_layout_max_columns];
  //     CompressionMetadata comp_metadata[4 * column_layout_max_columns];
  //   };
  // where CompressionMetadata is `{ long long min_val; unsigned int bit_width; }`.
  auto* ptr_ty       = llvm::PointerType::get(context, /*AddrSpace=*/0);
  auto* i32_ty       = llvm::Type::getInt32Ty(context);
  auto* i64_ty       = llvm::Type::getInt64Ty(context);
  unsigned const len = 4u * column_layout_max_columns;
  auto* meta_ty      = llvm::StructType::get(context, {i64_ty, i32_ty});  // CompressionMetadata
  return llvm::StructType::get(context,
                               {llvm::ArrayType::get(ptr_ty, len),
                                llvm::ArrayType::get(i32_ty, len),
                                llvm::ArrayType::get(meta_ty, len)});
}

/// Loads the FOR metadata at `cols->comp_metadata[4 * column_idx]`, returning
/// {min_val (i64), bit_width (i32)}.
std::pair<llvm::Value*, llvm::Value*> load_comp_metadata(llvm::IRBuilder<>& builder,
                                                         llvm::Value* cols,
                                                         SizeType column_idx)
{
  auto& context   = builder.getContext();
  auto* i32_ty    = llvm::Type::getInt32Ty(context);
  auto* i64_ty    = llvm::Type::getInt64Ty(context);
  auto* layout_ty = column_layout_struct_type(context);
  auto* zero      = llvm::ConstantInt::get(i32_ty, 0);
  auto* one       = llvm::ConstantInt::get(i32_ty, 1);
  auto* two       = llvm::ConstantInt::get(i32_ty, 2);
  auto* slot      = llvm::ConstantInt::get(i32_ty, 4u * static_cast<unsigned>(column_idx));

  // comp_metadata is struct field 2
  // min_val = comp_metadata[4 * col].min_val (0)
  auto* min_ptr =
    builder.CreateInBoundsGEP(layout_ty, cols, {zero, two, slot, zero}, "comp_min_ptr");
  auto* min_val = builder.CreateLoad(i64_ty, min_ptr, "comp_min_val");
  // bit_width = comp_metadata[4 * col].bit_width (1)
  auto* bit_width_ptr =
    builder.CreateInBoundsGEP(layout_ty, cols, {zero, two, slot, one}, "comp_bit_width_ptr");
  auto* bit_width = builder.CreateLoad(i32_ty, bit_width_ptr, "comp_bit_width");
  return {min_val, bit_width};
}

/// Emits IR decoding a FOR-bitpacked value of `elem_ty` (i32 or i64) at `idx` from `packed_base`
/// using runtime `(min_val, bit_width)`. Mirrors for_bitpack_unpack_get_{i32,i64} in
/// `compression/for_bitpack_device.cuh`. A `bit_width == 0` constant column returns `min_val`
/// without reading the (empty) packed region.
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
  auto* func    = builder.GetInsertBlock()->getParent();

  auto const i64 = [&](std::int64_t value) { return llvm::ConstantInt::get(i64_ty, value); };
  // The FOR-bitpack codec only encodes 32-bit and 64-bit values, so only those element types
  // decode.
  DBCOMPILER_EXPECTS(elem_ty == i32_ty || elem_ty == i64_ty,
                     "FOR-bitpack decode supports only 32-bit and 64-bit element types",
                     NotImplementedError);

  // Only an i64 delta can cross a third 32-bit word. So the third-word read is emitted
  // only for the i64 path.
  bool const is_wide = (elem_ty == i64_ty);

  // bit_width == 0 means every value equals min_val and the packed region is empty.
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

  // merge_block: pick the raw delta from whichever path ran, mask to bit_width, add min_val.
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
  // full = min_val + (raw_delta & mask)
  auto* delta = builder.CreateAnd(raw_delta, mask, "fbp_delta");
  auto* full  = builder.CreateAdd(min_val, delta, "fbp_full");
  if (is_wide) { return full; }
  return builder.CreateTrunc(full, elem_ty, "fbp_value");
}

}  // namespace

SingleIndexAccess::SingleIndexAccess(llvm::Value* columns, llvm::Value* row_idx)
  : columns_{columns}, row_idx_{row_idx}
{
}

llvm::Value* SingleIndexAccess::emit_column_data(llvm::IRBuilder<>& builder,
                                                 ColumnRefExpression const& column_ref_expr) const
{
  DBCOMPILER_EXPECTS(!column_ref_expr.type().nullable(),
                     "SingleIndexAccess: nullable ColumnRefExpression loads are not supported",
                     NotImplementedError);

  auto& context       = builder.getContext();
  llvm::Type* elem_ty = fixed_width_llvm_type(context, column_ref_expr.type());
  auto* ptr_ty        = llvm::PointerType::get(context, /*AddrSpace=*/0);

  // Load columns[4 * column_idx + 0] (data slot) and index by row_idx. Under opaque pointers the
  // GEP carries the element type directly, so no bitcast is needed.
  unsigned const data_slot = 4 * column_ref_expr.column_idx() + 0;
  auto* slot_ptr = builder.CreateConstInBoundsGEP1_32(ptr_ty, columns_, data_slot, "col_slot_ptr");
  auto* data_ptr = builder.CreateLoad(ptr_ty, slot_ptr, "col_data_ptr");
  auto* elem_ptr = builder.CreateInBoundsGEP(elem_ty, data_ptr, row_idx_, "col_elem_ptr");
  return builder.CreateLoad(elem_ty, elem_ptr, "col_value");
}

llvm::Value* SingleIndexAccess::emit_column_validity(
  llvm::IRBuilder<>& builder, ColumnRefExpression const& column_ref_expr) const
{
  auto& context = builder.getContext();
  auto* int1_ty = llvm::Type::getInt1Ty(context);
  auto* int8_ty = llvm::Type::getInt8Ty(context);
  auto* ptr_ty  = llvm::PointerType::get(context, /*AddrSpace=*/0);

  // Load the validity pointer from slot 4*i + 3. A null pointer means the column has no
  // materialized mask -- all rows are valid by convention.
  unsigned const validity_slot = 4 * column_ref_expr.column_idx() + 3;
  auto* validity_slot_ptr =
    builder.CreateConstInBoundsGEP1_32(ptr_ty, columns_, validity_slot, "validity_slot_ptr");
  auto* validity_ptr = builder.CreateLoad(ptr_ty, validity_slot_ptr, "validity_ptr");
  auto* null_ptr     = llvm::ConstantPointerNull::get(ptr_ty);
  auto* has_mask     = builder.CreateICmpNE(validity_ptr, null_ptr, "has_mask");

  // Block layout: (current block) -> {check_validity, no_mask} -> merge.
  auto* func          = builder.GetInsertBlock()->getParent();
  auto* check_block   = llvm::BasicBlock::Create(context, "check_validity", func);
  auto* no_mask_block = llvm::BasicBlock::Create(context, "no_mask", func);
  auto* merge_block   = llvm::BasicBlock::Create(context, "validity_merge", func);

  builder.CreateCondBr(has_mask, check_block, no_mask_block);

  // check_validity: load validity byte at row_idx, true means row is valid (not null).
  builder.SetInsertPoint(check_block);
  auto* validity_byte_ptr =
    builder.CreateInBoundsGEP(int8_ty, validity_ptr, row_idx_, "validity_byte_ptr");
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

DualIndexAccess::DualIndexAccess(llvm::Value* cols,
                                 llvm::Value* shared_base,
                                 llvm::Value* local_idx,
                                 llvm::Value* global_idx,
                                 std::vector<SizeType> preload_columns,
                                 std::vector<SizeType> bitpacked_columns)
  : cols_{cols},
    shared_base_{shared_base},
    local_idx_{local_idx},
    global_idx_{global_idx},
    preload_columns_{std::move(preload_columns)},
    bitpacked_columns_{std::move(bitpacked_columns)}
{
}

bool DualIndexAccess::is_preloaded(SizeType column_idx) const
{
  return std::find(preload_columns_.begin(), preload_columns_.end(), column_idx) !=
         preload_columns_.end();
}

bool DualIndexAccess::is_bitpacked(SizeType column_idx) const
{
  return std::find(bitpacked_columns_.begin(), bitpacked_columns_.end(), column_idx) !=
         bitpacked_columns_.end();
}

llvm::Value* DualIndexAccess::emit_column_data(llvm::IRBuilder<>& builder,
                                               ColumnRefExpression const& column_ref_expr) const
{
  DBCOMPILER_EXPECTS(!column_ref_expr.type().nullable(),
                     "DualIndexAccess: nullable ColumnRefExpression loads are not supported",
                     NotImplementedError);

  auto& context       = builder.getContext();
  llvm::Type* elem_ty = fixed_width_llvm_type(context, column_ref_expr.type());
  auto* ptr_ty        = llvm::PointerType::get(context, /*AddrSpace=*/0);
  auto* i32_ty        = llvm::Type::getInt32Ty(context);
  auto* i8_ty         = llvm::Type::getInt8Ty(context);
  auto* layout_ty     = column_layout_struct_type(context);

  SizeType const column_idx = column_ref_expr.column_idx();
  auto* zero                = llvm::ConstantInt::get(i32_ty, 0);
  auto* slot = llvm::ConstantInt::get(i32_ty, 4u * static_cast<unsigned>(column_idx));

  // Resolve the column's base pointer and row index from whether it is staged. A preloaded column
  // reads from its shared tile slice at local_idx. Every other column reads from its global base at
  // global_idx.
  llvm::Value* base_ptr = nullptr;
  llvm::Value* row_idx  = nullptr;
  if (is_preloaded(column_idx)) {
    // base_ptr = shared_base + cols->shared_offset[4 * col].
    // 0: struct object, 1: .shared_offset, slot: [4*col].
    auto* one = llvm::ConstantInt::get(i32_ty, 1);
    auto* off_ptr =
      builder.CreateInBoundsGEP(layout_ty, cols_, {zero, one, slot}, "shared_off_ptr");
    auto* off = builder.CreateLoad(i32_ty, off_ptr, "shared_off");
    base_ptr  = builder.CreateInBoundsGEP(i8_ty, shared_base_, off, "preload_base");
    row_idx   = local_idx_;
  } else {
    // base_ptr = cols->buffer_ptr[4 * col].
    // 0: struct object, 0: .buffer_ptr, slot: [4 * col].
    auto* slot_ptr =
      builder.CreateInBoundsGEP(layout_ty, cols_, {zero, zero, slot}, "global_slot_ptr");
    base_ptr = builder.CreateLoad(ptr_ty, slot_ptr, "global_data_ptr");
    row_idx  = global_idx_;
  }

  if (is_bitpacked(column_idx)) {
    // FOR-bitpacked encoding
    auto const metadata = load_comp_metadata(builder, cols_, column_idx);
    return emit_for_bitpack_decode(
      builder, base_ptr, row_idx, metadata.first, metadata.second, elem_ty);
  } else {
    // Plain encoding
    auto* elem_ptr = builder.CreateInBoundsGEP(elem_ty, base_ptr, row_idx, "col_elem_ptr");
    return builder.CreateLoad(elem_ty, elem_ptr, "col_value");
  }
}

llvm::Value* DualIndexAccess::emit_column_validity(
  llvm::IRBuilder<>& /*builder*/, ColumnRefExpression const& /*column_ref_expr*/) const
{ throw NotImplementedError{"DualIndexAccess: validity is not supported"}; }

}  // namespace dbcompiler
