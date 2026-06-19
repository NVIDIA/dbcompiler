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
                                 std::vector<SizeType> preload_columns)
  : cols_{cols},
    shared_base_{shared_base},
    local_idx_{local_idx},
    global_idx_{global_idx},
    preload_columns_{std::move(preload_columns)}
{
}

bool DualIndexAccess::is_preloaded(SizeType column_idx) const
{
  return std::find(preload_columns_.begin(), preload_columns_.end(), column_idx) !=
         preload_columns_.end();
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

  if (is_preloaded(column_idx)) {
    // Preloaded: shared_base + cols->shared_offset[4 * col], indexed by local_idx.
    // This mirrors preload_column_data<T>(cols, shared_base, col)[local_idx].
    auto* one = llvm::ConstantInt::get(i32_ty, 1);
    // 0: indexing into the struct object
    // 1: .shared_offset
    // slot: [4 * column_idx]
    auto* off_ptr =
      builder.CreateInBoundsGEP(layout_ty, cols_, {zero, one, slot}, "shared_off_ptr");
    auto* off      = builder.CreateLoad(i32_ty, off_ptr, "shared_off");
    auto* base     = builder.CreateInBoundsGEP(i8_ty, shared_base_, off, "preload_base");
    auto* elem_ptr = builder.CreateInBoundsGEP(elem_ty, base, local_idx_, "preload_elem_ptr");
    return builder.CreateLoad(elem_ty, elem_ptr, "preload_value");
  }

  // Non-preloaded: cols->buffer_ptr[4 * col], indexed by global_idx.
  // This mirrors column_data(cols->buffer_ptr, col)[global_idx].
  // 0: indexing into the struct object
  // 0: .buffer_ptr
  // slot: [4 * column_idx]
  auto* slot_ptr =
    builder.CreateInBoundsGEP(layout_ty, cols_, {zero, zero, slot}, "global_slot_ptr");
  auto* data_ptr = builder.CreateLoad(ptr_ty, slot_ptr, "global_data_ptr");
  auto* elem_ptr = builder.CreateInBoundsGEP(elem_ty, data_ptr, global_idx_, "global_elem_ptr");
  return builder.CreateLoad(elem_ty, elem_ptr, "global_value");
}

llvm::Value* DualIndexAccess::emit_column_validity(
  llvm::IRBuilder<>& /*builder*/, ColumnRefExpression const& /*column_ref_expr*/) const
{ throw NotImplementedError{"DualIndexAccess: validity is not supported"}; }

}  // namespace dbcompiler
