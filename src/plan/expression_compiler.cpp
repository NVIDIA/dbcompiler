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

#include <dbcompiler/error.hpp>
#include <dbcompiler/plan/expression_compiler.hpp>

#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Type.h>

namespace dbcompiler {

ExpressionCompiler::ExpressionCompiler(llvm::IRBuilder<>& builder,
                                       llvm::Value* columns,
                                       llvm::Value* row_idx)
  : builder_{builder}, columns_{columns}, row_idx_{row_idx}
{
}

llvm::Value* ExpressionCompiler::compile(Expression const& expr)
{
  expr.accept(*this);
  return result_;
}

void ExpressionCompiler::visit(Literal const& node)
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
      // whose scale follows the validate_and_compute_type rules without any rescaling at
      // the IR level.
      result_ =
        llvm::ConstantInt::getSigned(llvm::Type::getInt64Ty(context), node.decimal64_value());
      break;
    default:
      throw NotImplementedError{"ExpressionCompiler: Literal of this type not supported in v1"};
  }
}

void ExpressionCompiler::visit(ColumnRef const& node)
{
  DBCOMPILER_EXPECTS(!node.type().nullable(),
                     "ExpressionCompiler: nullable ColumnRef loads are not supported in v1",
                     NotImplementedError);

  auto& context = builder_.getContext();

  // Pick the LLVM element type for the data slot from the column's DataType. The data
  // buffer stride is implied by the element type when GEP is asked to step by row_idx.
  // DECIMAL64 piggybacks on the i64 element path -- its scale is purely a type-system
  // concept and is not represented in IR. FLOAT*, STRING remain out of scope.
  llvm::Type* elem_ty = nullptr;
  switch (node.type().type_id()) {
    case DataType::INT32:
    case DataType::DATE: elem_ty = llvm::Type::getInt32Ty(context); break;
    case DataType::INT64:
    case DataType::DECIMAL64: elem_ty = llvm::Type::getInt64Ty(context); break;
    default:
      throw NotImplementedError{"ExpressionCompiler: ColumnRef of this type not supported in v1"};
  }

  auto* ptr_ty = llvm::PointerType::get(context, /*AddrSpace=*/0);

  // Load columns[4 * column_idx + 0] (data slot) and index by row_idx. Under opaque
  // pointers there is no per-element pointer type so no bitcast is needed -- the GEP
  // carries the element type directly.
  unsigned const data_slot = 4 * node.column_idx() + 0;
  auto* slot_ptr = builder_.CreateConstInBoundsGEP1_32(ptr_ty, columns_, data_slot, "col_slot_ptr");
  auto* data_ptr = builder_.CreateLoad(ptr_ty, slot_ptr, "col_data_ptr");
  auto* elem_ptr = builder_.CreateInBoundsGEP(elem_ty, data_ptr, row_idx_, "col_elem_ptr");
  result_        = builder_.CreateLoad(elem_ty, elem_ptr, "col_value");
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
  }
}

void ExpressionCompiler::visit(UnaryExpression const& node)
{
  // IS NULL on a derived expression has different SQL semantics (any input NULL
  // propagates) and is not implemented in v1.
  auto const* column_ref = dynamic_cast<ColumnRef const*>(&node.child());
  if (column_ref == nullptr) {
    throw NotImplementedError{"IS NULL / IS NOT NULL is only supported on column references in v1"};
  }

  auto& context = builder_.getContext();
  auto* int1_ty = llvm::Type::getInt1Ty(context);
  auto* int8_ty = llvm::Type::getInt8Ty(context);
  auto* ptr_ty  = llvm::PointerType::get(context, /*AddrSpace=*/0);

  // Load the validity pointer from slot 4*i + 3. A null pointer means the column has no
  // materialized mask -- all rows are valid by convention.
  unsigned const validity_slot = 4 * column_ref->column_idx() + 3;
  auto* validity_slot_ptr =
    builder_.CreateConstInBoundsGEP1_32(ptr_ty, columns_, validity_slot, "validity_slot_ptr");
  auto* validity_ptr = builder_.CreateLoad(ptr_ty, validity_slot_ptr, "validity_ptr");
  auto* null_ptr     = llvm::ConstantPointerNull::get(ptr_ty);
  auto* has_mask     = builder_.CreateICmpNE(validity_ptr, null_ptr, "has_mask");

  // Block layout: (current block) -> {check_validity, no_mask} -> merge. The builder's
  // current block becomes the predecessor and ends with the CondBr below.
  auto* func          = builder_.GetInsertBlock()->getParent();
  auto* check_block   = llvm::BasicBlock::Create(context, "check_validity", func);
  auto* no_mask_block = llvm::BasicBlock::Create(context, "no_mask", func);
  auto* merge_block   = llvm::BasicBlock::Create(context, "validity_merge", func);

  builder_.CreateCondBr(has_mask, check_block, no_mask_block);

  // check_validity: load validity byte at row_idx, true means row is valid (not null).
  builder_.SetInsertPoint(check_block);
  auto* validity_byte_ptr =
    builder_.CreateInBoundsGEP(int8_ty, validity_ptr, row_idx_, "validity_byte_ptr");
  auto* validity_byte      = builder_.CreateLoad(int8_ty, validity_byte_ptr, "validity_byte");
  auto* zero_byte          = llvm::ConstantInt::get(int8_ty, 0);
  auto* is_valid_from_mask = builder_.CreateICmpNE(validity_byte, zero_byte, "is_valid_from_mask");
  builder_.CreateBr(merge_block);

  // no_mask: by convention, an absent mask means all rows are valid.
  builder_.SetInsertPoint(no_mask_block);
  auto* is_valid_constant = llvm::ConstantInt::get(int1_ty, 1);
  builder_.CreateBr(merge_block);

  // merge: phi the two is_valid values, then optionally invert for IS NULL.
  builder_.SetInsertPoint(merge_block);
  auto* is_valid_phi = builder_.CreatePHI(int1_ty, /*NumReservedValues=*/2, "is_valid");
  is_valid_phi->addIncoming(is_valid_from_mask, check_block);
  is_valid_phi->addIncoming(is_valid_constant, no_mask_block);

  switch (node.op()) {
    case UnaryOperator::IS_NOT_NULL: result_ = is_valid_phi; break;
    case UnaryOperator::IS_NULL: result_ = builder_.CreateNot(is_valid_phi, "is_null"); break;
  }
}

}  // namespace dbcompiler
