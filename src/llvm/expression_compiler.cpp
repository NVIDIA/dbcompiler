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
#include <dbcompiler/llvm/expression_compiler.hpp>

#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Type.h>

namespace dbcompiler {

ExpressionCompiler::ExpressionCompiler(llvm::IRBuilder<>& builder, DualIndexAccess const& access)
  : builder_{builder}, access_{access}
{
}

llvm::Value* ExpressionCompiler::compile(Expression const& expr)
{
  expr.accept(*this);
  return result_;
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
      // whose scale follows the validate_and_compute_type rules without any rescaling at
      // the IR level.
      result_ =
        llvm::ConstantInt::getSigned(llvm::Type::getInt64Ty(context), node.decimal64_value());
      break;
    default:
      throw NotImplementedError{
        "ExpressionCompiler: LiteralExpression of this type not supported in v1"};
  }
}

void ExpressionCompiler::visit(ColumnRefExpression const& node)
{ result_ = access_.emit_column_data(builder_, node); }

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
  auto const* column_ref = dynamic_cast<ColumnRefExpression const*>(&node.child());
  if (column_ref == nullptr) {
    throw NotImplementedError{"IS NULL / IS NOT NULL is only supported on column references in v1"};
  }

  // The access strategy computes "row is valid (not null)"; IS NULL inverts it.
  auto* is_valid = access_.emit_column_validity(builder_, *column_ref);
  switch (node.op()) {
    case UnaryOperator::IS_NOT_NULL: result_ = is_valid; break;
    case UnaryOperator::IS_NULL: result_ = builder_.CreateNot(is_valid, "is_null"); break;
  }
}

}  // namespace dbcompiler
