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

#include "hash.hpp"
#include "module.hpp"
#include "row_comparator.hpp"
#include "short_circuit.hpp"

#include <dbcompiler/codegen/access_plan.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/llvm/column_access.hpp>
#include <dbcompiler/llvm/expression_compiler.hpp>
#include <dbcompiler/llvm/join.hpp>
#include <dbcompiler/plan/expression.hpp>

#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Type.h>

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace dbcompiler {

namespace {

struct KeyColumn {
  SizeType column_idx;
  DataType type;
};

class KeyColumnProbe : public NoOpExpressionVisitor {
 public:
  using NoOpExpressionVisitor::visit;

  void visit(ColumnRefExpression const& node) override
  {
    is_column_ref_ = true;
    column_idx_    = node.column_idx();
    type_          = node.type();
  }

  [[nodiscard]] bool is_column_ref() const { return is_column_ref_; }
  [[nodiscard]] SizeType column_idx() const { return column_idx_; }
  [[nodiscard]] DataType type() const { return type_; }

 private:
  bool is_column_ref_  = false;
  SizeType column_idx_ = 0;
  DataType type_{DataType::INT32};
};

std::vector<KeyColumn> resolve_keys(std::vector<std::shared_ptr<Expression const>> const& keys,
                                    std::vector<ColumnDescriptor> const& columns,
                                    char const* side)
{
  std::vector<KeyColumn> resolved;
  resolved.reserve(keys.size());
  for (std::shared_ptr<Expression const> const& key : keys) {
    if (key == nullptr) { throw LogicError{std::string{"equality-join "} + side + " key is null"}; }
    KeyColumnProbe probe;
    key->accept(probe);
    if (!probe.is_column_ref()) {
      throw NotImplementedError{std::string{"equality-join "} + side +
                                " key must be a bare column reference (v1)"};
    }
    if (probe.column_idx() >= columns.size()) {
      throw LogicError{std::string{"equality-join "} + side + " key column index is out of range"};
    }
    if (probe.type() != columns[probe.column_idx()].type) {
      throw LogicError{std::string{"equality-join "} + side +
                       " key type does not match its input column"};
    }
    DBCOMPILER_EXPECTS(!probe.type().nullable(),
                       "nullable equality-join keys are not supported",
                       NotImplementedError);
    DataType::TypeId const type_id = probe.type().type_id();
    DBCOMPILER_EXPECTS(type_id == DataType::INT32 || type_id == DataType::INT64 ||
                         type_id == DataType::DATE || type_id == DataType::DECIMAL64 ||
                         type_id == DataType::STRING,
                       "equality-join keys support INT32, INT64, DATE, DECIMAL64, and STRING",
                       NotImplementedError);
    resolved.push_back(KeyColumn{probe.column_idx(), probe.type()});
  }
  return resolved;
}

template <typename EmitFunction>
NvvmSource emit_symbol_module(char const* symbol_name, EmitFunction&& emit_function)
{
  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module = create_nvvm_module(symbol_name, context);
  emit_function(*module);
  return NvvmSource{serialize_to_bitcode(*module), std::string{symbol_name} + ".bc"};
}

void emit_row_hash(llvm::Module& module,
                   char const* symbol_name,
                   std::vector<KeyColumn> const& keys,
                   std::vector<AccessPlan> const& access_plans)
{
  llvm::LLVMContext& context        = module.getContext();
  llvm::Type* i32_type              = llvm::Type::getInt32Ty(context);
  llvm::PointerType* pointer_type   = llvm::PointerType::get(context, /*AddrSpace=*/0);
  llvm::FunctionType* function_type = llvm::FunctionType::get(
    i32_type, {pointer_type, pointer_type, i32_type, i32_type}, /*isVarArg=*/false);
  llvm::Function* function =
    llvm::Function::Create(function_type, llvm::Function::ExternalLinkage, symbol_name, &module);

  llvm::Function::arg_iterator arguments = function->arg_begin();
  llvm::Value* columns                   = &*arguments++;
  columns->setName("cols");
  llvm::Value* shared_base = &*arguments++;
  shared_base->setName("shared_base");
  llvm::Value* local_idx = &*arguments++;
  local_idx->setName("local_idx");
  llvm::Value* global_idx = &*arguments++;
  global_idx->setName("global_idx");

  llvm::BasicBlock* entry = llvm::BasicBlock::Create(context, "entry", function);
  llvm::IRBuilder<> builder{entry};
  DualIndexAccess access{columns, shared_base, local_idx, global_idx, access_plans};
  llvm::Function* string_hash_helper = nullptr;
  llvm::Value* hash                  = llvm::ConstantInt::get(i32_type, 0);
  for (KeyColumn const& key : keys) {
    ColumnRefExpression const key_column{key.column_idx, key.type};
    llvm::Value* value = access.emit_column_data(builder, key_column);
    if (key.type.type_id() == DataType::STRING) {
      if (string_hash_helper == nullptr) {
        string_hash_helper = emit_string_key_hash_helper(module);
      }
      llvm::Value* varlen_slot = access.emit_column_varlen_slot_ptr(builder, key_column);
      hash = builder.CreateCall(string_hash_helper, {value, varlen_slot, hash}, "string_key_hash");
    } else {
      hash = emit_xxhash32_value(builder, context, value, hash);
    }
  }
  builder.CreateRet(hash);
}

void emit_row_predicate(llvm::Module& module,
                        std::vector<KeyColumn> const& left_keys,
                        std::vector<KeyColumn> const& right_keys,
                        Expression const* residual_predicate,
                        std::vector<AccessPlan> const& left_access_plans,
                        std::vector<AccessPlan> const& right_access_plans)
{
  llvm::LLVMContext& context        = module.getContext();
  llvm::Type* i32_type              = llvm::Type::getInt32Ty(context);
  llvm::PointerType* pointer_type   = llvm::PointerType::get(context, /*AddrSpace=*/0);
  llvm::FunctionType* function_type = llvm::FunctionType::get(
    i32_type,
    {pointer_type, pointer_type, i32_type, i32_type, pointer_type, i32_type},
    /*isVarArg=*/false);
  llvm::Function* function = llvm::Function::Create(
    function_type, llvm::Function::ExternalLinkage, "row_predicate", &module);

  llvm::Function::arg_iterator arguments = function->arg_begin();
  llvm::Value* left_columns              = &*arguments++;
  left_columns->setName("left_cols");
  llvm::Value* left_shared_base = &*arguments++;
  left_shared_base->setName("left_shared");
  llvm::Value* left_local_idx = &*arguments++;
  left_local_idx->setName("left_local_idx");
  llvm::Value* left_global_idx = &*arguments++;
  left_global_idx->setName("left_global_idx");
  llvm::Value* right_columns = &*arguments++;
  right_columns->setName("right_cols");
  llvm::Value* right_row_idx = &*arguments++;
  right_row_idx->setName("right_row_idx");

  llvm::BasicBlock* entry = llvm::BasicBlock::Create(context, "entry", function);
  llvm::IRBuilder<> builder{entry};
  DualIndexAccess left_access{
    left_columns, left_shared_base, left_local_idx, left_global_idx, left_access_plans};
  DualIndexAccess right_access{right_columns,
                               llvm::ConstantPointerNull::get(pointer_type),
                               right_row_idx,
                               right_row_idx,
                               right_access_plans};

  bool const needs_no_match_block = left_keys.size() > 1 || residual_predicate != nullptr;
  llvm::BasicBlock* no_match_block =
    needs_no_match_block ? llvm::BasicBlock::Create(context, "join_no_match", function) : nullptr;
  llvm::Function* string_equal_helper = nullptr;
  llvm::Value* keys_match             = emit_short_circuit_and_terms(
    builder,
    left_keys.size(),
    no_match_block,
    "join_next_key",
    [&](std::size_t key_idx) -> llvm::Value* {
      KeyColumn const& left_key  = left_keys[key_idx];
      KeyColumn const& right_key = right_keys[key_idx];
      ColumnRefExpression const left_column{left_key.column_idx, left_key.type};
      ColumnRefExpression const right_column{right_key.column_idx, right_key.type};
      llvm::Value* left_value  = left_access.emit_column_data(builder, left_column);
      llvm::Value* right_value = right_access.emit_column_data(builder, right_column);
      if (left_key.type.type_id() != DataType::STRING) {
        return builder.CreateICmpEQ(left_value, right_value, "key_equal");
      }

      if (string_equal_helper == nullptr) {
        string_equal_helper = emit_string_column_equal(module);
      }
      llvm::Value* left_varlen  = left_access.emit_column_varlen_slot_ptr(builder, left_column);
      llvm::Value* right_varlen = right_access.emit_column_varlen_slot_ptr(builder, right_column);
      return builder.CreateCall(string_equal_helper,
                                {left_value, left_varlen, right_value, right_varlen},
                                "string_key_equal");
    });

  if (residual_predicate != nullptr) {
    DBCOMPILER_EXPECTS(residual_predicate->type().type_id() == DataType::BOOL,
                       "equality-join residual predicate must have BOOL type");

    llvm::BasicBlock* residual_block = llvm::BasicBlock::Create(context, "join_residual", function);
    builder.CreateCondBr(keys_match, residual_block, no_match_block);

    builder.SetInsertPoint(residual_block);
    ExpressionCompiler compiler{builder, left_access, right_access};
    llvm::Value* residual_matches = compiler.compile(*residual_predicate);
    builder.CreateRet(builder.CreateZExt(residual_matches, i32_type, "predicate_result"));
  } else {
    builder.CreateRet(builder.CreateZExt(keys_match, i32_type, "predicate_result"));
  }

  if (no_match_block != nullptr) {
    builder.SetInsertPoint(no_match_block);
    builder.CreateRet(llvm::ConstantInt::get(i32_type, 0));
  }
}

}  // namespace

EqualityJoinBitcode emit_equality_join(
  std::vector<std::shared_ptr<Expression const>> const& left_keys,
  std::vector<std::shared_ptr<Expression const>> const& right_keys,
  Expression const* residual_predicate,
  std::vector<ColumnDescriptor> const& left_columns,
  std::vector<ColumnDescriptor> const& right_columns,
  std::vector<SizeType> const& left_preload_columns)
{
  DBCOMPILER_EXPECTS(!left_keys.empty(), "equality join must have at least one key");
  DBCOMPILER_EXPECTS(left_keys.size() == right_keys.size(),
                     "equality-join left and right key counts must match");
  std::vector<KeyColumn> const resolved_left_keys = resolve_keys(left_keys, left_columns, "left");
  std::vector<KeyColumn> const resolved_right_keys =
    resolve_keys(right_keys, right_columns, "right");
  for (SizeType key_idx = 0; key_idx < resolved_left_keys.size(); ++key_idx) {
    DBCOMPILER_EXPECTS(resolved_left_keys[key_idx].type == resolved_right_keys[key_idx].type,
                       "equality-join paired key types must match");
  }

  std::vector<AccessPlan> const left_access_plans =
    make_access_plans(left_columns, left_preload_columns);
  std::vector<AccessPlan> const right_access_plans = make_access_plans(right_columns, {});
  NvvmSource left_hasher  = emit_symbol_module("row_hash_left", [&](llvm::Module& module) {
    emit_row_hash(module, "row_hash_left", resolved_left_keys, left_access_plans);
  });
  NvvmSource right_hasher = emit_symbol_module("row_hash_right", [&](llvm::Module& module) {
    emit_row_hash(module, "row_hash_right", resolved_right_keys, right_access_plans);
  });
  NvvmSource predicate    = emit_symbol_module("row_predicate", [&](llvm::Module& module) {
    emit_row_predicate(module,
                       resolved_left_keys,
                       resolved_right_keys,
                       residual_predicate,
                       left_access_plans,
                       right_access_plans);
  });
  return EqualityJoinBitcode{std::move(left_hasher), std::move(right_hasher), std::move(predicate)};
}

}  // namespace dbcompiler
