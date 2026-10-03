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
#include <optional>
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

void emit_row_hash(llvm::Module& module,
                   char const* symbol_name,
                   std::vector<KeyColumn> const& keys,
                   std::vector<std::optional<AccessPlan>> const& access_plans)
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
                        std::vector<KeyColumn> const& probe_keys,
                        std::vector<KeyColumn> const& build_keys,
                        Expression const* residual_predicate,
                        std::vector<std::optional<AccessPlan>> const& probe_access_plans,
                        std::vector<std::optional<AccessPlan>> const& build_access_plans,
                        JoinProbeSide probe_side)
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
  llvm::Value* probe_columns             = &*arguments++;
  probe_columns->setName("probe_cols");
  llvm::Value* probe_shared_base = &*arguments++;
  probe_shared_base->setName("probe_shared");
  llvm::Value* probe_local_idx = &*arguments++;
  probe_local_idx->setName("probe_local_idx");
  llvm::Value* probe_global_idx = &*arguments++;
  probe_global_idx->setName("probe_global_idx");
  llvm::Value* build_columns = &*arguments++;
  build_columns->setName("build_cols");
  llvm::Value* build_row_idx = &*arguments++;
  build_row_idx->setName("build_row_idx");

  llvm::BasicBlock* entry = llvm::BasicBlock::Create(context, "entry", function);
  llvm::IRBuilder<> builder{entry};
  DualIndexAccess probe_access{
    probe_columns, probe_shared_base, probe_local_idx, probe_global_idx, probe_access_plans};
  DualIndexAccess build_access{build_columns,
                               llvm::ConstantPointerNull::get(pointer_type),
                               build_row_idx,
                               build_row_idx,
                               build_access_plans};
  // Residual expressions still use logical left/right sides.
  bool const probe_is_left            = probe_side == JoinProbeSide::left;
  DualIndexAccess const& left_access  = probe_is_left ? probe_access : build_access;
  DualIndexAccess const& right_access = probe_is_left ? build_access : probe_access;

  // A singleton join has no keys, so the residual alone decides the match.
  if (probe_keys.empty()) {
    DBCOMPILER_EXPECTS(residual_predicate != nullptr,
                       "a join predicate without keys must have a residual predicate");
    DBCOMPILER_EXPECTS(residual_predicate->type().type_id() == DataType::BOOL,
                       "singleton-join predicate must have BOOL type");
    ExpressionCompiler compiler{builder, left_access, right_access};
    llvm::Value* matches = compiler.compile(*residual_predicate);
    builder.CreateRet(builder.CreateZExt(matches, i32_type, "predicate_result"));
    return;
  }

  bool const needs_no_match_block = probe_keys.size() > 1 || residual_predicate != nullptr;
  llvm::BasicBlock* no_match_block =
    needs_no_match_block ? llvm::BasicBlock::Create(context, "join_no_match", function) : nullptr;
  llvm::Function* string_equal_helper = nullptr;
  llvm::Value* keys_match             = emit_short_circuit_and_terms(
    builder,
    probe_keys.size(),
    no_match_block,
    "join_next_key",
    [&](std::size_t key_idx) -> llvm::Value* {
      KeyColumn const& probe_key = probe_keys[key_idx];
      KeyColumn const& build_key = build_keys[key_idx];
      ColumnRefExpression const probe_column{probe_key.column_idx, probe_key.type};
      ColumnRefExpression const build_column{build_key.column_idx, build_key.type};
      llvm::Value* probe_value = probe_access.emit_column_data(builder, probe_column);
      llvm::Value* build_value = build_access.emit_column_data(builder, build_column);
      if (probe_key.type.type_id() != DataType::STRING) {
        return builder.CreateICmpEQ(probe_value, build_value, "key_equal");
      }

      if (string_equal_helper == nullptr) {
        string_equal_helper = emit_string_column_equal(module);
      }
      llvm::Value* probe_varlen = probe_access.emit_column_varlen_slot_ptr(builder, probe_column);
      llvm::Value* build_varlen = build_access.emit_column_varlen_slot_ptr(builder, build_column);
      return builder.CreateCall(string_equal_helper,
                                {probe_value, probe_varlen, build_value, build_varlen},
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

void emit_rle_probe_hash(llvm::Module& module)
{
  llvm::LLVMContext& context        = module.getContext();
  llvm::Type* i32_type              = llvm::Type::getInt32Ty(context);
  llvm::Type* i64_type              = llvm::Type::getInt64Ty(context);
  llvm::FunctionType* function_type = llvm::FunctionType::get(i32_type, {i64_type}, false);
  llvm::Function* function          = llvm::Function::Create(
    function_type, llvm::Function::ExternalLinkage, "rle_probe_hash", &module);
  llvm::Value* run_value = function->arg_begin();
  run_value->setName("run_value");

  llvm::BasicBlock* entry = llvm::BasicBlock::Create(context, "entry", function);
  llvm::IRBuilder<> builder{entry};
  // The run value is the key itself, already widened to the i64 the build hasher's column load
  // produces, so the same hash of the same bits comes out.
  builder.CreateRet(
    emit_xxhash32_value(builder, context, run_value, llvm::ConstantInt::get(i32_type, 0)));
}

void emit_rle_probe_residual(llvm::Module& module,
                             Expression const* residual_predicate,
                             std::vector<std::optional<AccessPlan>> const& build_access_plans,
                             std::vector<std::optional<AccessPlan>> const& probe_access_plans,
                             JoinProbeSide probe_side,
                             SizeType probe_key_column_idx)
{
  llvm::LLVMContext& context        = module.getContext();
  llvm::Type* i32_type              = llvm::Type::getInt32Ty(context);
  llvm::Type* i64_type              = llvm::Type::getInt64Ty(context);
  llvm::PointerType* pointer_type   = llvm::PointerType::get(context, /*AddrSpace=*/0);
  llvm::FunctionType* function_type = llvm::FunctionType::get(
    i32_type, {pointer_type, i32_type, pointer_type, i32_type, i64_type}, /*isVarArg=*/false);
  llvm::Function* function = llvm::Function::Create(
    function_type, llvm::Function::ExternalLinkage, "rle_probe_residual", &module);

  llvm::Function::arg_iterator arguments = function->arg_begin();
  llvm::Value* build_columns             = &*arguments++;
  build_columns->setName("build_cols");
  llvm::Value* build_row = &*arguments++;
  build_row->setName("build_row");
  llvm::Value* probe_columns = &*arguments++;
  probe_columns->setName("probe_cols");
  llvm::Value* probe_row = &*arguments++;
  probe_row->setName("probe_row");
  llvm::Value* probe_key = &*arguments++;
  probe_key->setName("probe_key");

  llvm::BasicBlock* entry = llvm::BasicBlock::Create(context, "entry", function);
  llvm::IRBuilder<> builder{entry};
  if (residual_predicate == nullptr) {
    builder.CreateRet(llvm::ConstantInt::get(i32_type, 1));
    return;
  }
  DBCOMPILER_EXPECTS(residual_predicate->type().type_id() == DataType::BOOL,
                     "run-oriented join residual predicate must have BOOL type");
  // Neither side stages a shared-memory tile, so each side's row index serves as both indices.
  llvm::Constant* no_shared_base = llvm::ConstantPointerNull::get(pointer_type);
  DualIndexAccess build_access{
    build_columns, no_shared_base, build_row, build_row, build_access_plans};
  DualIndexAccess probe_access{
    probe_columns, no_shared_base, probe_row, probe_row, probe_access_plans};
  // Residual expressions still use logical left/right sides, which the two build layouts swap.
  bool const probe_is_left            = probe_side == JoinProbeSide::left;
  DualIndexAccess const& left_access  = probe_is_left ? probe_access : build_access;
  DualIndexAccess const& right_access = probe_is_left ? build_access : probe_access;
  ExpressionCompiler compiler{
    builder,
    left_access,
    right_access,
    probe_is_left ? ExpressionInputSide::left : ExpressionInputSide::right,
    probe_key_column_idx,
    probe_key};
  llvm::Value* residual_matches = compiler.compile(*residual_predicate);
  builder.CreateRet(builder.CreateZExt(residual_matches, i32_type, "residual_result"));
}

// Emits the three fragments every run-oriented probe links, with `probe_side` naming which logical
// input the runs come from.
RleJoinBitcode emit_rle_join(std::shared_ptr<Expression const> const& build_key,
                             std::shared_ptr<Expression const> const& probe_key,
                             Expression const* residual_predicate,
                             std::vector<ColumnDescriptor> const& build_columns,
                             std::vector<ColumnDescriptor> const& probe_columns,
                             JoinProbeSide probe_side)
{
  bool const probe_is_left              = probe_side == JoinProbeSide::left;
  char const* const build_side_name     = probe_is_left ? "right" : "left";
  char const* const probe_side_name     = probe_is_left ? "left" : "right";

  std::vector<KeyColumn> const resolved_build_key =
    resolve_keys({build_key}, build_columns, build_side_name);
  std::vector<KeyColumn> const resolved_probe_key =
    resolve_keys({probe_key}, probe_columns, probe_side_name);
  DBCOMPILER_EXPECTS(resolved_build_key.front().type == resolved_probe_key.front().type,
                     "equality-join paired key types must match");
  DBCOMPILER_EXPECTS(resolved_build_key.front().type.type_id() == DataType::INT64,
                     "a run-oriented probe reads only an INT64 key",
                     NotImplementedError);

  std::vector<std::optional<AccessPlan>> const build_access_plans =
    make_access_plans(build_columns, {});
  std::vector<std::optional<AccessPlan>> const probe_access_plans =
    make_access_plans(probe_columns, {});
  NvvmSource build_hasher = emit_symbol_module("row_hash_build", {}, [&](llvm::Module& module) {
    emit_row_hash(module, "row_hash_build", resolved_build_key, build_access_plans);
  });
  NvvmSource probe_hash   = emit_symbol_module(
    "rle_probe_hash", {}, [](llvm::Module& module) { emit_rle_probe_hash(module); });
  NvvmSource residual = emit_symbol_module("rle_probe_residual", {}, [&](llvm::Module& module) {
    emit_rle_probe_residual(module,
                            residual_predicate,
                            build_access_plans,
                            probe_access_plans,
                            probe_side,
                            resolved_probe_key.front().column_idx);
  });
  return RleJoinBitcode{std::move(build_hasher), std::move(probe_hash), std::move(residual)};
}

}  // namespace

EqualityJoinBitcode emit_equality_join(
  std::vector<std::shared_ptr<Expression const>> const& left_keys,
  std::vector<std::shared_ptr<Expression const>> const& right_keys,
  Expression const* residual_predicate,
  std::vector<ColumnDescriptor> const& left_columns,
  std::vector<ColumnDescriptor> const& right_columns,
  JoinProbeSide probe_side,
  std::vector<SizeType> const& probe_preload_columns)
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

  bool const probe_is_left = probe_side == JoinProbeSide::left;
  std::vector<SizeType> const no_preload_columns;
  std::vector<SizeType> const& left_preload_columns =
    probe_is_left ? probe_preload_columns : no_preload_columns;
  std::vector<SizeType> const& right_preload_columns =
    probe_is_left ? no_preload_columns : probe_preload_columns;
  std::vector<std::optional<AccessPlan>> const left_access_plans =
    make_access_plans(left_columns, left_preload_columns);
  std::vector<std::optional<AccessPlan>> const right_access_plans =
    make_access_plans(right_columns, right_preload_columns);
  NvvmSource build_hasher = emit_symbol_module("row_hash_build", {}, [&](llvm::Module& module) {
    emit_row_hash(module,
                  "row_hash_build",
                  probe_is_left ? resolved_right_keys : resolved_left_keys,
                  probe_is_left ? right_access_plans : left_access_plans);
  });
  NvvmSource probe_hasher =
    emit_symbol_module("row_hash_probe", probe_preload_columns, [&](llvm::Module& module) {
      emit_row_hash(module,
                    "row_hash_probe",
                    probe_is_left ? resolved_left_keys : resolved_right_keys,
                    probe_is_left ? left_access_plans : right_access_plans);
    });
  NvvmSource predicate =
    emit_symbol_module("row_predicate", probe_preload_columns, [&](llvm::Module& module) {
      emit_row_predicate(module,
                         probe_is_left ? resolved_left_keys : resolved_right_keys,
                         probe_is_left ? resolved_right_keys : resolved_left_keys,
                         residual_predicate,
                         probe_is_left ? left_access_plans : right_access_plans,
                         probe_is_left ? right_access_plans : left_access_plans,
                         probe_side);
    });
  return EqualityJoinBitcode{
    std::move(build_hasher), std::move(probe_hasher), std::move(predicate)};
}

NvvmSource emit_singleton_join_predicate(Expression const& predicate,
                                         std::vector<ColumnDescriptor> const& left_columns,
                                         std::vector<ColumnDescriptor> const& right_columns,
                                         std::vector<SizeType> const& left_preload_columns)
{
  DBCOMPILER_EXPECTS(predicate.type().type_id() == DataType::BOOL,
                     "singleton-join predicate must have BOOL type");
  std::vector<std::optional<AccessPlan>> const left_access_plans =
    make_access_plans(left_columns, left_preload_columns);
  std::vector<std::optional<AccessPlan>> const right_access_plans =
    make_access_plans(right_columns, /*preload_columns=*/{});
  return emit_symbol_module("row_predicate", left_preload_columns, [&](llvm::Module& module) {
    emit_row_predicate(module,
                       /*probe_keys=*/{},
                       /*build_keys=*/{},
                       &predicate,
                       left_access_plans,
                       right_access_plans,
                       JoinProbeSide::left);
  });
}

RleJoinBitcode emit_rle_semi_join(std::shared_ptr<Expression const> const& build_key,
                                  std::shared_ptr<Expression const> const& probe_key,
                                  Expression const* residual_predicate,
                                  std::vector<ColumnDescriptor> const& build_columns,
                                  std::vector<ColumnDescriptor> const& probe_columns)
{
  return emit_rle_join(
    build_key, probe_key, residual_predicate, build_columns, probe_columns, JoinProbeSide::right);
}

RleJoinBitcode emit_rle_distinct_inner_join(std::shared_ptr<Expression const> const& build_key,
                                            std::shared_ptr<Expression const> const& probe_key,
                                            Expression const* residual_predicate,
                                            std::vector<ColumnDescriptor> const& build_columns,
                                            std::vector<ColumnDescriptor> const& probe_columns)
{
  return emit_rle_join(
    build_key, probe_key, residual_predicate, build_columns, probe_columns, JoinProbeSide::left);
}

}  // namespace dbcompiler
