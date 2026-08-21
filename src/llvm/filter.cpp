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

#include "filter_internal.hpp"
#include "module.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/llvm/column_access.hpp>
#include <dbcompiler/llvm/expression_compiler.hpp>
#include <dbcompiler/llvm/filter.hpp>
#include <dbcompiler/plan/expression.hpp>

#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Type.h>

#include <memory>
#include <optional>
#include <vector>

namespace dbcompiler {

namespace {

void generate_filter_predicate(llvm::Module& module,
                               Expression const& root,
                               std::vector<std::optional<AccessPlan>> const& access_plans)
{
  DBCOMPILER_EXPECTS(root.type().type_id() == DataType::BOOL,
                     "filter predicate root expression must have BOOL type");

  auto& context = module.getContext();
  auto* ptr_ty  = llvm::PointerType::get(context, /*AddrSpace=*/0);
  auto* i32_ty  = llvm::Type::getInt32Ty(context);

  // Conditions remain i1 inside the fragment, but the cross-producer ABI returns i32.
  auto* func_ty =
    llvm::FunctionType::get(i32_ty, {ptr_ty, ptr_ty, i32_ty, i32_ty}, /*isVarArg=*/false);
  auto* func =
    llvm::Function::Create(func_ty, llvm::Function::ExternalLinkage, "filter_predicate", &module);

  auto args_it = func->arg_begin();
  auto* cols   = &*args_it++;
  cols->setName("cols");
  auto* shared_base = &*args_it++;
  shared_base->setName("shared_base");
  auto* local_idx = &*args_it++;
  local_idx->setName("local_idx");
  auto* global_idx = &*args_it++;
  global_idx->setName("global_idx");

  auto* entry = llvm::BasicBlock::Create(context, "entry", func);
  llvm::IRBuilder<> builder{entry};
  DualIndexAccess access{cols, shared_base, local_idx, global_idx, access_plans};
  ExpressionCompiler compiler{builder, access};
  auto* result = compiler.compile(root);
  builder.CreateRet(builder.CreateZExt(result, i32_ty, "predicate_result"));
}

}  // namespace

std::vector<char> emit_filter_bitcode_from_access_plans(
  Expression const& root, std::vector<std::optional<AccessPlan>> const& access_plans)
{
  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module = create_nvvm_module("filter_predicate_module", context);
  generate_filter_predicate(*module, root, access_plans);
  return serialize_to_bitcode(*module);
}

NvvmSource emit_filter_bitcode(Expression const& root,
                               std::vector<ColumnDescriptor> const& input_columns,
                               std::vector<SizeType> const& preload_columns)
{
  std::vector<std::optional<AccessPlan>> const access_plans =
    make_access_plans(input_columns, preload_columns);
  return NvvmSource{emit_filter_bitcode_from_access_plans(root, access_plans),
                    "filter_predicate.bc",
                    preload_columns};
}

}  // namespace dbcompiler
