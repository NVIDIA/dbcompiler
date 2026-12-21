/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "module.hpp"
#include "types.hpp"

#include <dbcompiler/codegen/access_plan.hpp>
#include <dbcompiler/codegen/slot_map.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/llvm/column_access.hpp>
#include <dbcompiler/llvm/expression_compiler.hpp>
#include <dbcompiler/llvm/project.hpp>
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

llvm::Type* project_storage_type(llvm::LLVMContext& context, DataType type)
{
  DBCOMPILER_EXPECTS(!type.nullable() || type.type_id() == DataType::FLOAT64,
                     "nullable project expressions require FLOAT64",
                     NotImplementedError);
  return type.type_id() == DataType::BOOL ? llvm::Type::getInt8Ty(context)
                                          : fixed_width_llvm_type(context, type);
}

void generate_project_row(llvm::Module& module,
                          std::vector<std::shared_ptr<Expression const>> const& expressions,
                          std::vector<std::optional<AccessPlan>> const& access_plans)
{
  DBCOMPILER_EXPECTS(!expressions.empty(), "emit_project_bitcode requires at least one expression");

  // Function signature:
  // void (ColumnLayout const* cols, void const* shared_base, SizeType local_idx, SizeType
  // global_idx, void* const* output_columns);
  llvm::LLVMContext& context = module.getContext();
  llvm::Type* void_type      = llvm::Type::getVoidTy(context);
  llvm::Type* pointer_type   = llvm::PointerType::get(context, /*AddrSpace=*/0);
  llvm::Type* i32_type       = llvm::Type::getInt32Ty(context);
  llvm::FunctionType* function_type =
    llvm::FunctionType::get(void_type,
                            {pointer_type, pointer_type, i32_type, i32_type, pointer_type},
                            /*isVarArg=*/false);
  llvm::Function* function =
    llvm::Function::Create(function_type, llvm::Function::ExternalLinkage, "project_row", &module);

  llvm::Function::arg_iterator arguments = function->arg_begin();
  llvm::Value* columns                   = &*arguments++;
  columns->setName("cols");
  llvm::Value* shared_base = &*arguments++;
  shared_base->setName("shared_base");
  llvm::Value* local_idx = &*arguments++;
  local_idx->setName("local_idx");
  llvm::Value* global_idx = &*arguments++;
  global_idx->setName("global_idx");
  llvm::Value* output_columns = &*arguments++;
  output_columns->setName("output_columns");

  llvm::BasicBlock* entry = llvm::BasicBlock::Create(context, "entry", function);
  llvm::IRBuilder<> builder{entry};
  DualIndexAccess access{columns, shared_base, local_idx, global_idx, access_plans};

  // `output_columns` is the computed table's writable layout, indexed by slot rather than by
  // column: a STRING result owns a varlen slot next to its words, so later columns' slots shift.
  // Assign slots from the same descriptors the operator's table will have so both agree.
  std::vector<ColumnDescriptor> computed_descriptors;
  computed_descriptors.reserve(expressions.size());
  for (std::shared_ptr<Expression const> const& expression : expressions) {
    DBCOMPILER_EXPECTS(expression != nullptr, "project expressions must not be null");
    computed_descriptors.push_back(ColumnDescriptor{expression->type()});
  }
  SlotMap const output_slots = make_slot_map(computed_descriptors);

  for (SizeType expression_idx = 0; expression_idx < expressions.size(); ++expression_idx) {
    std::shared_ptr<Expression const> const& expression = expressions[expression_idx];
    llvm::Type* storage_type = project_storage_type(context, expression->type());
    ExpressionCompiler compiler{builder, access};
    llvm::Value* value = compiler.compile(*expression);
    if (expression->type().type_id() == DataType::BOOL) {
      value = builder.CreateZExt(value, storage_type, "project_bool_value");
    }

    llvm::Value* output_slot = builder.CreateInBoundsGEP(
      pointer_type,
      output_columns,
      llvm::ConstantInt::get(i32_type, output_slots.columns[expression_idx].data),
      "project_output_slot");
    llvm::Value* output_column =
      builder.CreateLoad(pointer_type, output_slot, "project_output_column");
    llvm::Value* output_element =
      builder.CreateInBoundsGEP(storage_type, output_column, global_idx, "project_output_element");
    builder.CreateStore(value, output_element);
    if (expression->type().nullable()) {
      llvm::Value* validity_slot = builder.CreateConstInBoundsGEP1_32(
        pointer_type, output_columns, output_slots.columns[expression_idx].validity);
      llvm::Value* validity = builder.CreateLoad(pointer_type, validity_slot);
      builder.CreateStore(
        builder.CreateZExt(compiler.compile_validity(*expression), builder.getInt8Ty()),
        builder.CreateInBoundsGEP(builder.getInt8Ty(), validity, global_idx));
    }
  }
  builder.CreateRetVoid();
}

}  // namespace

NvvmSource emit_project_bitcode(std::vector<std::shared_ptr<Expression const>> const& expressions,
                                std::vector<ColumnDescriptor> const& input_columns,
                                std::vector<SizeType> const& preload_columns)
{
  std::vector<std::optional<AccessPlan>> const access_plans =
    make_access_plans(input_columns, preload_columns);
  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module = create_nvvm_module("project_row_module", context);
  generate_project_row(*module, expressions, access_plans);
  return NvvmSource{serialize_to_bitcode(*module), "project_row.bc", preload_columns};
}

}  // namespace dbcompiler
