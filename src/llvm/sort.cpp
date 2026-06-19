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

#include "module.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/llvm/sort.hpp>

#include <llvm/IR/Function.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>

#include <vector>

namespace dbcompiler {

namespace {

llvm::Function* generate_sort_less(llvm::Module& module,
                                   const std::vector<std::pair<Expression const&, bool>>& sort_keys)
{
  throw NotImplementedError{"We don't support llvm codegen for sort predicates yet."};
  return nullptr;
}

}  // namespace

std::vector<char> emit_sort_bitcode(
  const std::vector<std::pair<Expression const&, bool>>& sort_keys)
{
  llvm::LLVMContext context;
  auto module = create_nvvm_module("sort_less_module", context);
  generate_sort_less(*module, sort_keys);
  return serialize_to_bitcode(*module);
}

}  // namespace dbcompiler
