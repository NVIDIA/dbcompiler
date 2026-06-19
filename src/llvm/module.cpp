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

#include <llvm/ADT/SmallVector.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Type.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/TargetParser/Triple.h>

namespace dbcompiler {

namespace {

constexpr char const* nvptx64_triple = "nvptx64-nvidia-cuda";
constexpr char const* nvptx64_data_layout =
  "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-v16:"
  "16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64";

constexpr int nvvm_ir_major_version    = 2;
constexpr int nvvm_ir_minor_version    = 0;
constexpr int nvvm_debug_major_version = 3;
constexpr int nvvm_debug_minor_version = 1;

void attach_nvvm_ir_version(llvm::Module& module, llvm::LLVMContext& context)
{
  auto* int32_ty   = llvm::Type::getInt32Ty(context);
  auto const as_md = [&](int value) {
    return llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(int32_ty, value));
  };
  auto* version_node = llvm::MDNode::get(context,
                                         {as_md(nvvm_ir_major_version),
                                          as_md(nvvm_ir_minor_version),
                                          as_md(nvvm_debug_major_version),
                                          as_md(nvvm_debug_minor_version)});
  module.getOrInsertNamedMetadata("nvvmir.version")->addOperand(version_node);
}

}  // namespace

std::unique_ptr<llvm::Module> create_nvvm_module(char const* name, llvm::LLVMContext& context)
{
  auto module = std::make_unique<llvm::Module>(name, context);
  module->setTargetTriple(llvm::Triple{nvptx64_triple});
  module->setDataLayout(nvptx64_data_layout);
  attach_nvvm_ir_version(*module, context);
  return module;
}

std::vector<char> serialize_to_bitcode(llvm::Module const& module)
{
  llvm::SmallVector<char, 0> buffer;
  llvm::raw_svector_ostream stream{buffer};
  llvm::WriteBitcodeToFile(module, stream);
  return std::vector<char>{buffer.begin(), buffer.end()};
}

}  // namespace dbcompiler
