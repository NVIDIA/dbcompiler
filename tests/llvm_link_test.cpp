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

// Smoke test for the LLVM + libNVVM toolchain wiring established in CMakeLists.txt. Downstream
// emitter / NVVM-compile tests rely on these libraries; this test fails fast if the conda env,
// headers, or linker flags are misconfigured.

#include <gtest/gtest.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/raw_ostream.h>
#include <nvvm.h>

#include <iostream>

namespace {

TEST(LlvmLinkTest, ConstructEmptyModule)
{
  llvm::LLVMContext context;
  llvm::Module module{"smoke", context};
  EXPECT_EQ(module.getName().str(), "smoke");
}

TEST(LlvmLinkTest, EmitMinimalIrFunction)
{
  llvm::LLVMContext context;
  llvm::Module module{"emit_smoke", context};
  llvm::IRBuilder<> builder{context};

  // Build: i32 @forty_two() { ret i32 42 }
  auto* func_ty = llvm::FunctionType::get(builder.getInt32Ty(), /*isVarArg=*/false);
  auto* func =
    llvm::Function::Create(func_ty, llvm::Function::ExternalLinkage, "forty_two", &module);
  auto* entry = llvm::BasicBlock::Create(context, "entry", func);
  builder.SetInsertPoint(entry);
  builder.CreateRet(builder.getInt32(42));

  EXPECT_FALSE(llvm::verifyFunction(*func, &llvm::errs()));
}

TEST(LlvmLinkTest, NvvmApiVersionQueryable)
{
  int major = 0;
  int minor = 0;
  ASSERT_EQ(nvvmVersion(&major, &minor), NVVM_SUCCESS);
  // The NVVM API version is independent of the libnvvm.so.X.Y filename; just log it.
  std::cerr << "  [libNVVM] API version " << major << "." << minor << "\n";
  EXPECT_GT(major, 0);
}

TEST(LlvmLinkTest, NvvmIrVersionQueryable)
{
  int ir_major  = 0;
  int ir_minor  = 0;
  int dbg_major = 0;
  int dbg_minor = 0;
  ASSERT_EQ(nvvmIRVersion(&ir_major, &ir_minor, &dbg_major, &dbg_minor), NVVM_SUCCESS);
  // Log the actual NVVM IR version so the build output records which IR variant this
  // libNVVM accepts. Phase 3 (the LLVM emitter) will emit bitcode compatible with this.
  std::cerr << "  [libNVVM] IR version " << ir_major << "." << ir_minor << ", debug " << dbg_major
            << "." << dbg_minor << "\n";
  EXPECT_GT(ir_major, 0);
}

}  // namespace
