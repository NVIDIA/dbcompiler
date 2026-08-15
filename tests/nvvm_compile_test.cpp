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

// End-to-end smoke for Phase 4: drives the AST through the LLVM emitter, bitcode writer,
// libNVVM compiler, nvJitLink, and cuModuleLoad. The kernel is NOT launched here -- the
// goal is to verify that the new libNVVM path produces a loadable module whose
// filter_predicate symbol is resolvable by filter_kernel at link time. Phase 6 will add
// real execution against data.

#include <dbcompiler/error.hpp>
#include <dbcompiler/llvm/filter.hpp>
#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/plan/column_descriptor.hpp>
#include <dbcompiler/plan/expression.hpp>

#include <cuda.h>
#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <iostream>
#include <memory>
#include <vector>

namespace {

/// Compiles `root` through AST -> emit_filter_bitcode -> libNVVM -> nvJitLink ->
/// CUmodule. Returns the loaded module on success; throws on any pipeline failure.
std::unique_ptr<dbcompiler::LTOIRModule> compile_via_nvvm(dbcompiler::Expression const& root)
{
  // The test predicates reference column 0 as a plain global column.
  std::vector<dbcompiler::ColumnDescriptor> const input_columns{
    dbcompiler::ColumnDescriptor{.type = dbcompiler::DataType{dbcompiler::DataType::INT32}}};
  return std::make_unique<dbcompiler::LTOIRModule>(
    std::vector<dbcompiler::NvrtcSource>{},
    std::vector<dbcompiler::NvvmSource>{
      {dbcompiler::emit_filter_bitcode(root, input_columns), "filter_predicate.bc"}},
    std::vector<dbcompiler::KernelObject>{
      {FILTER_KERNEL_LTOIR_PATH, FILTER_KERNEL_RELOC_PATH, "filter_kernel"}});
}

class NvvmCompileTest : public ::testing::Test {
 protected:
  void SetUp() override
  {
    // Force CUDA primary context init so the driver-API calls inside LTOIRModule find a
    // current context, matching the convention used by FilterTest.
    DBCOMPILER_CUDA_TRY(cudaFree(nullptr));
  }
};

TEST_F(NvvmCompileTest, CompilesSimpleComparisonPredicate)
{
  // AST: col0 > 100
  auto col0 = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  auto lit_100 = std::make_shared<dbcompiler::LiteralExpression>(100);
  dbcompiler::BinaryExpression root{dbcompiler::BinaryOperator::GREATER, col0, lit_100};

  auto ltoir = compile_via_nvvm(root);

  // Symbol resolution: filter_kernel must be present in the loaded cubin.
  CUfunction const kernel = ltoir->get_function("filter_kernel");
  EXPECT_NE(kernel, nullptr);
}

TEST_F(NvvmCompileTest, CompilesEvenRowsPredicate)
{
  // AST: (col0 > 100) AND (col0 < 800) -- same shape as the EvenRows filter test.
  auto col_type = dbcompiler::DataType{dbcompiler::DataType::INT32};
  auto col0_lhs = std::make_shared<dbcompiler::ColumnRefExpression>(0u, col_type);
  auto lit_100  = std::make_shared<dbcompiler::LiteralExpression>(100);
  auto gt       = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::GREATER, col0_lhs, lit_100);

  auto col0_rhs = std::make_shared<dbcompiler::ColumnRefExpression>(0u, col_type);
  auto lit_800  = std::make_shared<dbcompiler::LiteralExpression>(800);
  auto lt       = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::LESS, col0_rhs, lit_800);

  dbcompiler::BinaryExpression root{dbcompiler::BinaryOperator::LOGICAL_AND, gt, lt};

  auto ltoir = compile_via_nvvm(root);
  EXPECT_NE(ltoir->get_function("filter_kernel"), nullptr);
}

TEST_F(NvvmCompileTest, JitTimingsBreakdownIsPopulated)
{
  auto col0 = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  auto lit = std::make_shared<dbcompiler::LiteralExpression>(100);
  dbcompiler::BinaryExpression root{dbcompiler::BinaryOperator::GREATER, col0, lit};

  auto ltoir    = compile_via_nvvm(root);
  auto const& t = ltoir->jit_timings();

  // The source compile, kernel object read, jitlink, and module load all ran.
  EXPECT_GT(t.compile_ms, 0.0);
  EXPECT_GT(t.fatbin_load_ms, 0.0);
  EXPECT_GT(t.jitlink_ms, 0.0);
  EXPECT_GT(t.module_load_ms, 0.0);
  EXPECT_GT(t.ltoir_size, 0u);
  EXPECT_GT(t.kernel_object_size, 0u);
  EXPECT_GT(t.cubin_size, 0u);

  std::cerr << "  [NVVM JIT] compile=" << t.compile_ms << "ms  "
            << "fatbin_load=" << t.fatbin_load_ms << "ms  "
            << "jitlink=" << t.jitlink_ms << "ms  "
            << "module_load=" << t.module_load_ms << "ms  "
            << "(ltoir=" << t.ltoir_size << "B, "
            << "kernel_obj=" << t.kernel_object_size << "B, "
            << "cubin=" << t.cubin_size << "B)\n";
}

}  // namespace
