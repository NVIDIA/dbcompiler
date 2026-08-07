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

#include "test_utils.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/filter.hpp>
#include <dbcompiler/runtime/compile.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>

#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace {

/// Wraps a predicate body in the dual-index `filter_predicate` signature the filter kernel
/// expects, as in filter_test.cpp.
dbcompiler::NvrtcSource make_predicate(std::string const& body)
{
  std::string source =
    "#include <dbcompiler/compression/for_bitpack_device.cuh>\n"
    "using namespace dbcompiler;\n"
    "extern \"C\" __device__ unsigned int filter_predicate(\n"
    "    ColumnLayout const* cols, void const* shared_base,\n"
    "    unsigned int local_idx, unsigned int global_idx) {\n"
    "  " +
    body + "\n}\n";
  return dbcompiler::NvrtcSource{std::move(source), "predicate.cu"};
}

/// A column-0 integer threshold predicate body, e.g. `("<", 800)`.
std::string make_threshold_predicate(char const* cmp, int threshold)
{
  return std::string{
           "auto const* c = static_cast<int const*>(slot_ptr(cols, 0u));\n"
           "  return c[global_idx] "} +
         cmp + " " + std::to_string(threshold) + ";";
}

using dbcompiler::test::make_int32_column;

class CompileInParallelTest : public dbcompiler::test::TestWithRmm {
 protected:
  void SetUp() override
  {
    // Force the CUDA runtime to initialize the primary context so compile_in_parallel finds a
    // current context to hand to its workers.
    DBCOMPILER_CUDA_TRY(cudaFree(nullptr));
  }

  /// Filters a fresh 0..999 int32 table through `code` and returns the passing row count.
  dbcompiler::SizeType filtered_row_count(dbcompiler::FilterCodeContainer const& code)
  {
    constexpr dbcompiler::SizeType num_rows = 1000;
    std::vector<int32_t> col_data(num_rows);
    std::iota(col_data.begin(), col_data.end(), 0);
    std::vector<std::unique_ptr<dbcompiler::Column>> columns;
    columns.push_back(make_int32_column(col_data, stream()));
    auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

    dbcompiler::FilterOperator filter(&code);
    std::unique_ptr<dbcompiler::Table> result;
    filter.execute(std::move(table), result, stream(), mr());
    return result->num_rows();
  }
};

TEST_F(CompileInParallelTest, CompilesManyContainersConcurrently)
{
  dbcompiler::FilterCodeContainer above_100(make_predicate(make_threshold_predicate(">", 100)));
  dbcompiler::FilterCodeContainer below_800(make_predicate(make_threshold_predicate("<", 800)));
  dbcompiler::FilterCodeContainer below_250(make_predicate(make_threshold_predicate("<", 250)));
  dbcompiler::FilterCodeContainer all_pass(make_predicate("return true;"));
  EXPECT_FALSE(above_100.is_compiled());

  dbcompiler::compile_in_parallel({&above_100, &below_800, &below_250, &all_pass});

  EXPECT_TRUE(above_100.is_compiled());
  EXPECT_TRUE(below_800.is_compiled());
  EXPECT_TRUE(below_250.is_compiled());
  EXPECT_TRUE(all_pass.is_compiled());
  EXPECT_GT(above_100.jit_timings().cubin_size, 0u);

  EXPECT_EQ(filtered_row_count(above_100), 899u);
  EXPECT_EQ(filtered_row_count(below_800), 800u);
  EXPECT_EQ(filtered_row_count(below_250), 250u);
  EXPECT_EQ(filtered_row_count(all_pass), 1000u);
}

TEST_F(CompileInParallelTest, CompilesSingleContainerWithExplicitThreadCount)
{
  dbcompiler::FilterCodeContainer code(make_predicate("return true;"));
  dbcompiler::compile_in_parallel({&code}, /*num_threads=*/2);
  EXPECT_TRUE(code.is_compiled());
  EXPECT_EQ(filtered_row_count(code), 1000u);
}

TEST_F(CompileInParallelTest, RejectsSecondCompile)
{
  dbcompiler::FilterCodeContainer code(make_predicate("return true;"));
  code.compile();
  EXPECT_THROW(code.compile(), dbcompiler::LogicError);
  EXPECT_THROW(dbcompiler::compile_in_parallel({&code}), dbcompiler::LogicError);
}

TEST_F(CompileInParallelTest, RejectsNullAndDuplicateContainers)
{
  dbcompiler::FilterCodeContainer code(make_predicate("return true;"));
  EXPECT_THROW(dbcompiler::compile_in_parallel({nullptr}), dbcompiler::LogicError);
  EXPECT_THROW(dbcompiler::compile_in_parallel({&code, &code}), dbcompiler::LogicError);
}

TEST_F(CompileInParallelTest, DeduplicatesIdenticalSourcesAcrossContainers)
{
  // Two containers with byte-identical predicates plus one with a distinct predicate: the
  // duplicate compiles once and is shared, the distinct one is never deduplicated.
  dbcompiler::NvrtcSource const shared_source = make_predicate(make_threshold_predicate("<", 800));
  dbcompiler::FilterCodeContainer below_800_first(shared_source);
  dbcompiler::FilterCodeContainer below_800_second(shared_source);
  dbcompiler::FilterCodeContainer above_100(make_predicate(make_threshold_predicate(">", 100)));

  dbcompiler::compile_in_parallel({&below_800_first, &below_800_second, &above_100});

  // Which of the two identical containers wins the compile is scheduling-dependent, so only the
  // sum of their dedup counts is deterministic.
  EXPECT_EQ(below_800_first.jit_timings().deduped_fragments +
              below_800_second.jit_timings().deduped_fragments,
            1u);
  EXPECT_EQ(above_100.jit_timings().deduped_fragments, 0u);

  EXPECT_EQ(filtered_row_count(below_800_first), 800u);
  EXPECT_EQ(filtered_row_count(below_800_second), 800u);
  EXPECT_EQ(filtered_row_count(above_100), 899u);
}

TEST_F(CompileInParallelTest, DeduplicatesWithSingleThread)
{
  // One worker forces the duplicate task to run strictly after the producing compile finished,
  // covering the ready-future path of the cache (no blocking wait).
  dbcompiler::NvrtcSource const shared_source = make_predicate("return true;");
  dbcompiler::FilterCodeContainer all_pass_first(shared_source);
  dbcompiler::FilterCodeContainer all_pass_second(shared_source);

  dbcompiler::compile_in_parallel({&all_pass_first, &all_pass_second}, /*num_threads=*/1);

  EXPECT_EQ(all_pass_first.jit_timings().deduped_fragments +
              all_pass_second.jit_timings().deduped_fragments,
            1u);
  EXPECT_EQ(filtered_row_count(all_pass_first), 1000u);
  EXPECT_EQ(filtered_row_count(all_pass_second), 1000u);
}

TEST_F(CompileInParallelTest, PropagatesCompileErrors)
{
  dbcompiler::FilterCodeContainer good(make_predicate("return true;"));
  dbcompiler::FilterCodeContainer bad(make_predicate("this is not valid C++;"));
  EXPECT_THROW(dbcompiler::compile_in_parallel({&good, &bad}), dbcompiler::CUDAError);
  EXPECT_FALSE(bad.is_compiled());
}

}  // namespace
