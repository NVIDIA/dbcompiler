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
#include <dbcompiler/operator/sort.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>

#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using dbcompiler::Column;
using dbcompiler::DataType;
using dbcompiler::SizeType;
using dbcompiler::Table;

/// Q21 ORDER BY (numwait DESC, s_name ASC).
std::string const sort_less_src = R"(
#include <dbcompiler/nvrtc/row_comparator.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ bool sort_less(void const* const* columns,
                                     unsigned int lhs_row_idx,
                                     unsigned int rhs_row_idx) {
  long long const lhs_numwait =
    static_cast<long long const*>(column_data(columns, 1))[lhs_row_idx];
  long long const rhs_numwait =
    static_cast<long long const*>(column_data(columns, 1))[rhs_row_idx];
  if (lhs_numwait != rhs_numwait) { return lhs_numwait > rhs_numwait; }
  return string_column_compare(columns, 0, lhs_row_idx, columns, 0, rhs_row_idx) < 0;
}
)";

constexpr int supplier_id_max = 1'000'000;  ///< Closed-interval upper bound for s_name IDs.
constexpr int bench_iters     = 6;          ///< First iteration is dropped as warm-up.

/// Configurable benchmark size; defaults to 40'000 and is overridable from the command line
/// (e.g. `./sort_bench_test --num-rows=200000`). Parsed in main() before RUN_ALL_TESTS.
SizeType bench_num_rows = 40'000;

class SortBench : public dbcompiler::test::TestWithRmm {
 protected:
  void SetUp() override
  {
    // Force the primary context to come up before the first driver-API call.
    DBCOMPILER_CUDA_TRY(cudaFree(nullptr));
  }
};

/// Generates the host-side `s_name` and `numwait` vectors for a Q21-shaped input table.
///
/// `s_name[i]` is "Supplier#" + a 9-digit zero-padded ID drawn from [1, 10^6]. Since these
/// are groupby keys, they are unique. 
/// `numwait[i]` is uniform in [1, 100] (stored as INT64 to match Q21's actual schema) and
/// may repeat freely.
///
struct Q21HostData {
  std::vector<std::string> s_names;
  std::vector<int64_t> numwait;
};
Q21HostData build_q21_host_data(SizeType num_rows, std::uint64_t seed)
{
  DBCOMPILER_EXPECTS(num_rows <= supplier_id_max,
                     "num_rows must be <= 10^6 to keep supplier IDs unique");

  std::mt19937_64 rng{seed};

  // Partial Fisher-Yates: only the first `num_rows` slots of [1..10^6] need to be settled.
  // Each slot picks one random remaining ID; the rest stay in any order we don't read.
  std::vector<int> ids(supplier_id_max);
  std::iota(ids.begin(), ids.end(), 1);
  for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    std::uniform_int_distribution<int> pick(static_cast<int>(row_idx), supplier_id_max - 1);
    std::swap(ids[row_idx], ids[pick(rng)]);
  }

  Q21HostData data;
  data.s_names.resize(num_rows);
  data.numwait.resize(num_rows);
  std::uniform_int_distribution<int> numwait_dist(1, 100);
  for (SizeType row_idx = 0; row_idx < num_rows; ++row_idx) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "Supplier#%09d", ids[row_idx]);
    data.s_names[row_idx] = buf;
    data.numwait[row_idx] = numwait_dist(rng);
  }
  return data;
}

std::unique_ptr<Table> build_q21_table(Q21HostData const& host_data,
                                       rmm::cuda_stream_view stream,
                                       rmm::device_async_resource_ref mr)
{
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(dbcompiler::test::make_string_column(host_data.s_names, stream, mr));
  columns.push_back(dbcompiler::test::make_int64_column(host_data.numwait, stream));
  return std::make_unique<Table>(static_cast<SizeType>(host_data.s_names.size()),
                                 std::move(columns));
}

/// Writes the generated Q21 input to a CSV file.
void dump_q21_host_data_to_csv(Q21HostData const& host_data, std::string const& path)
{
  std::ofstream out{path};
  DBCOMPILER_EXPECTS(out.is_open(), "failed to open " + path + " for writing");
  out << "s_name,numwait\n";
  auto const num_rows = host_data.s_names.size();
  for (std::size_t row_idx = 0; row_idx < num_rows; ++row_idx) {
    out << host_data.s_names[row_idx] << ',' << host_data.numwait[row_idx] << '\n';
  }
}

/// Computes the expected sorted permutation on host using std::sort.
std::vector<SizeType> expected_q21_order(Q21HostData const& host_data)
{
  std::vector<SizeType> indices(host_data.numwait.size());
  std::iota(indices.begin(), indices.end(), 0);
  std::sort(indices.begin(), indices.end(), [&](SizeType lhs, SizeType rhs) {
    if (host_data.numwait[lhs] != host_data.numwait[rhs]) {
      return host_data.numwait[lhs] > host_data.numwait[rhs];
    }
    return host_data.s_names[lhs] < host_data.s_names[rhs];
  });
  return indices;
}

/// Reads the shared pos_list off a sorted table and copies it to host.
std::vector<SizeType> read_pos_list(Table const& sorted, rmm::cuda_stream_view stream)
{
  auto const& pos_list = sorted.column(0)->pos_list();
  std::vector<SizeType> host_pos_list(pos_list->size());
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(host_pos_list.data(),
                                      pos_list->data(),
                                      pos_list->size() * sizeof(SizeType),
                                      cudaMemcpyDeviceToHost,
                                      stream.value()));
  stream.synchronize();
  return host_pos_list;
}

TEST_F(SortBench, Q21OrderByBitonic)
{
  auto const host_data = build_q21_host_data(bench_num_rows, /*seed=*/42);
  dump_q21_host_data_to_csv(host_data, "q21_synthetic.csv");

  dbcompiler::SortCodeContainer sort_code(
    dbcompiler::NvrtcSource{sort_less_src, "sort_less.cu"});
  dbcompiler::SortOperator sort_op(&sort_code);

  // Correctness pass before the benchmark loop.
  {
    auto const expected = expected_q21_order(host_data);

    auto input = build_q21_table(host_data, stream(), mr());
    std::unique_ptr<Table> sorted;
    sort_op.execute(std::move(input), sorted, stream(), mr());
    auto const actual = read_pos_list(*sorted, stream());

    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t output_idx = 0; output_idx < expected.size(); ++output_idx) {
      ASSERT_EQ(actual[output_idx], expected[output_idx])
        << "GPU sort disagrees with std::sort reference at output_idx=" << output_idx
        << " (actual phys row=" << actual[output_idx]
        << " numwait=" << host_data.numwait[actual[output_idx]] << " s_name="
        << host_data.s_names[actual[output_idx]] << "; expected phys row=" << expected[output_idx]
        << " numwait=" << host_data.numwait[expected[output_idx]]
        << " s_name=" << host_data.s_names[expected[output_idx]] << ")";
    }
  }

  std::vector<double> elapsed_ms;
  elapsed_ms.reserve(bench_iters);

  for (int iter = 0; iter < bench_iters; ++iter) {
    auto input = build_q21_table(host_data, stream(), mr());
    stream().synchronize();

    auto const start = std::chrono::steady_clock::now();
    std::unique_ptr<Table> sorted;
    sort_op.execute(std::move(input), sorted, stream(), mr());
    stream().synchronize();
    auto const end = std::chrono::steady_clock::now();

    elapsed_ms.push_back(
      std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1e3);
    ASSERT_NE(sorted, nullptr);
    EXPECT_EQ(sorted->num_rows(), bench_num_rows);
  }

  std::vector<double> steady_state(elapsed_ms.begin() + 1, elapsed_ms.end());
  std::sort(steady_state.begin(), steady_state.end());
  double const min = steady_state.front();
  double const max = steady_state.back();
  double const median =
    steady_state[steady_state.size() / 2];
  double sum = 0.0;
  for (auto t : steady_state) { sum += t; }
  double const mean = sum / steady_state.size();

  std::cout << "[Q21 sort] num_rows=" << bench_num_rows << " iters=" << bench_iters
            << " warmup_ms=" << elapsed_ms.front() << " steady{min=" << min << ",median=" << median
            << ",mean=" << mean << ",max=" << max << "} all_ms=[";
  for (std::size_t iter_idx = 0; iter_idx < elapsed_ms.size(); ++iter_idx) {
    std::cout << (iter_idx == 0 ? "" : ",") << elapsed_ms[iter_idx];
  }
  std::cout << "]\n";
}

}  // namespace

/// Custom test entry point so we can accept `--num-rows=N` on the command line. Anything
/// gtest consumes (its own `--gtest_*` flags) is stripped by InitGoogleTest first; what
/// remains is scanned for our flag.
int main(int argc, char** argv)
{
  ::testing::InitGoogleTest(&argc, argv);
  constexpr char const* num_rows_flag = "--num-rows=";
  std::size_t const num_rows_flag_len = std::char_traits<char>::length(num_rows_flag);
  for (int arg_idx = 1; arg_idx < argc; ++arg_idx) {
    std::string const arg{argv[arg_idx]};
    if (arg.rfind(num_rows_flag, 0) == 0) {
      bench_num_rows = static_cast<SizeType>(std::stoi(arg.substr(num_rows_flag_len)));
    } else {
      std::cerr << "sort_bench_test: unrecognized argument '" << arg << "'\n";
      return 1;
    }
  }
  std::cout << "[Q21 sort] bench_num_rows=" << bench_num_rows << "\n";
  return RUN_ALL_TESTS();
}
