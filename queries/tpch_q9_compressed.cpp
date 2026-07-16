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

/*
-- TPC-H Query 9
select
        nation,
        o_year,
        sum(amount) as sum_profit
from
        (
                select
                        n_name as nation,
                        extract(year from o_orderdate) as o_year,
                        l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity as amount
                from
                        part, supplier, lineitem, partsupp, orders, nation
                where
                        s_suppkey = l_suppkey
                        and ps_suppkey = l_suppkey
                        and ps_partkey = l_partkey
                        and p_partkey = l_partkey
                        and o_orderkey = l_orderkey
                        and s_nationkey = n_nationkey
                        and p_name like '%green%'
        ) as profit
group by
        nation, o_year
order by
        nation, o_year desc
*/

#include "helper.hpp"
#include "tpch_common.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/operator/filter.hpp>
#include <dbcompiler/operator/global_groupby.hpp>
#include <dbcompiler/operator/inner_join.hpp>
#include <dbcompiler/operator/join_build.hpp>
#include <dbcompiler/operator/local_groupby.hpp>
#include <dbcompiler/operator/materialize.hpp>
#include <dbcompiler/operator/project.hpp>
#include <dbcompiler/operator/single_emitter.hpp>
#include <dbcompiler/operator/sort.hpp>
#include <dbcompiler/operator/table_scan.hpp>
#include <dbcompiler/runtime/compile.hpp>
#include <dbcompiler/runtime/execute.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr dbcompiler::SizeType chunk_size = 200'000'000;

// All join keys are INT64. The single-column hasher source builder is shared via helper.hpp.
// Build-side keys are materialized before every build, so build fragments read dense data; each
// probe fragment states whether its input is dense (a fresh scan) or late-materialized (a join
// output carrying a position list).
using dbcompiler::queries::make_int64_join_hasher_src;
using dbcompiler::queries::make_int64_join_hasher_src_legacy;

// Compound (two-column) INT64 hasher: hash column_a with seed 0, then chain column_b.
std::string make_int64_compound_hasher_src_legacy(std::string const& function_name,
                                                  unsigned int column_a,
                                                  unsigned int column_b)
{
  std::string const a = std::to_string(column_a);
  std::string const b = std::to_string(column_b);
  std::string src     = R"(
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int )" +
                        function_name + R"((void const* const* columns,
                                                 unsigned int row_idx) {
)";
  src += "  unsigned int const* pos_a = column_pos_list(columns, " + a + ");\n";
  src += "  unsigned int const row_a  = pos_a ? pos_a[row_idx] : row_idx;\n";
  src += "  unsigned int const* pos_b = column_pos_list(columns, " + b + ");\n";
  src += "  unsigned int const row_b  = pos_b ? pos_b[row_idx] : row_idx;\n";
  src += "  auto const* keys_a = static_cast<unsigned long long const*>(column_data(columns, " + a +
         "));\n";
  src += "  auto const* keys_b = static_cast<unsigned long long const*>(column_data(columns, " + b +
         "));\n";
  src += "  unsigned int hash = xxhash32(keys_a[row_a], 0u);\n";
  src += "  hash = xxhash32(keys_b[row_b], hash);\n";
  src += "  return hash;\n}\n";
  return src;
}

// Compound (two-column) INT64 probe hasher on the distinct-key probe kernel's dual-index ABI, for
// FOR-bitpacked probe key columns. join3 always TMA-preloads both key columns, so each key is
// decoded from the staged shared tile via `decode_for_bitpack_staged_data`. Hashes the same value
// as `make_int64_compound_hasher_src_legacy` (over the uncompressed build keys) so probe and build
// keys hash equally.
std::string make_int64_compound_hasher_src(std::string const& function_name,
                                           unsigned int column_a,
                                           unsigned int column_b)
{
  std::string const a = std::to_string(column_a);
  std::string const b = std::to_string(column_b);
  std::string src     = R"(
#include <dbcompiler/compression/for_bitpack_device.cuh>
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int )" +
                        function_name + R"((ColumnLayout const* cols,
                                                 void const* shared_base,
                                                 unsigned int local_idx,
                                                 unsigned int global_idx) {
)";
  src +=
    "  unsigned int hash = xxhash32(static_cast<unsigned long long>("
    "decode_for_bitpack_staged_data<long long>(cols, shared_base, " +
    a + ", local_idx)), 0u);\n";
  src +=
    "  hash = xxhash32(static_cast<unsigned long long>("
    "decode_for_bitpack_staged_data<long long>(cols, shared_base, " +
    b + ", local_idx)), hash);\n";
  src += "  return hash;\n}\n";
  return src;
}

// Single-column INT64 equality predicate in logical (left, right) order, resolving each side's
// position list when present.
std::string make_eq_predicate_src_legacy(unsigned int left_col, unsigned int right_col)
{
  std::string const lc = std::to_string(left_col);
  std::string const rc = std::to_string(right_col);
  std::string src      = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ bool row_predicate(void const* const* left_columns,
                                         unsigned int left_row_idx,
                                         void const* const* right_columns,
                                         unsigned int right_row_idx) {
)";
  src += "  unsigned int const* left_pos  = column_pos_list(left_columns, " + lc + ");\n";
  src += "  unsigned int const left_row   = left_pos ? left_pos[left_row_idx] : left_row_idx;\n";
  src += "  unsigned int const* right_pos = column_pos_list(right_columns, " + rc + ");\n";
  src +=
    "  unsigned int const right_row  = right_pos ? right_pos[right_row_idx] : right_row_idx;\n";
  src += "  auto const* left_keys  = static_cast<long long const*>(column_data(left_columns, " +
         lc + "));\n";
  src += "  auto const* right_keys = static_cast<long long const*>(column_data(right_columns, " +
         rc + "));\n";
  src += "  return left_keys[left_row] == right_keys[right_row];\n}\n";
  return src;
}

// Single-column INT64 equality predicate on the distinct-key probe kernel's dual-index ABI. The
// left (probe) key is read from global at the absolute row -- through the column's position list
// when `left_resolve_pos_list` is set; the right (build) key comes from the materialized (dense)
// concatenated build at the absolute build row.
std::string make_eq_predicate_src(unsigned int left_col,
                                  unsigned int right_col,
                                  bool left_resolve_pos_list)
{
  std::string const lc = std::to_string(left_col);
  std::string const rc = std::to_string(right_col);
  std::string src      = R"(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ bool row_predicate(ColumnLayout const* left_cols, void const* left_shared,
                                         unsigned int left_local_idx, unsigned int left_global_idx,
                                         ColumnLayout const* right_cols,
                                         unsigned int right_row_idx) {
)";
  src += "  auto const* left_keys = static_cast<long long const*>(column_data(left_cols, " + lc +
         "));\n";
  src += "  long long const left_key = left_keys[";
  src += left_resolve_pos_list ? "column_pos_list(left_cols, " + lc + ")[left_global_idx]"
                               : "left_global_idx";
  src += "];\n";
  src += "  auto const* right_keys = static_cast<long long const*>(column_data(right_cols, " + rc +
         "));\n";
  src += "  return left_key == right_keys[right_row_idx];\n}\n";
  return src;
}

// Compound equality predicate (left.a == right.a AND left.b == right.b, all INT64) on the
// distinct-key probe kernel's dual-index ABI, for FOR-bitpacked left key columns. join3 always
// TMA-preloads both key columns, so the left keys are decoded from the staged shared tile via
// `decode_for_bitpack_staged_data`; the right keys come from the uncompressed, materialized
// (dense) concatenated build.
std::string make_compound_eq_predicate_src(unsigned int left_a,
                                           unsigned int right_a,
                                           unsigned int left_b,
                                           unsigned int right_b)
{
  std::string const la = std::to_string(left_a);
  std::string const ra = std::to_string(right_a);
  std::string const lb = std::to_string(left_b);
  std::string const rb = std::to_string(right_b);
  std::string src      = R"(
#include <dbcompiler/compression/for_bitpack_device.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ bool row_predicate(ColumnLayout const* left_cols, void const* left_shared,
                                         unsigned int left_local_idx, unsigned int left_global_idx,
                                         ColumnLayout const* right_cols,
                                         unsigned int right_row_idx) {
)";
  src +=
    "  long long const la_key = decode_for_bitpack_staged_data<long long>(left_cols, "
    "left_shared, " +
    la + ", left_local_idx);\n";
  src +=
    "  auto const* ra_keys = static_cast<long long const*>(column_data(right_cols, " + ra + "));\n";
  src += "  if (la_key != ra_keys[right_row_idx]) { return false; }\n";
  src +=
    "  long long const lb_key = decode_for_bitpack_staged_data<long long>(left_cols, "
    "left_shared, " +
    lb + ", left_local_idx);\n";
  src +=
    "  auto const* rb_keys = static_cast<long long const*>(column_data(right_cols, " + rb + "));\n";
  src += "  return lb_key == rb_keys[right_row_idx];\n}\n";
  return src;
}

// p_name like '%green%': true when "green" occurs as a substring. The part scan feeds the filter
// dense rows, so no position-list resolution is needed here.
std::string const part_filter_src = R"q9(
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/nvrtc/string_view.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ bool filter_predicate(ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  unsigned long long const word =
    static_cast<unsigned long long const*>(column_data(cols, 1))[global_idx];
  unsigned short const length = string_length(word);
  char const target[] = {'g', 'r', 'e', 'e', 'n'};
  if (length < sizeof(target)) { return false; }
  char const* chars = string_chars(word, column_varlen(cols, 1));
  for (unsigned short start = 0; start + sizeof(target) <= length; ++start) {
    bool matched = true;
    for (unsigned short offset = 0; offset < sizeof(target); ++offset) {
      if (chars[start + offset] != target[offset]) {
        matched = false;
        break;
      }
    }
    if (matched) { return true; }
  }
  return false;
}
)q9";

// ---------------------------------------------------------------------------------------------
// Group by (n_name, year(o_orderdate)), aggregate sum(amount).
// ---------------------------------------------------------------------------------------------

std::string const local_groupby_hasher_src = R"q9(
#include <dbcompiler/nvrtc/datetime.cuh>
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int row_hash(ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  unsigned long long const name_word =
    static_cast<unsigned long long const*>(column_data(cols, 6))[global_idx];
  unsigned int hash = xxhash32_string(name_word, column_varlen(cols, 6), 0u);
  int const order_year =
    year_from_epoch_days(static_cast<int const*>(column_data(cols, 1))[global_idx]);
  return xxhash32(static_cast<unsigned int>(order_year), hash);
}
)q9";

std::string const local_groupby_comparator_src = R"q9(
#include <dbcompiler/nvrtc/datetime.cuh>
#include <dbcompiler/nvrtc/row_comparator.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ bool row_equal(ColumnLayout const* lhs_cols,
                                     void const* shared_base,
                                     unsigned int lhs_local_idx,
                                     unsigned int lhs_global_idx,
                                     ColumnLayout const* rhs_cols,
                                     unsigned int rhs_global_idx) {
  if (!string_column_equal(
        lhs_cols, 6, lhs_global_idx, rhs_cols, 6, rhs_global_idx)) {
    return false;
  }
  auto const* lhs_dates = static_cast<int const*>(column_data(lhs_cols, 1));
  auto const* rhs_dates = static_cast<int const*>(column_data(rhs_cols, 1));
  int const lhs_year = year_from_epoch_days(lhs_dates[lhs_global_idx]);
  int const rhs_year = year_from_epoch_days(rhs_dates[rhs_global_idx]);
  return lhs_year == rhs_year;
}
)q9";

// sum(amount): the state is a single int64 accumulator (scale-4 fixed point).
std::string const sum_init_src = R"q9(
extern "C" __device__ void aggregate_init(void* state) {
  *static_cast<long long*>(state) = 0;
}
)q9";

std::string const local_update_src = R"q9(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ void aggregate_update(void* state,
                                            ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  // Amount inputs (cols 2-5) are left late-materialized -- only the groupby key columns are
  // materialized -- so resolve each column's position list before indexing. They can carry
  // independent lists; column_pos_list returns nullptr for an already-dense column.
  unsigned int const* pos2 = column_pos_list(cols, 2);
  unsigned int const* pos3 = column_pos_list(cols, 3);
  unsigned int const* pos4 = column_pos_list(cols, 4);
  unsigned int const* pos5 = column_pos_list(cols, 5);
  unsigned int const row2 = pos2 ? pos2[global_idx] : global_idx;
  unsigned int const row3 = pos3 ? pos3[global_idx] : global_idx;
  unsigned int const row4 = pos4 ? pos4[global_idx] : global_idx;
  unsigned int const row5 = pos5 ? pos5[global_idx] : global_idx;
  long long const extendedprice =
    static_cast<long long const*>(column_data(cols, 2))[row2];
  long long const discount =
    static_cast<long long const*>(column_data(cols, 3))[row3];
  long long const quantity =
    static_cast<long long const*>(column_data(cols, 4))[row4];
  long long const supplycost =
    static_cast<long long const*>(column_data(cols, 5))[row5];
  // extendedprice * (1 - discount) - supplycost * quantity, in scale-4 fixed point: each operand is
  // a scale-2 raw integer, (100 - discount) represents (1 - discount) at scale 2, so both products
  // are scale 4.
  long long const amount = extendedprice * (100 - discount) - supplycost * quantity;
  atomicAdd(reinterpret_cast<unsigned long long*>(state), static_cast<unsigned long long>(amount));
}
)q9";

// Local extract: copy the materialized n_name StringView word into output key column 0, the
// extracted year into output key column 1, and the partial sum into output column 2. The operator's
// varlen fixup compacts the long-string bytes the copied word still references.
std::string const local_extract_src = R"q9(
#include <dbcompiler/nvrtc/datetime.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ void aggregate_extract(ColumnLayout const* input_cols,
                                             unsigned int input_global_idx,
                                             void const* state,
                                             void** output_columns,
                                             unsigned int output_row_idx,
                                             unsigned short chunk_idx) {
  auto const* name_in =
    static_cast<unsigned long long const*>(column_data(input_cols, 6));
  auto const* dates_in = static_cast<int const*>(column_data(input_cols, 1));
  static_cast<unsigned long long*>(column_data(output_columns, 0))[output_row_idx] =
    name_in[input_global_idx];
  static_cast<long long*>(column_data(output_columns, 1))[output_row_idx] =
    static_cast<long long>(year_from_epoch_days(dates_in[input_global_idx]));
  static_cast<long long*>(column_data(output_columns, 2))[output_row_idx] =
    *static_cast<long long const*>(state);
}
)q9";

// Global stage: the input is the local partial output [n_name(0), o_year(1), partial_sum(2)]. The
// year is already extracted, so the global fragments read it directly.
std::string const global_groupby_hasher_src = R"q9(
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ unsigned int row_hash(ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  unsigned long long const name_word =
    static_cast<unsigned long long const*>(column_data(cols, 0))[global_idx];
  unsigned int hash = xxhash32_string(name_word, column_varlen(cols, 0), 0u);
  long long const order_year =
    static_cast<long long const*>(column_data(cols, 1))[global_idx];
  return xxhash32(static_cast<unsigned int>(order_year), hash);
}
)q9";

std::string const global_groupby_comparator_src = R"q9(
#include <dbcompiler/nvrtc/row_comparator.cuh>
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ bool row_equal(ColumnLayout const* lhs_cols,
                                     void const* shared_base,
                                     unsigned int lhs_local_idx,
                                     unsigned int lhs_global_idx,
                                     ColumnLayout const* rhs_cols,
                                     unsigned int rhs_global_idx) {
  if (!string_column_equal(
        lhs_cols, 0, lhs_global_idx, rhs_cols, 0, rhs_global_idx)) {
    return false;
  }
  auto const* lhs_years = static_cast<long long const*>(column_data(lhs_cols, 1));
  auto const* rhs_years = static_cast<long long const*>(column_data(rhs_cols, 1));
  return lhs_years[lhs_global_idx] == rhs_years[rhs_global_idx];
}
)q9";

std::string const global_update_src = R"q9(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ void aggregate_update(void* state,
                                            ColumnLayout const* cols,
                                            void const* shared_base,
                                            unsigned int local_idx,
                                            unsigned int global_idx) {
  long long const partial =
    static_cast<long long const*>(column_data(cols, 2))[global_idx];
  atomicAdd(reinterpret_cast<unsigned long long*>(state), static_cast<unsigned long long>(partial));
}
)q9";

// Global extract: write a packed (chunk_idx, row_idx) reference for the string key (resolved
// against the stored partial chunks by the operator's varlen gather), copy the year, and write the
// sum.
std::string const global_extract_src = R"q9(
#include <dbcompiler/nvrtc/table.cuh>

using namespace dbcompiler;

extern "C" __device__ void aggregate_extract(ColumnLayout const* input_cols,
                                             unsigned int input_global_idx,
                                             void const* state,
                                             void** output_columns,
                                             unsigned int output_row_idx,
                                             unsigned short chunk_idx) {
  static_cast<unsigned long long*>(column_data(output_columns, 0))[output_row_idx] =
    static_cast<unsigned long long>(chunk_idx) |
    (static_cast<unsigned long long>(input_global_idx) << 16);
  static_cast<long long*>(column_data(output_columns, 1))[output_row_idx] =
    static_cast<long long const*>(column_data(input_cols, 1))[input_global_idx];
  static_cast<long long*>(column_data(output_columns, 2))[output_row_idx] =
    *static_cast<long long const*>(state);
}
)q9";

double to_ms(std::chrono::steady_clock::duration duration)
{ return std::chrono::duration_cast<std::chrono::microseconds>(duration).count() / 1e3; }

}  // namespace

int main(int argc, char** argv)
{
  auto const cmd_arguments = dbcompiler::queries::parse_cmd_arguments(argc, argv);
  if (!cmd_arguments) { return 1; }

  rmm::cuda_stream_view stream = rmm::cuda_stream_default;
  dbcompiler::queries::MemoryResources memory_resources =
    dbcompiler::queries::make_query_mr(cmd_arguments->input_location);
  rmm::device_async_resource_ref mr         = memory_resources.scratch;
  rmm::device_async_resource_ref storage_mr = memory_resources.storage;

  using dbcompiler::DataType;
  using dbcompiler::NvrtcSource;

  // All identifier columns use INT64 so every join key hashes as one width.
  auto const& dataset = cmd_arguments->dataset_path;
  dbcompiler::Catalog catalog;
  dbcompiler::queries::register_and_load_tpch(
    &catalog,
    "part",
    {"p_partkey", "p_name"},
    {dbcompiler::queries::tpch_table_path(dataset, "part.parquet")},
    {dbcompiler::Compression::NONE, dbcompiler::Compression::NONE},
    chunk_size,
    DataType::INT64,
    stream,
    mr,
    storage_mr);
  dbcompiler::queries::register_and_load_tpch(
    &catalog,
    "supplier",
    {"s_suppkey", "s_nationkey"},
    {dbcompiler::queries::tpch_table_path(dataset, "supplier.parquet")},
    {dbcompiler::Compression::NONE, dbcompiler::Compression::NONE},
    chunk_size,
    DataType::INT64,
    stream,
    mr,
    storage_mr);
  dbcompiler::queries::register_and_load_tpch(
    &catalog,
    "partsupp",
    {"ps_suppkey", "ps_partkey", "ps_supplycost"},
    {dbcompiler::queries::tpch_table_path(dataset, "partsupp.parquet")},
    {dbcompiler::Compression::NONE, dbcompiler::Compression::NONE, dbcompiler::Compression::NONE},
    chunk_size,
    DataType::INT64,
    stream,
    mr,
    storage_mr);
  dbcompiler::queries::register_and_load_tpch(
    &catalog,
    "lineitem",
    {"l_suppkey", "l_partkey", "l_orderkey", "l_extendedprice", "l_discount", "l_quantity"},
    {dbcompiler::queries::tpch_table_path(dataset, "lineitem.parquet")},
    // l_suppkey and l_partkey (the join3 compound probe key) are FOR-bitpacked and TMA-preloaded;
    // the other lineitem columns stay uncompressed.
    {dbcompiler::Compression::FOR_BITPACK,
     dbcompiler::Compression::FOR_BITPACK,
     dbcompiler::Compression::NONE,
     dbcompiler::Compression::NONE,
     dbcompiler::Compression::NONE,
     dbcompiler::Compression::NONE},
    chunk_size,
    DataType::INT64,
    stream,
    mr,
    storage_mr);
  dbcompiler::queries::register_and_load_tpch(
    &catalog,
    "orders",
    {"o_orderkey", "o_orderdate"},
    {dbcompiler::queries::tpch_table_path(dataset, "orders.parquet")},
    {dbcompiler::Compression::NONE, dbcompiler::Compression::NONE},
    chunk_size,
    DataType::INT64,
    stream,
    mr,
    storage_mr);
  dbcompiler::queries::register_and_load_tpch(
    &catalog,
    "nation",
    {"n_nationkey", "n_name"},
    {dbcompiler::queries::tpch_table_path(dataset, "nation.parquet")},
    {dbcompiler::Compression::NONE, dbcompiler::Compression::NONE},
    chunk_size,
    DataType::INT64,
    stream,
    mr,
    storage_mr);
  stream.synchronize();

  // Output schema: nation (STRING), o_year (INT64), sum_profit (DECIMAL64 scale 4).
  std::vector<DataType> const key_column_types  = {DataType{DataType::STRING},
                                                   DataType{DataType::INT64}};
  std::vector<DataType> const agg_column_types  = {DataType{DataType::DECIMAL64, /*scale=*/4}};
  constexpr dbcompiler::SizeType sum_state_size = sizeof(int64_t);

  dbcompiler::initialize_jit_compiler();
  auto const jit_start = std::chrono::steady_clock::now();

  // One build-right hasher on column 0, shared by the three dimension builds (part, supplier,
  // nation) and the fan-out build_join3 (whose l_orderkey key sits at column 0 after the projection
  // in its pipeline below).
  dbcompiler::JoinBuildCodeContainer right_build_col0_code(
    NvrtcSource{make_int64_join_hasher_src_legacy("row_hash_right", 0u, true), "row_hash_right.cu"},
    dbcompiler::JoinBuildSide::right);
  // Compound build-right hasher on (ps_suppkey, ps_partkey) for build_join2.
  dbcompiler::JoinBuildCodeContainer build_join2_code(
    NvrtcSource{make_int64_compound_hasher_src_legacy("row_hash_right", 0u, 1u),
                "row_hash_right.cu"},
    dbcompiler::JoinBuildSide::right);
  dbcompiler::FilterCodeContainer part_filter_code(NvrtcSource{part_filter_src, "part_filter.cu"});

  // join1 probes the partsupp scan (dense); join2 probes join1's late-materialized output; join5
  // probes join4's late-materialized output. join3's fragments decode the always-preloaded
  // FOR-bitpacked keys from the staged shared tile. The fragments bake in those layouts.
  dbcompiler::DistinctKeyInnerJoinProbeCodeContainer join1_code(
    NvrtcSource{make_int64_join_hasher_src("row_hash_left", 1u, /*resolve_pos_list=*/false),
                "row_hash_left.cu"},
    NvrtcSource{make_eq_predicate_src(
                  /*ps_partkey=*/1u, /*p_partkey=*/0u, /*left_resolve_pos_list=*/false),
                "row_predicate.cu"});
  dbcompiler::DistinctKeyInnerJoinProbeCodeContainer join2_code(
    NvrtcSource{make_int64_join_hasher_src("row_hash_left", 0u, /*resolve_pos_list=*/true),
                "row_hash_left.cu"},
    NvrtcSource{make_eq_predicate_src(
                  /*ps_suppkey=*/0u, /*s_suppkey=*/0u, /*left_resolve_pos_list=*/true),
                "row_predicate.cu"});
  dbcompiler::DistinctKeyInnerJoinProbeCodeContainer join3_code(
    NvrtcSource{make_int64_compound_hasher_src("row_hash_left", 0u, 1u), "row_hash_left.cu"},
    NvrtcSource{make_compound_eq_predicate_src(
                  /*l_suppkey=*/0u, /*ps_suppkey=*/0u, /*l_partkey=*/1u, /*ps_partkey=*/1u),
                "row_predicate.cu"});
  dbcompiler::GenericInnerJoinProbeCodeContainer join4_code(
    NvrtcSource{make_int64_join_hasher_src_legacy("row_hash_left", 0u, true), "row_hash_left.cu"},
    NvrtcSource{make_eq_predicate_src_legacy(/*o_orderkey=*/0u, /*l_orderkey=*/0u),
                "row_predicate.cu"});
  dbcompiler::DistinctKeyInnerJoinProbeCodeContainer join5_code(
    NvrtcSource{make_int64_join_hasher_src("row_hash_left", 6u, /*resolve_pos_list=*/true),
                "row_hash_left.cu"},
    NvrtcSource{make_eq_predicate_src(
                  /*s_nationkey=*/6u, /*n_nationkey=*/0u, /*left_resolve_pos_list=*/true),
                "row_predicate.cu"});

  dbcompiler::LocalGroupbyCodeContainer local_code(
    NvrtcSource{local_groupby_hasher_src, "row_hash.cu"},
    NvrtcSource{local_groupby_comparator_src, "row_equal.cu"},
    NvrtcSource{sum_init_src, "aggregate_init.cu"},
    NvrtcSource{local_update_src, "aggregate_update.cu"},
    NvrtcSource{local_extract_src, "aggregate_extract.cu"});
  dbcompiler::GlobalGroupbyCodeContainer global_code(
    NvrtcSource{global_groupby_hasher_src, "row_hash.cu"},
    NvrtcSource{global_groupby_comparator_src, "row_equal.cu"},
    NvrtcSource{sum_init_src, "aggregate_init.cu"},
    NvrtcSource{global_update_src, "aggregate_update.cu"},
    NvrtcSource{global_extract_src, "aggregate_extract.cu"});

  dbcompiler::compile_in_parallel({&right_build_col0_code,
                                   &build_join2_code,
                                   &part_filter_code,
                                   &join1_code,
                                   &join2_code,
                                   &join3_code,
                                   &join4_code,
                                   &join5_code,
                                   &local_code,
                                   &global_code});

  auto const jit_end = std::chrono::steady_clock::now();

  // build_nation owns the n_name bytes the result references, so it outlives the loop for the
  // untimed parquet conversion below.
  std::unique_ptr<dbcompiler::JoinBuildConcatenateOperator> build_nation_holder;
  std::unique_ptr<dbcompiler::Table> result;
  // join3's TMA tile depth (rows/tile); override with Q9_TILE_ROWS for sweeps. Default 1024: at the
  // default 128 the per-tile barrier/staging overhead makes the compressed+preload path ~10% slower
  // than uncompressed, but at 512-1024 it amortizes and the bit-packing bandwidth win takes over
  // (fastest at 1024 on SF100, ~4% faster than uncompressed; it regresses again by 2048 as the
  // larger shared tile lowers occupancy).
  static constexpr dbcompiler::SizeType default_join3_tile_rows = 1024;
  char const* const tile_rows_env                               = std::getenv("Q9_TILE_ROWS");
  dbcompiler::SizeType const join3_tile_rows =
    tile_rows_env != nullptr ? static_cast<dbcompiler::SizeType>(std::atoi(tile_rows_env))
                             : default_join3_tile_rows;
  auto const exec_ms = dbcompiler::queries::time_runs(
    /*num_runs=*/5, /*query_id=*/"TPC-H Q9 (l_suppkey/l_partkey FOR-bitpack + TMA preload)", [&] {
      using dbcompiler::DistinctKeyInnerJoinProbeOperator;
      using dbcompiler::FilterOperator;
      using dbcompiler::GenericInnerJoinProbeOperator;
      using dbcompiler::GlobalGroupbyOperator;
      using dbcompiler::JoinBuildConcatenateOperator;
      using dbcompiler::LocalGroupbyOperator;
      using dbcompiler::MaterializeOperator;
      using dbcompiler::Operator;
      using dbcompiler::ProjectOperator;
      using dbcompiler::SingleEmitter;
      using dbcompiler::TableScanOperator;

      std::unique_ptr<JoinBuildConcatenateOperator> build_nation(new JoinBuildConcatenateOperator(
        &right_build_col0_code, {1u}, {DataType{DataType::STRING}}, /*bloom=*/true));
      {
        // After scan: n_nationkey(0), n_name(1).
        TableScanOperator scan(&catalog, "nation", {0u, 1u}, chunk_size);
        Operator* pipeline[] = {&scan, build_nation.get()};
        // Build a hash map keyed by n_nationkey.
        dbcompiler::execute_single_thread(pipeline, stream, mr);
      }

      JoinBuildConcatenateOperator build_part(&right_build_col0_code, {}, {}, /*bloom=*/true);
      {
        // After scan: p_partkey(0), p_name(1).
        TableScanOperator scan(&catalog, "part", {0u, 1u}, chunk_size);
        MaterializeOperator part_name_preload(
          /*preload_columns=*/{{.column_idx = 1u,
                                .buffers    = dbcompiler::data_buffer | dbcompiler::varlen_buffer}},
          /*resolve_columns=*/{});
        // After filter p_name like '%green%': p_partkey(0), p_name(1).
        FilterOperator filter(&part_filter_code);
        // After project: p_partkey(0).
        ProjectOperator project({0u});
        MaterializeOperator materialize(/*preload_columns=*/{}, /*resolve_columns=*/{0u});
        Operator* pipeline[] = {
          &scan, &part_name_preload, &filter, &project, &materialize, &build_part};
        // Build a hash map keyed by p_partkey.
        dbcompiler::execute_single_thread(pipeline, stream, mr);
      }

      JoinBuildConcatenateOperator build_supplier(
        &right_build_col0_code, {1u}, {DataType{DataType::INT64}}, /*bloom=*/true);
      {
        // After scan: s_suppkey(0), s_nationkey(1).
        TableScanOperator scan(&catalog, "supplier", {0u, 1u}, chunk_size);
        MaterializeOperator materialize(/*preload_columns=*/{}, /*resolve_columns=*/{0u, 1u});
        Operator* pipeline[] = {&scan, &materialize, &build_supplier};
        // Build a hash map keyed by s_suppkey.
        dbcompiler::execute_single_thread(pipeline, stream, mr);
      }

      JoinBuildConcatenateOperator build_join2(
        &build_join2_code,
        {2u, 3u},  // ps_supplycost(2), s_nationkey(3)
        {DataType{DataType::DECIMAL64, /*scale=*/2}, DataType{DataType::INT64}},
        /*bloom=*/true);
      {
        // After scan: ps_suppkey(0), ps_partkey(1), ps_supplycost(2).
        TableScanOperator scan(&catalog, "partsupp", {0u, 1u, 2u}, chunk_size);
        // After join1: ps_suppkey(0), ps_partkey(1), ps_supplycost(2).
        DistinctKeyInnerJoinProbeOperator join1(&join1_code, &build_part);
        // After join2: ps_suppkey(0), ps_partkey(1), ps_supplycost(2), s_nationkey(3).
        DistinctKeyInnerJoinProbeOperator join2(&join2_code, &build_supplier);
        MaterializeOperator materialize(/*preload_columns=*/{},
                                        /*resolve_columns=*/{0u, 1u, 2u, 3u});
        Operator* pipeline[] = {&scan, &join1, &join2, &materialize, &build_join2};
        // Build a hash map keyed by (ps_suppkey, ps_partkey).
        dbcompiler::execute_single_thread(pipeline, stream, mr);
      }

      JoinBuildConcatenateOperator build_join3(
        &right_build_col0_code,
        // l_extendedprice(1), l_discount(2), l_quantity(3), ps_supplycost(4), s_nationkey(5)
        {1u, 2u, 3u, 4u, 5u},
        {DataType{DataType::DECIMAL64, /*scale=*/2},
         DataType{DataType::DECIMAL64, /*scale=*/2},
         DataType{DataType::DECIMAL64, /*scale=*/2},
         DataType{DataType::DECIMAL64, /*scale=*/2},
         DataType{DataType::INT64}},
        /*bloom=*/true);
      {
        // After scan: l_suppkey(0), l_partkey(1), l_orderkey(2), l_extendedprice(3),
        // l_discount(4), l_quantity(5).
        TableScanOperator scan(&catalog, "lineitem", {0u, 1u, 2u, 3u, 4u, 5u}, chunk_size);
        // After join3: l_suppkey(0), l_partkey(1), l_orderkey(2), l_extendedprice(3),
        // l_discount(4), l_quantity(5), ps_supplycost(6), s_nationkey(7).
        // TMA-preload the FOR-bitpacked compound probe key (l_suppkey col 0, l_partkey col 1); the
        // join3 hasher/predicate decode them from the staged shared tile.
        DistinctKeyInnerJoinProbeOperator join3(
          &join3_code, &build_join2, /*tma_preload_columns=*/{0u, 1u}, join3_tile_rows);
        // After project: l_orderkey(0), l_extendedprice(1), l_discount(2), l_quantity(3),
        // ps_supplycost(4), s_nationkey(5). The dead compound key l_suppkey/l_partkey is dropped.
        ProjectOperator project({2u, 3u, 4u, 5u, 6u, 7u});
        MaterializeOperator materialize(/*preload_columns=*/{}, /*resolve_columns=*/{0u});
        Operator* pipeline[] = {&scan, &join3, &project, &materialize, &build_join3};
        dbcompiler::execute_single_thread(pipeline, stream, mr);
      }

      GlobalGroupbyOperator global_groupby(
        &global_code, sum_state_size, {0u, 1u}, key_column_types, agg_column_types);
      {
        // After scan: o_orderkey(0), o_orderdate(1).
        TableScanOperator scan(&catalog, "orders", {0u, 1u}, chunk_size);
        // After join4: o_orderkey(0), o_orderdate(1), l_extendedprice(2), l_discount(3),
        // l_quantity(4), ps_supplycost(5), s_nationkey(6).
        GenericInnerJoinProbeOperator join4(&join4_code, &build_join3);
        // After join5: o_orderkey(0), o_orderdate(1), l_extendedprice(2), l_discount(3),
        // l_quantity(4), ps_supplycost(5), s_nationkey(6), n_name(7).
        DistinctKeyInnerJoinProbeOperator join5(&join5_code, build_nation.get());
        // After project: o_orderkey(0), o_orderdate(1), l_extendedprice(2), l_discount(3),
        // l_quantity(4), ps_supplycost(5), n_name(6). The dead s_nationkey (col 6) is dropped.
        ProjectOperator project({0u, 1u, 2u, 3u, 4u, 5u, 7u});
        MaterializeOperator materialize(/*preload_columns=*/{}, /*resolve_columns=*/{1u, 6u});
        // After local_groupby: nation(0), o_year(1), partial_sum_profit(2).
        LocalGroupbyOperator local_groupby(
          &local_code, sum_state_size, {6u, 0u}, key_column_types, agg_column_types);
        Operator* pipeline[] = {
          &scan, &join4, &join5, &project, &materialize, &local_groupby, &global_groupby};
        dbcompiler::execute_single_thread(pipeline, stream, mr);
      }

      // ORDER BY nation ASC, o_year DESC.
      // After emit_groupby: nation(0), o_year(1), sum_profit(2).
      SingleEmitter<GlobalGroupbyOperator> emit_groupby(&global_groupby);
      // After global_sort: nation(0), o_year(1), sum_profit(2).
      dbcompiler::PrecompiledGlobalSortOperator global_sort(
        {{.column_idx = 0}, {.column_idx = 1, .ascending = false}});
      Operator* sort_pipeline[] = {&emit_groupby, &global_sort};
      dbcompiler::execute_single_thread(sort_pipeline, stream, mr);

      result              = global_sort.release_result();
      build_nation_holder = std::move(build_nation);
      stream.synchronize();
    });

  dbcompiler::queries::write_table_to_parquet(std::move(result),
                                              "tpch_q9_compressed.parquet",
                                              {"nation", "o_year", "sum_profit"},
                                              stream,
                                              mr);
  dbcompiler::queries::report_run_timings(to_ms(jit_end - jit_start), exec_ms);

  return 0;
}
