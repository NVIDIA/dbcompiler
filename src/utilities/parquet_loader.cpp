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

#include <dbcompiler/compression/column_encoding.hpp>
#include <dbcompiler/compression/delta_bitpack.hpp>
#include <dbcompiler/compression/dictionary.hpp>
#include <dbcompiler/compression/for_bitpack.hpp>
#include <dbcompiler/compression/linear.hpp>
#include <dbcompiler/compression/rle.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/runtime/cluster_control_plane.hpp>
#include <dbcompiler/runtime/topology.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/cudf_conversion.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/utilities/cpu_affinity.hpp>
#include <dbcompiler/utilities/device.hpp>
#include <dbcompiler/utilities/fingerprint.hpp>
#include <dbcompiler/utilities/parquet_loader.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_metadata.hpp>
#include <cudf/io/types.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>

#include <rmm/device_buffer.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <memory>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace dbcompiler {
namespace {

struct RowGroupRef {
  std::size_t file_idx;
  cudf::size_type row_group_idx;
};

struct ChunkDescriptor {
  std::vector<RowGroupRef> row_groups;
  std::size_t num_rows = 0;
};

// Reads parquet metadata before loading data to validate that projected columns exist and can be
// cast to the catalog schema. Returns row counts for each file's row groups so the load can build
// balanced chunk descriptors without rereading data pages.
std::vector<std::vector<std::size_t>> run_metadata_pre_pass(
  std::vector<std::string> const& parquet_paths,
  std::vector<std::string> const& column_names,
  std::vector<CatalogColumnSchema> const& schema)
{
  std::vector<std::vector<std::size_t>> row_group_row_counts(parquet_paths.size());
  std::vector<cudf::data_type> parquet_column_types;
  parquet_column_types.reserve(column_names.size());
  for (std::size_t file_idx = 0; file_idx < parquet_paths.size(); ++file_idx) {
    auto const& path        = parquet_paths[file_idx];
    auto const metadata     = cudf::io::read_parquet_metadata(cudf::io::source_info{path});
    auto const& schema_root = metadata.schema().root();

    std::unordered_map<std::string, cudf::io::parquet_column_schema const*> column_lookup;
    column_lookup.reserve(schema_root.num_children());
    for (auto const& child : schema_root.children()) {
      column_lookup.emplace(std::string{child.name()}, &child);
    }

    for (std::size_t col_idx = 0; col_idx < column_names.size(); ++col_idx) {
      auto const it = column_lookup.find(column_names[col_idx]);
      DBCOMPILER_EXPECTS(it != column_lookup.end(),
                         "load_parquet_to_catalog: projected column not found in parquet file");
      auto const* col_schema = it->second;
      if (col_schema->num_children() != 0) {
        throw NotImplementedError{
          "load_parquet_to_catalog: nested columns in projection are not supported"};
      }
      auto const parquet_type = col_schema->cudf_type();
      auto const target_type  = dbcompiler_type_to_cudf(schema[col_idx].type);
      if (file_idx == 0) {
        parquet_column_types.push_back(parquet_type);
      } else {
        DBCOMPILER_EXPECTS(
          parquet_type == parquet_column_types[col_idx],
          "load_parquet_to_catalog: projected column parquet type differs across files");
      }
      DBCOMPILER_EXPECTS(
        parquet_type == target_type || cudf::is_supported_cast(parquet_type, target_type),
        "load_parquet_to_catalog: required cast from parquet column type to catalog target type "
        "is not supported by cudf");
    }

    auto const& row_group_meta = metadata.rowgroup_metadata();
    row_group_row_counts[file_idx].reserve(row_group_meta.size());
    for (auto const& row_group : row_group_meta) {
      row_group_row_counts[file_idx].push_back(static_cast<std::size_t>(row_group.at("num_rows")));
    }
  }
  return row_group_row_counts;
}

// Returns the rank that loads a row group, given the row group's first row and row count within
// all rows of the load. Rank r owns the rows [r * total_rows / world_size, (r + 1) * total_rows /
// world_size), and a row group goes to the rank that owns its midpoint. Owners never decrease
// along the input, so every rank receives one consecutive run of row groups, and its row count is
// within one row group of an even split.
std::size_t row_group_owner(std::size_t first_row,
                            std::size_t num_rows,
                            std::size_t total_rows,
                            std::size_t world_size)
{
  if (total_rows == 0) { return 0; }
  // Doubling keeps the midpoint integral. The product can exceed 64 bits for large clusters.
  unsigned __int128 const doubled_midpoint =
    2 * static_cast<unsigned __int128>(first_row) + num_rows;
  unsigned __int128 const owner =
    doubled_midpoint * world_size / (2 * static_cast<unsigned __int128>(total_rows));
  return std::min(static_cast<std::size_t>(owner), world_size - 1);
}

// Groups the row groups this rank owns, numbered across files in input order, into load chunks
// that stay under the soft row limit when possible. A single row group larger than the limit
// remains its own chunk so row groups are never split.
//
// Each rank takes consecutive row groups rather than every world_size-th one. Data is commonly
// stored in key order, and a consecutive run keeps a chunk's keys contiguous, which LINEAR and RLE
// store far more compactly than keys with a jump at every row group.
std::vector<ChunkDescriptor> build_chunk_descriptors(
  std::vector<std::vector<std::size_t>> const& row_group_row_counts,
  std::size_t soft_row_limit,
  std::size_t rank,
  std::size_t world_size)
{
  std::size_t total_rows = 0;
  for (auto const& file_row_counts : row_group_row_counts) {
    total_rows = std::accumulate(file_row_counts.begin(), file_row_counts.end(), total_rows);
  }

  std::vector<ChunkDescriptor> chunks;
  ChunkDescriptor current;
  std::size_t first_row = 0;
  for (std::size_t file_idx = 0; file_idx < row_group_row_counts.size(); ++file_idx) {
    for (std::size_t row_group_idx = 0; row_group_idx < row_group_row_counts[file_idx].size();
         ++row_group_idx) {
      auto const next_rows    = row_group_row_counts[file_idx][row_group_idx];
      std::size_t const owner = row_group_owner(first_row, next_rows, total_rows, world_size);
      first_row += next_rows;
      if (owner != rank) { continue; }
      if (!current.row_groups.empty() && current.num_rows + next_rows > soft_row_limit) {
        chunks.push_back(std::move(current));
        current = {};
      }
      current.row_groups.push_back(
        RowGroupRef{file_idx, static_cast<cudf::size_type>(row_group_idx)});
      current.num_rows += next_rows;
    }
  }
  if (!current.row_groups.empty()) { chunks.push_back(std::move(current)); }
  return chunks;
}

std::unique_ptr<cudf::table> read_chunk(ChunkDescriptor const& chunk,
                                        std::vector<std::string> const& parquet_paths,
                                        std::vector<std::string> const& column_names,
                                        cuda::stream_ref stream,
                                        rmm::device_async_resource_ref mr)
{
  std::vector<std::string> chunk_paths;
  std::vector<std::vector<cudf::size_type>> chunk_row_groups;
  std::size_t prev_file = static_cast<std::size_t>(-1);
  for (auto const& row_group_ref : chunk.row_groups) {
    if (row_group_ref.file_idx != prev_file) {
      chunk_paths.push_back(parquet_paths[row_group_ref.file_idx]);
      chunk_row_groups.emplace_back();
      prev_file = row_group_ref.file_idx;
    }
    chunk_row_groups.back().push_back(row_group_ref.row_group_idx);
  }

  auto options =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{std::move(chunk_paths)})
      .column_names(column_names)
      .row_groups(std::move(chunk_row_groups))
      .build();
  auto result = cudf::io::read_parquet(options, stream, mr);
  return std::move(result.tbl);
}

// Cast each column's cudf type to the catalog's target cudf type. For columns whose null mask
// presence conflicts with the catalog's non-nullable declaration, either strip the mask (if there
// are no actual nulls) or throw. The "catalog nullable but cudf column non-nullable" direction is
// not handled here because attaching an all-valid mask to cudf would force an unnecessary
// allocation; that case is reconciled later by bumping the DBCompiler column's `DataType.nullable`
// flag after `from_cudf`, where a nullable type without a validity mask is a legal state.
std::unique_ptr<cudf::table> cast_and_strip_columns(std::unique_ptr<cudf::table> cudf_table,
                                                    std::vector<CatalogColumnSchema> const& schema,
                                                    cuda::stream_ref stream,
                                                    rmm::device_async_resource_ref mr)
{
  auto columns = cudf_table->release();
  for (std::size_t col_idx = 0; col_idx < columns.size(); ++col_idx) {
    auto const target_type = dbcompiler_type_to_cudf(schema[col_idx].type);
    if (columns[col_idx]->type() != target_type) {
      columns[col_idx] = cudf::cast(columns[col_idx]->view(), target_type, stream, mr);
    }
    if (!schema[col_idx].type.nullable() && columns[col_idx]->nullable()) {
      DBCOMPILER_EXPECTS(!columns[col_idx]->has_nulls(),
                         "load_parquet_to_catalog: parquet column has null values but the catalog "
                         "column is declared non-nullable");
      // After setting the null mask to empty, `nullable()` returns false.
      columns[col_idx]->set_null_mask(rmm::device_buffer{}, 0);
    }
  }
  return std::make_unique<cudf::table>(std::move(columns));
}

// After `from_cudf`, align each column's `DataType.nullable` with the catalog. The only mismatch
// possible at this point is `catalog.nullable() == true` while `column.type().nullable() == false`
// (cudf had no null mask, so `from_cudf` produced a non-nullable type). Reconstruct the column
// with the catalog's `DataType` so `Catalog::append_partition`'s exact-type equality check
// accepts the partition; the validity buffer stays empty, which is a legal state for a nullable
// dbcompiler column.
std::unique_ptr<Table> bump_nullability_to_match_catalog(
  std::unique_ptr<Table> partition, std::vector<CatalogColumnSchema> const& schema)
{
  auto const num_rows = partition->num_rows();
  auto columns        = partition->release();
  for (std::size_t col_idx = 0; col_idx < columns.size(); ++col_idx) {
    if (columns[col_idx]->type() != schema[col_idx].type) {
      auto const column_type = columns[col_idx]->type();
      DBCOMPILER_EXPECTS(
        column_type.type_id() == schema[col_idx].type.type_id() &&
          column_type.scale() == schema[col_idx].type.scale() && !column_type.nullable() &&
          schema[col_idx].type.nullable(),
        "load_parquet_to_catalog: partition column type mismatch after cudf conversion");
      auto contents    = columns[col_idx]->release();
      contents.type    = schema[col_idx].type;
      columns[col_idx] = std::make_unique<Column>(std::move(contents));
    }
  }
  return std::make_unique<Table>(num_rows, std::move(columns));
}

// Compresses/encodes, on the device, each column whose schema requests it. FOR_BITPACK replaces the
// dense data buffer with a whole-column FOR + bit-packing blob, and DELTA_BITPACK with a
// whole-column adjacent-delta one (both non-nullable INT32/DATE/INT64/DECIMAL64 only). RLE replaces
// it with a whole-column run-length-encoding blob (non-nullable INT64 only). DICT
// dictionary-encodes the column in place (dictionary data plus a position list), and a codec named
// for the position list additionally encodes those codes. Encoding consumes the column's existing
// device pointers directly (no D2H/H2D); unsupported cases fail loudly.
std::unique_ptr<Table> compress_partition(std::unique_ptr<Table> partition,
                                          std::vector<CatalogColumnSchema> const& schema,
                                          cuda::stream_ref stream,
                                          rmm::device_async_resource_ref mr)
{
  auto const requests_encoding = [](CatalogColumnSchema const& column_schema) {
    return column_schema.encoding.is_encoded();
  };
  if (std::none_of(schema.begin(), schema.end(), requests_encoding)) { return partition; }

  auto const num_rows = partition->num_rows();
  auto columns        = partition->release();
  for (std::size_t col_idx = 0; col_idx < columns.size(); ++col_idx) {
    ColumnEncoding const& encoding = schema[col_idx].encoding;
    if (!encoding.is_encoded()) { continue; }
    validate_column_encoding(encoding,
                             "load_parquet_to_catalog, column '" + schema[col_idx].name + "'");

    // Dictionary encoding first, because it is what decides what the value stream holds: the
    // distinct values, reached through a position list of codes.
    if (encoding.has_pos_list) {
      DBCOMPILER_EXPECTS(encoding.value_spec->is_plain(),
                         "load_parquet_to_catalog: encoding a dictionary's values is not supported",
                         NotImplementedError);
      build_dict(columns[col_idx].get(), stream, mr);
    }

    // Then the value stream, in place, against whatever the dictionary step left there.
    CodecKind const value_kind = encoding.value_spec->kind();
    if (value_kind == CodecKind::for_bitpack || value_kind == CodecKind::delta_bitpack ||
        value_kind == CodecKind::linear) {
      // Encode the dense data buffer with whole-column FOR, LINEAR, or adjacent delta.
      Column const* column = columns[col_idx].get();
      DBCOMPILER_EXPECTS(
        !column->type().nullable() && !column->has_validity_mask() && column->pos_list() == nullptr,
        "load_parquet_to_catalog: bit-packed columns must be non-nullable, mask-free, and without "
        "a position list",
        NotImplementedError);

      // Which codec was asked for, over whichever of the two element widths the column holds.
      auto const encode = [&](auto const* values) {
        switch (value_kind) {
          case CodecKind::delta_bitpack: return encode_delta_bitpack(values, num_rows, stream, mr);
          case CodecKind::linear: return encode_linear(values, num_rows, stream, mr);
          default: return encode_for_bitpack(values, num_rows, stream, mr);
        }
      };

      auto const type_id = column->type().type_id();
      EncodedSequence encoded;
      if (type_id == DataType::INT32 || type_id == DataType::DATE) {
        encoded = encode(static_cast<int32_t const*>(column->data()));
      } else if (type_id == DataType::INT64 || type_id == DataType::DECIMAL64) {
        encoded = encode(static_cast<int64_t const*>(column->data()));
      } else {
        throw NotImplementedError{
          "load_parquet_to_catalog: bit-packing supports only INT32/DATE/INT64/DECIMAL64 columns"};
      }
      columns[col_idx] = std::make_unique<Column>(column->type(), num_rows, std::move(encoded));
    } else if (value_kind == CodecKind::rle) {
      // Whole-column run-length encoding of the dense data buffer, emitted as run values and run
      // boundaries in separate streams; non-nullable INT64 only.
      Column const* column = columns[col_idx].get();
      DBCOMPILER_EXPECTS(
        !column->type().nullable() && !column->has_validity_mask() && column->pos_list() == nullptr,
        "load_parquet_to_catalog: RLE columns must be non-nullable, mask-free, and without a "
        "position list",
        NotImplementedError);
      DBCOMPILER_EXPECTS(column->type().type_id() == DataType::INT64,
                         "load_parquet_to_catalog: RLE supports only INT64 columns",
                         NotImplementedError);
      RleSpec const& requested = std::get<RleSpec>(encoding.value_spec->node());
      // RLE emits both streams plain; apply the requested child codecs separately.
      EncodedSequence encoded =
        encode_rle<int64_t>(static_cast<int64_t const*>(column->data()), num_rows, stream, mr);
      SizeType const num_runs = encoded.slot(rle_node_offset).metadata.rle.num_runs;
      if (!requested.run_values->is_plain()) {
        CodecKind const run_values_kind = requested.run_values->kind();
        DBCOMPILER_EXPECTS(run_values_kind == CodecKind::linear,
                           "load_parquet_to_catalog: cannot encode RLE run values as " +
                             requested.run_values->serialize(),
                           NotImplementedError);
        auto const* const run_values =
          static_cast<int64_t const*>(encoded.slot(rle_run_values_offset).buffer.data());
        encoded.replace_subtree(rle_run_values_offset,
                                encode_linear(run_values, num_runs, stream, mr));
      }
      if (!requested.run_ends->is_plain()) {
        DBCOMPILER_EXPECTS(requested.run_ends->kind() == CodecKind::delta_bitpack,
                           "load_parquet_to_catalog: cannot encode RLE run boundaries as " +
                             requested.run_ends->serialize(),
                           NotImplementedError);
        // One boundary per run plus the row-count sentinel; the run count is the interior node's.
        SizeType const num_boundaries = num_runs + 1;
        encoded.replace_subtree(
          rle_run_ends_offset,
          encode_delta_bitpack<SizeType>(
            static_cast<SizeType const*>(encoded.slot(rle_run_ends_offset).buffer.data()),
            num_boundaries,
            stream,
            mr));
      }
      columns[col_idx] = std::make_unique<Column>(column->type(), num_rows, std::move(encoded));
    } else if (!encoding.value_spec->is_plain()) {
      throw NotImplementedError{"load_parquet_to_catalog: cannot encode a value stream as " +
                                encoding.value_spec->serialize()};
    }

    // Finally the codes, which exist only if the dictionary step ran.
    CodecKind const codes_kind = encoding.pos_list_spec->kind();
    if (codes_kind == CodecKind::for_bitpack || codes_kind == CodecKind::delta_bitpack) {
      Column* column                             = columns[col_idx].get();
      std::shared_ptr<PositionList> const& codes = column->pos_list();
      DBCOMPILER_EXPECTS(codes != nullptr && !codes->is_compressed(),
                         "load_parquet_to_catalog: build_dict must produce an uncompressed "
                         "position list of codes");
      // Indices are technically non-negative SizeType (uint32) values. Reinterpreting them as int32
      // is lossless for the FOR-bitpack codec; the delta codec takes them as the SizeType they are,
      // which spares each delta a sign bit.
      EncodedSequence encoded =
        codes_kind == CodecKind::delta_bitpack
          ? encode_delta_bitpack<SizeType>(codes->indices(), num_rows, stream, mr)
          : encode_for_bitpack<int32_t>(
              reinterpret_cast<int32_t const*>(codes->indices()), num_rows, stream, mr);
      ColumnContents contents = column->release();
      contents.pos_list       = PositionList::from_encoded(std::move(encoded), num_rows);
      columns[col_idx]        = std::make_unique<Column>(std::move(contents));
    } else if (!encoding.pos_list_spec->is_plain()) {
      throw NotImplementedError{"load_parquet_to_catalog: cannot encode a position list as " +
                                encoding.pos_list_spec->serialize()};
    }
  }
  return std::make_unique<Table>(num_rows, std::move(columns));
}

}  // namespace

void load_parquet_to_catalog(Catalog& catalog,
                             std::string const& table_name,
                             std::vector<std::string> const& parquet_paths,
                             std::vector<std::string> const& column_names,
                             std::size_t soft_row_limit,
                             cuda::stream_ref stream,
                             rmm::device_async_resource_ref scratch_mr,
                             rmm::device_async_resource_ref storage_mr)
{
  int device = 0;
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&device));
  ParquetLoadDestination const destination{GPUDeviceId{device}, stream, scratch_mr, storage_mr};
  load_parquet_to_catalog(
    catalog, table_name, parquet_paths, column_names, soft_row_limit, std::span{&destination, 1});
}

void load_parquet_to_catalog(Catalog& catalog,
                             std::string const& table_name,
                             std::vector<std::string> const& parquet_paths,
                             std::vector<std::string> const& column_names,
                             std::size_t soft_row_limit,
                             std::span<ParquetLoadDestination const> destinations,
                             ClusterControlPlane* shard_cluster)
try {
  DBCOMPILER_EXPECTS(!destinations.empty(), "Parquet loading requires at least one destination");
  for (std::size_t destination_idx = 0; destination_idx < destinations.size(); ++destination_idx) {
    CUDADeviceGuard const validate{destinations[destination_idx].device};
    for (std::size_t previous_idx = 0; previous_idx < destination_idx; ++previous_idx) {
      DBCOMPILER_EXPECTS(destinations[previous_idx].device != destinations[destination_idx].device,
                         "Duplicate GPU in Parquet loading group");
    }
  }
  DBCOMPILER_EXPECTS(catalog.has_table(table_name),
                     "load_parquet_to_catalog: table_name is not registered");
  DBCOMPILER_EXPECTS(!parquet_paths.empty(),
                     "load_parquet_to_catalog: parquet_paths must not be empty");
  DBCOMPILER_EXPECTS(!column_names.empty(),
                     "load_parquet_to_catalog: column_names must not be empty");
  DBCOMPILER_EXPECTS(soft_row_limit > 0,
                     "load_parquet_to_catalog: soft_row_limit must be positive");

  auto const& schema = catalog.get_schema(table_name);
  DBCOMPILER_EXPECTS(column_names.size() == schema.size(),
                     "load_parquet_to_catalog: column_names size does not match the registered "
                     "schema's column count");

  auto const row_group_row_counts = run_metadata_pre_pass(parquet_paths, column_names, schema);
  if (shard_cluster != nullptr) {
    Fingerprint fingerprint;
    fingerprint.add(table_name);
    fingerprint.add(parquet_paths);
    fingerprint.add(column_names);
    fingerprint.add(soft_row_limit);
    for (auto const& column : schema) {
      fingerprint.add(column.name);
      fingerprint.add(column.type);
      fingerprint.add(column.encoding.value_spec->serialize());
      fingerprint.add(column.encoding.has_pos_list);
      fingerprint.add(column.encoding.pos_list_spec->serialize());
    }
    for (std::size_t file_idx = 0; file_idx < parquet_paths.size(); ++file_idx) {
      fingerprint.add(std::filesystem::file_size(parquet_paths[file_idx]));
      fingerprint.add(row_group_row_counts[file_idx]);
    }
    std::uint64_t const hash = fingerprint.value();
    auto const bytes         = std::as_bytes(std::span{&hash, 1});
    ClusterPayload const payload{bytes.begin(), bytes.end()};
    auto const incoming =
      shard_cluster->barrier(std::vector<ClusterPayload>(shard_cluster->world_size(), payload));
    for (auto const& peer : incoming) {
      DBCOMPILER_EXPECTS(
        peer == payload, "Sharded Parquet load differs between ranks: " + table_name, ClusterError);
    }
  }
  std::size_t const rank       = shard_cluster == nullptr ? 0 : shard_cluster->rank();
  std::size_t const world_size = shard_cluster == nullptr ? 1 : shard_cluster->world_size();
  auto const chunks =
    build_chunk_descriptors(row_group_row_counts, soft_row_limit, rank, world_size);

  std::size_t partition_count    = catalog.get_partitions(table_name).size();
  MachineTopology const topology = MachineTopology::discover();
  for (auto const& chunk : chunks) {
    if (chunk.num_rows == 0) { continue; }
    ParquetLoadDestination const& destination = destinations[partition_count % destinations.size()];
    CUDADeviceGuard const guard{destination.device};
    std::vector<int> cpus;
    for (CpuNumaNode const& node : topology.cpu_topology().nodes) {
      if (topology.host_node(destination.device) == node.id) { cpus = node.cpus; }
    }
    CPUAffinityGuard const affinity{cpus};
    cuda::stream_ref const stream                   = destination.stream;
    rmm::device_async_resource_ref const scratch_mr = destination.scratch_mr;
    rmm::device_async_resource_ref const storage_mr = destination.storage_mr;
    try {
      auto cudf_table = read_chunk(chunk, parquet_paths, column_names, stream, scratch_mr);
      cudf_table      = cast_and_strip_columns(std::move(cudf_table), schema, stream, scratch_mr);
      auto partition  = from_cudf(std::move(cudf_table), stream, scratch_mr);
      partition       = bump_nullability_to_match_catalog(std::move(partition), schema);
      partition       = compress_partition(std::move(partition), schema, stream, scratch_mr);
      if (storage_mr != scratch_mr) { partition = partition->copy(stream, storage_mr); }
      stream.sync();
      catalog.append_partition(table_name, std::move(partition));
      ++partition_count;
    } catch (...) {
      static_cast<void>(cudaStreamSynchronize(stream.get()));
      throw;
    }
  }
} catch (std::exception const& error) {
  if (shard_cluster != nullptr) { shard_cluster->abort(error.what()); }
  throw;
}

}  // namespace dbcompiler
