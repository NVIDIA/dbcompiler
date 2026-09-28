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

#include <dbcompiler/error.hpp>
#include <dbcompiler/runtime/gpu_runtime.hpp>
#include <dbcompiler/table/cudf_conversion.hpp>
#include <dbcompiler/table/null_mask.hpp>
#include <dbcompiler/table/string_conversion.hpp>
#include <dbcompiler/utilities/device.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <numeric>

namespace dbcompiler {

DataType cudf_type_to_dbcompiler(cudf::data_type cudf_type, bool nullable)
{
  switch (cudf_type.id()) {
    case cudf::type_id::BOOL8: return DataType{DataType::BOOL, nullable};
    case cudf::type_id::INT32: return DataType{DataType::INT32, nullable};
    case cudf::type_id::INT64: return DataType{DataType::INT64, nullable};
    case cudf::type_id::FLOAT32: return DataType{DataType::FLOAT32, nullable};
    case cudf::type_id::FLOAT64: return DataType{DataType::FLOAT64, nullable};
    case cudf::type_id::TIMESTAMP_DAYS: return DataType{DataType::DATE, nullable};
    case cudf::type_id::DECIMAL64:
      // cudf stores scale as the base-10 exponent (typically negative for fractional values);
      // dbcompiler stores the negation (typically positive). Negate to preserve numeric value.
      return DataType{DataType::DECIMAL64, -cudf_type.scale(), nullable};
    case cudf::type_id::STRING: return DataType{DataType::STRING, nullable};
    default: throw NotImplementedError("from_cudf: unsupported cudf type");
  }
}

cudf::data_type dbcompiler_type_to_cudf(DataType type)
{
  switch (type.type_id()) {
    case DataType::BOOL: return cudf::data_type{cudf::type_id::BOOL8};
    case DataType::INT32: return cudf::data_type{cudf::type_id::INT32};
    case DataType::INT64: return cudf::data_type{cudf::type_id::INT64};
    case DataType::FLOAT32: return cudf::data_type{cudf::type_id::FLOAT32};
    case DataType::FLOAT64: return cudf::data_type{cudf::type_id::FLOAT64};
    case DataType::DATE: return cudf::data_type{cudf::type_id::TIMESTAMP_DAYS};
    case DataType::DECIMAL64: return cudf::data_type{cudf::type_id::DECIMAL64, -type.scale()};
    case DataType::STRING: return cudf::data_type{cudf::type_id::STRING};
  }
  throw NotImplementedError("to_cudf: unsupported dbcompiler type");
}

namespace {

std::unique_ptr<rmm::device_buffer> materialize_buffer(Buffer&& buffer,
                                                       rmm::cuda_stream_view stream,
                                                       rmm::device_async_resource_ref mr)
{
  if (buffer.owns()) { return buffer.release(); }
  if (buffer.empty()) { return nullptr; }
  return std::make_unique<rmm::device_buffer>(buffer.data(), buffer.size(), stream, mr);
}

}  // namespace

ColumnContents convert_cudf_string_column(std::unique_ptr<cudf::column> column,
                                          rmm::cuda_stream_view stream,
                                          rmm::device_async_resource_ref mr)
{
  auto const num_rows = static_cast<SizeType>(column->size());
  if (num_rows == 0) {
    return {DataType{DataType::STRING}, 0, Buffer{}, Buffer{}, nullptr, Buffer{}};
  }

  // TODO: Check the input string column do not have a row with length > 65535.

  // Release parent column. In cudf, chars live in the parent's data buffer and children[0] is the
  // offsets column.
  auto contents     = column->release();
  auto& offsets_col = contents.children[0];

  cudf::column_view const offsets_view = offsets_col->view();
  auto const* chars_ptr                = static_cast<char const*>(contents.data->data());
  ColumnContents result                = [&] {
    switch (offsets_view.type().id()) {
      case cudf::type_id::INT32:
        return convert_offsets_to_string_column(
          offsets_view.head<int32_t>(), chars_ptr, num_rows, stream, mr);
      case cudf::type_id::INT64:
        return convert_offsets_to_string_column(
          offsets_view.head<int64_t>(), chars_ptr, num_rows, stream, mr);
      default:
        throw LogicError{"convert_cudf_string_column: offsets child must have INT32 or INT64 type"};
    }
  }();

  // Synchronize to ensure kernels finish before cudf source buffers are freed.
  DBCOMPILER_CUDA_TRY(cudaStreamSynchronize(stream.value()));

  return result;
}

std::unique_ptr<cudf::column> convert_dbcompiler_string_to_cudf_column(
  SizeType num_rows,
  std::unique_ptr<rmm::device_buffer> data,
  std::unique_ptr<rmm::device_buffer> varlen,
  std::unique_ptr<rmm::device_buffer> null_mask,
  cudf::size_type null_count,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr)
{
  if (num_rows == 0) { return cudf::make_empty_column(cudf::data_type{cudf::type_id::STRING}); }

  auto const* views_ptr = static_cast<unsigned long long const*>(data->data());
  auto const varlen_ptr = varlen ? static_cast<char const*>(varlen->data()) : nullptr;

  auto result =
    convert_string_column_to_offsets<int32_t>(views_ptr, varlen_ptr, num_rows, stream, mr);

  DBCOMPILER_CUDA_TRY(cudaStreamSynchronize(stream.value()));

  // Build offsets column (INT32, N+1 entries, no nulls).
  auto const num_offsets = static_cast<cudf::size_type>(num_rows) + 1;
  auto offsets_col       = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32},
                                                          num_offsets,
                                                          std::move(*result.offsets),
                                                          rmm::device_buffer{},
                                                          0);

  return cudf::make_strings_column(static_cast<cudf::size_type>(num_rows),
                                   std::move(offsets_col),
                                   std::move(*result.chars),
                                   null_count,
                                   null_mask ? std::move(*null_mask) : rmm::device_buffer{});
}

std::unique_ptr<Table> from_cudf(std::unique_ptr<cudf::table> cudf_table,
                                 rmm::cuda_stream_view stream,
                                 rmm::device_async_resource_ref mr)
{
  auto const& cudf_view = cudf_table->view();
  for (auto const& cudf_column : cudf_view) {
    auto const type_id = cudf_column.type().id();
    if (!cudf::is_fixed_width(cudf_column.type()) && type_id != cudf::type_id::STRING) {
      throw NotImplementedError("from_cudf: non-fixed-width, non-STRING columns are not supported");
    }
    if (cudf_column.offset() != 0) {
      throw NotImplementedError("from_cudf: columns with non-zero offset are not supported");
    }
  }

  auto const num_rows = static_cast<SizeType>(cudf_view.num_rows());

  auto cudf_columns = cudf_table->release();
  std::vector<std::unique_ptr<Column>> columns;
  columns.reserve(cudf_columns.size());
  for (auto& cudf_column : cudf_columns) {
    bool const is_nullable = cudf_column->nullable();
    bool const has_nulls   = cudf_column->has_nulls();
    auto const cudf_type   = cudf_column->type();
    auto const output_type = cudf_type_to_dbcompiler(cudf_type, is_nullable);

    std::unique_ptr<rmm::device_buffer> validity;
    if (is_nullable) {
      validity = unpack_bitmask_to_validity(cudf_column->view().null_mask(), num_rows, stream, mr);
    }

    if (cudf_type.id() == cudf::type_id::STRING) {
      auto contents     = convert_cudf_string_column(std::move(cudf_column), stream, mr);
      contents.type     = output_type;
      contents.validity = std::move(validity);
      if (has_nulls && !contents.validity.empty()) {
        fill_sentinels(contents.data.slot(0).buffer.mutable_data(),
                       contents.validity.data(),
                       num_rows,
                       output_type.type_id(),
                       stream);
      }
      columns.push_back(std::make_unique<Column>(std::move(contents)));
    } else {
      // Use zero-copy for fixed-width columns.
      auto contents                                   = cudf_column->release();
      std::unique_ptr<rmm::device_buffer> data_buffer = std::move(contents.data);
      if (!data_buffer) { data_buffer = std::make_unique<rmm::device_buffer>(0, stream, mr); }
      if (has_nulls && validity) {
        fill_sentinels(
          data_buffer->data(), validity->data(), num_rows, output_type.type_id(), stream);
      }
      columns.push_back(std::make_unique<Column>(
        output_type, num_rows, Buffer{std::move(data_buffer)}, std::move(validity)));
    }
  }
  return std::make_unique<Table>(num_rows, std::move(columns));
}

std::unique_ptr<cudf::table> to_cudf(std::unique_ptr<Table> table,
                                     rmm::cuda_stream_view stream,
                                     rmm::device_async_resource_ref mr,
                                     std::optional<SizeType> row_limit)
{
  DBCOMPILER_EXPECTS(table != nullptr, "to_cudf: table must not be null");

  std::unique_ptr<Table> source_table;
  if (row_limit.has_value() && *row_limit < table->num_rows()) {
    // A row view slices dense buffers and plain position lists in place, so only a column whose
    // data or position list carries a codec needs resolving before the slice. Leaving sliceable
    // columns untouched keeps a small limit from gathering every row of a large result. The
    // bounded view below is what pays the per-row conversion cost.
    for (SizeType col_idx = 0; col_idx < table->num_columns(); ++col_idx) {
      Column* const column = table->column(col_idx);
      bool const view_sliceable =
        !column->is_data_compressed() &&
        (column->pos_list() == nullptr || !column->pos_list()->is_compressed());
      if (!view_sliceable) {
        column->materialize(
          stream, mr, MaterializationTarget{AccessClass::plain, RowLayout::dense});
      }
    }

    std::vector<SizeType> projection(table->num_columns());
    std::iota(projection.begin(), projection.end(), SizeType{0});
    source_table = std::move(table);
    table        = source_table->view(SizeType{0}, *row_limit, projection);

    // The view's materialization reads these buffers asynchronously. Retarget their eventual
    // deallocation to the same stream so the source remains valid through those reads.
    for (SizeType col_idx = 0; col_idx < source_table->num_columns(); ++col_idx) {
      source_table->column(col_idx)->set_stream(stream);
    }
  }

  // cuDF takes ownership of raw buffers, so every column has to be resolved all the way down to a
  // dense, directly indexed one. This is a no-op for a column that already is.
  for (SizeType col_idx = 0; col_idx < table->num_columns(); ++col_idx) {
    Column* const column = table->column(col_idx);
    if (source_table != nullptr && column->type().type_id() == DataType::STRING) {
      // A row view shares its source's complete varlen buffer. Compact it now so a small limit does
      // not copy or scan the characters belonging to rows outside the slice.
      column->gather_varlen(stream, mr);
    } else {
      column->materialize(stream, mr, MaterializationTarget{AccessClass::plain, RowLayout::dense});
    }
  }

  auto const num_rows = table->num_rows();
  auto columns        = table->release();
  std::vector<std::unique_ptr<cudf::column>> cudf_columns;
  cudf_columns.reserve(columns.size());

  for (std::size_t col_idx = 0; col_idx < columns.size(); ++col_idx) {
    bool const has_validity = columns[col_idx]->has_validity_mask();
    auto contents           = columns[col_idx]->release();
    auto const cudf_type    = dbcompiler_type_to_cudf(contents.type);
    auto const is_string    = cudf_type.id() == cudf::type_id::STRING;

    // Pack byte-per-row validity into cudf bitmask if present.
    std::unique_ptr<rmm::device_buffer> null_mask;
    cudf::size_type null_count = 0;
    if (has_validity && !contents.validity.empty()) {
      null_mask = pack_validity_to_bitmask(contents.validity.data(), num_rows, stream, mr);
      null_count =
        static_cast<cudf::size_type>(count_nulls(contents.validity.data(), num_rows, stream));
    }

    if (is_string) {
      auto data_storage   = materialize_buffer(std::move(contents.data.slot(0).buffer), stream, mr);
      auto varlen_storage = materialize_buffer(std::move(contents.varlen), stream, mr);
      cudf_columns.push_back(convert_dbcompiler_string_to_cudf_column(num_rows,
                                                                      std::move(data_storage),
                                                                      std::move(varlen_storage),
                                                                      std::move(null_mask),
                                                                      null_count,
                                                                      stream,
                                                                      mr));
    } else {
      auto data_storage = materialize_buffer(std::move(contents.data.slot(0).buffer), stream, mr);
      auto data_buffer  = data_storage ? std::move(*data_storage) : rmm::device_buffer{};
      cudf_columns.push_back(
        std::make_unique<cudf::column>(cudf_type,
                                       static_cast<cudf::size_type>(num_rows),
                                       std::move(data_buffer),
                                       null_mask ? std::move(*null_mask) : rmm::device_buffer{},
                                       null_count));
    }
  }

  return std::make_unique<cudf::table>(std::move(cudf_columns));
}

std::shared_ptr<cudf::table> to_cudf(std::unique_ptr<Table> table,
                                     GPURuntime& runtime,
                                     std::optional<SizeType> row_limit)
{
  auto execution = runtime.acquire_execution();
  CUDADeviceGuard const guard{runtime.device()};
  std::unique_ptr<cudf::table> result =
    to_cudf(std::move(table), runtime.stream(), runtime.mr(), row_limit);
  runtime.synchronize();
  GPUDeviceId const device = runtime.device();
  return std::shared_ptr<cudf::table>{
    result.release(), [device](cudf::table* output) {
      rmm::cuda_set_device_raii const release_guard{rmm::cuda_device_id{device.value}};
      delete output;
    }};
}

}  // namespace dbcompiler
