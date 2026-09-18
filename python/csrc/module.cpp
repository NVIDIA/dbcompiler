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

// nanobind extension module `dbcompiler._native`. Thin bindings over the plan-node AST, the
// Catalog + parquet loader, and the plan driver; the ergonomic layer (operator overloading, name
// resolution, cudf conversion) lives in the pure-Python `dbcompiler` package. See
// docs/python_wrapper.md for the design.

#include "arrow_c_abi.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/compression/codec_spec.hpp>
#include <dbcompiler/compression/column_encoding.hpp>
#include <dbcompiler/compression/compression.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/io/io_cache.hpp>
#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/plan/anti_join.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/plan/filter.hpp>
#include <dbcompiler/plan/group_join.hpp>
#include <dbcompiler/plan/inner_join.hpp>
#include <dbcompiler/plan/materialize.hpp>
#include <dbcompiler/plan/outer_join.hpp>
#include <dbcompiler/plan/project.hpp>
#include <dbcompiler/plan/reusable_materialize.hpp>
#include <dbcompiler/plan/semi_join.hpp>
#include <dbcompiler/plan/singleton_join.hpp>
#include <dbcompiler/plan/sort.hpp>
#include <dbcompiler/plan/table_scan.hpp>
#include <dbcompiler/plan/tma_preload.hpp>
#include <dbcompiler/runtime/device_input_cache.hpp>
#include <dbcompiler/runtime/driver.hpp>
#include <dbcompiler/runtime/thp_host_memory_resource.hpp>
#include <dbcompiler/table/cudf_conversion.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/memory.hpp>
#include <dbcompiler/utilities/parquet_loader.hpp>

#include <cudf/interop.hpp>
#include <cudf/table/table.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/failure_callback_resource_adaptor.hpp>
#include <rmm/mr/pinned_host_memory_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using dbcompiler::DataType;
using dbcompiler::SizeType;

/// Shared-ptr wrapper so the immutable expression AST crosses the binding boundary without
/// exposing the C++ class hierarchy or const-holder subtleties to nanobind.
struct PyExpression {
  std::shared_ptr<dbcompiler::Expression const> expression;
};

/// Shared-ptr wrapper for every plan node exposed to Python.
struct PyPlanNode {
  std::shared_ptr<dbcompiler::PlanNode const> node;
};

/// One aggregate descriptor: a null expression is only valid for COUNT(*).
struct PyAggregate {
  std::shared_ptr<dbcompiler::Expression const> expression;
  dbcompiler::AggregationNode::AggregateFunction function;
};

/// Uses the engine's aggregate type rules so Python plan schemas never duplicate inference.
DataType py_aggregate_output_type(PyAggregate const& aggregate)
{
  std::optional<DataType> const input_type =
    aggregate.expression == nullptr ? std::nullopt
                                    : std::optional<DataType>{aggregate.expression->type()};
  return dbcompiler::aggregate_output_type(aggregate.function, input_type);
}

std::vector<std::shared_ptr<dbcompiler::Expression const>> unwrap_expressions(
  std::vector<PyExpression> const& expressions)
{
  std::vector<std::shared_ptr<dbcompiler::Expression const>> core_expressions;
  core_expressions.reserve(expressions.size());
  for (PyExpression const& expression : expressions) {
    core_expressions.push_back(expression.expression);
  }
  return core_expressions;
}

dbcompiler::TmaPreloadConfig make_preload_config(std::vector<SizeType> preload_columns,
                                                 SizeType tile_rows)
{ return dbcompiler::TmaPreloadConfig{std::move(preload_columns), tile_rows}; }

/**
 * @brief Converts a Python schema to catalog entries, requiring the GIL.
 *
 * An entry is `(name, DataType)`, which declares a dense unencoded column, or
 * `(name, DataType, ColumnEncoding)`. Encodings can only be built by the bound `ColumnEncoding`, so
 * Python cannot express a shape the engine has not already validated.
 */
[[nodiscard]] std::vector<dbcompiler::CatalogColumnSchema> to_catalog_schema(
  nb::sequence const& schema)
{
  std::vector<dbcompiler::CatalogColumnSchema> catalog_schema;
  for (nb::handle const entry : schema) {
    std::vector<nb::object> const fields = nb::cast<std::vector<nb::object>>(entry);
    DBCOMPILER_EXPECTS(fields.size() == 2 || fields.size() == 3,
                       "a schema entry must be (name, DataType) or "
                       "(name, DataType, ColumnEncoding)");
    catalog_schema.push_back({nb::cast<std::string>(fields[0]),
                              nb::cast<DataType>(fields[1]),
                              fields.size() == 3 ? nb::cast<dbcompiler::ColumnEncoding>(fields[2])
                                                 : dbcompiler::ColumnEncoding{}});
  }
  return catalog_schema;
}

/**
 * @brief Owns the process execution state used by every bound entry point: the CUDA context /
 * JIT-compiler initialization, an RMM pool over the device, and the Catalog.
 */
class Session {
 public:
  using CacheEvictingDeviceResource =
    rmm::mr::failure_callback_resource_adaptor<rmm::mr::device_memory_resource>;

  Session(int32_t pool_percent_of_total_memory,
          int32_t device_cache_percent_of_pool,
          bool use_rmm_pool)
  {
    DBCOMPILER_CUDA_TRY(cudaFree(nullptr));
    dbcompiler::initialize_jit_compiler();
    DBCOMPILER_EXPECTS(device_cache_percent_of_pool >= 0 && device_cache_percent_of_pool <= 100,
                       "Session: device_cache_percent_of_pool must be between 0 and 100");
    std::size_t const pool_bytes =
      dbcompiler::percent_of_total_device_memory(pool_percent_of_total_memory);
    // File scans show better performance with RMM's free-list pool. Keep CUDA async for the other
    // input modes, where independent device-cache evictions can fragment a free-list pool.
    if (use_rmm_pool) {
      cuda_mr_ = std::make_unique<rmm::mr::cuda_memory_resource>();
      pool_mr_ = std::make_unique<rmm::mr::pool_memory_resource<rmm::mr::cuda_memory_resource>>(
        cuda_mr_.get(), pool_bytes, pool_bytes);
    } else {
      pool_mr_ = std::make_unique<dbcompiler::CappedCudaAsyncMemoryResource>(pool_bytes);
    }

    // Construct the cache before the adaptor that calls it.
    // A zero percentage disables access through `input_cache()`. Note that a zero cache budget
    // otherwise means unlimited.
    device_cache_enabled_ = device_cache_percent_of_pool > 0;
    dbcompiler::DeviceInputCacheConfig cache_config;
    cache_config.budget_bytes =
      pool_bytes / 100 * static_cast<std::size_t>(device_cache_percent_of_pool);
    // Reclaim in batches to avoid repeated allocator failure callbacks.
    cache_config.minimum_failure_eviction_bytes = pool_bytes / 5;
    input_cache_ = std::make_unique<dbcompiler::DeviceInputCache>(cache_config);
    device_mr_   = std::make_unique<CacheEvictingDeviceResource>(
      pool_mr_.get(), &dbcompiler::evict_on_allocation_failure, input_cache_.get());
    input_cache_->bind_memory_resource(*device_mr_);
  }

  void register_table(std::string const& table_name,
                      std::vector<dbcompiler::CatalogColumnSchema> schema)
  { catalog_.register_table(table_name, std::move(schema)); }

  void register_file_table(std::string const& table_name,
                           std::vector<dbcompiler::CatalogColumnSchema> schema,
                           std::vector<std::string> const& parquet_paths)
  {
#ifdef DBCOMPILER_ENABLE_PARQUET
    ensure_staging_mr();
#endif
    catalog_.register_file_table(table_name, std::move(schema), parquet_paths);
  }

  void unregister_table(std::string const& table_name)
  {
    DBCOMPILER_EXPECTS(catalog_.has_table(table_name),
                       "Session::unregister_table: table name is not registered");
    std::vector<dbcompiler::Table const*> partitions;
    if (!catalog_.is_file_backed(table_name)) {
      std::vector<std::unique_ptr<dbcompiler::Table const>> const& table_partitions =
        catalog_.get_partitions(table_name);
      partitions.reserve(table_partitions.size());
      for (std::unique_ptr<dbcompiler::Table const> const& partition : table_partitions) {
        partitions.push_back(partition.get());
      }
    }

    stream().synchronize();
    DBCOMPILER_EXPECTS(
      input_cache_->invalidate_partitions(partitions),
      "Session::unregister_table: input-cache entries for the table are still in use");
    catalog_.unregister_table(table_name);
  }

  void load_parquet(std::string const& table_name,
                    std::vector<std::string> const& parquet_paths,
                    std::size_t soft_row_limit,
                    std::string const& residency)
  {
    // The parquet-side projection names are the registered schema names.
    std::vector<std::string> column_names;
    for (dbcompiler::CatalogColumnSchema const& column : catalog_.get_schema(table_name)) {
      column_names.push_back(column.name);
    }
    dbcompiler::load_parquet_to_catalog(catalog_,
                                        table_name,
                                        parquet_paths,
                                        column_names,
                                        soft_row_limit,
                                        stream(),
                                        mr(),
                                        storage_mr(residency));
    stream().synchronize();
  }

  /// Entries are shaped exactly like `register_table` accepts them, so a schema round-trips.
  [[nodiscard]] std::vector<std::tuple<std::string, DataType, dbcompiler::ColumnEncoding>>
  table_schema(std::string const& table_name) const
  {
    std::vector<std::tuple<std::string, DataType, dbcompiler::ColumnEncoding>> schema;
    for (dbcompiler::CatalogColumnSchema const& column : catalog_.get_schema(table_name)) {
      schema.emplace_back(column.name, column.type, column.encoding);
    }
    return schema;
  }

  [[nodiscard]] dbcompiler::Catalog const& catalog() const { return catalog_; }

  [[nodiscard]] rmm::cuda_stream_view stream() const { return rmm::cuda_stream_default; }

  /// All allocations use the adaptor so it can evict unpinned cached buffers.
  [[nodiscard]] rmm::device_async_resource_ref mr() { return *device_mr_; }

  [[nodiscard]] dbcompiler::DeviceInputCache* input_cache()
  { return device_cache_enabled_ ? input_cache_.get() : nullptr; }

  [[nodiscard]] dbcompiler::DeviceInputCacheStats cache_stats() const
  { return input_cache_->stats(); }

  // When executing a scan over a file-backed table, ParquetScanOperator uses it for pinned host
  // staging buffers.
  [[nodiscard]] std::optional<rmm::host_device_async_resource_ref> const& staging_mr() const
  { return staging_mr_; }

 private:
  /**
   * @brief Resolves where a loaded table's persistent buffers live.
   *
   * Host storage trades bandwidth for capacity: the pages are device-accessible, so a query reads
   * them over the interconnect instead of the table having to fit in device memory. Nothing else
   * about execution changes, which is why this is the only thing residency decides here. Scratch
   * allocations stay on the device either way.
   */
  [[nodiscard]] rmm::device_async_resource_ref storage_mr(std::string const& residency)
  {
    if (residency == "device") { return mr(); }
    DBCOMPILER_EXPECTS(
      residency == "host",
      "load_parquet: residency must be 'device' or 'host', not '" + residency + "'");
    if (host_pool_ == nullptr) {
      host_mr_ = std::make_unique<dbcompiler::THPHostMemoryResource>();
      // Initial equal to maximum, so the arena is reserved once instead of growing mid-load.
      std::size_t const pool_bytes = dbcompiler::host_memory_pool_size(host_mr_->huge_page_size());
      host_pool_ =
        std::make_unique<rmm::mr::pool_memory_resource<dbcompiler::THPHostMemoryResource>>(
          host_mr_.get(), pool_bytes, pool_bytes);
    }
    return *host_pool_;
  }

  void ensure_staging_mr()
  {
    if (staging_mr_.has_value()) { return; }
    if (dbcompiler::io::IOCache* const io_cache = dbcompiler::io::io_cache()) {
      staging_mr_.emplace(io_cache->pinned_resource());
      return;
    }

    pinned_mr_ = std::make_unique<rmm::mr::pinned_host_memory_resource>();
    pinned_pool_ =
      std::make_unique<rmm::mr::pool_memory_resource<rmm::mr::pinned_host_memory_resource>>(
        pinned_mr_.get(), dbcompiler::io::IOCacheConfig{}.initial_pool_bytes);
    staging_mr_.emplace(*pinned_pool_);
  }

  // The upstream CUDA resource must outlive the RMM pool that borrows it.
  std::unique_ptr<rmm::mr::cuda_memory_resource> cuda_mr_;
  std::unique_ptr<rmm::mr::device_memory_resource> pool_mr_;
  std::unique_ptr<CacheEvictingDeviceResource> device_mr_;
  // Both null until a host-resident table is loaded; the pool then outlives the tables in it.
  std::unique_ptr<dbcompiler::THPHostMemoryResource> host_mr_;
  std::unique_ptr<rmm::mr::pool_memory_resource<dbcompiler::THPHostMemoryResource>> host_pool_;
  // pinned_mr_ and pinned_pool_ are only used when IOCache is not available.
  // If the global I/O cache exists, staging_mr_ references the cache’s pinned pool and both members
  // remain null.
  std::unique_ptr<rmm::mr::pinned_host_memory_resource> pinned_mr_;
  std::unique_ptr<rmm::mr::pool_memory_resource<rmm::mr::pinned_host_memory_resource>> pinned_pool_;
  std::optional<rmm::host_device_async_resource_ref> staging_mr_;
  dbcompiler::Catalog catalog_;
  // Destroy first because entries allocate through `device_mr_` and borrow from `catalog_`.
  std::unique_ptr<dbcompiler::DeviceInputCache> input_cache_;
  bool device_cache_enabled_ = false;
};

/// Result-table handle. `table` becomes null once the handle is consumed by the Arrow export.
struct PyTable {
  std::unique_ptr<dbcompiler::Table> table;

  [[nodiscard]] SizeType num_rows() const
  {
    require_valid();
    return table->num_rows();
  }

  [[nodiscard]] SizeType num_columns() const
  {
    require_valid();
    return table->num_columns();
  }

  void require_valid() const
  { DBCOMPILER_EXPECTS(table != nullptr, "Table handle has already been consumed by to_cudf()"); }
};

/// Move-only wrapper so the bound class follows the same wrapper pattern as the other bindings.
struct PyCompiledQuery {
  dbcompiler::CompiledQuery query;
};

/**
 * @brief Consumes the table handle and exports it as Arrow C device interface PyCapsules.
 *
 * The dbcompiler table is converted with to_cudf (buffers are moved, not copied) and exported via
 * cudf::to_arrow_device. Returns the (ArrowSchema, ArrowDeviceArray) capsule pair mandated by the
 * `__arrow_c_device_array__` protocol; ownership of both structs transfers to the capsules, whose
 * destructors call the embedded release callbacks if a consumer has not already taken the data.
 * When `row_limit` is present, only that many leading logical rows are converted.
 */
nb::object export_arrow_device(PyTable& self,
                               Session& session,
                               std::vector<std::string> const& column_names,
                               std::optional<SizeType> row_limit)
{
  self.require_valid();
  DBCOMPILER_EXPECTS(column_names.size() == self.table->num_columns(),
                     "to_cudf: column_names must have one entry per result column");

  cudf::unique_schema_t schema{nullptr, [](ArrowSchema*) {}};
  cudf::unique_device_array_t device_array{nullptr, [](ArrowDeviceArray*) {}};
  {
    nb::gil_scoped_release release;
    std::unique_ptr<cudf::table> cudf_table =
      dbcompiler::to_cudf(std::move(self.table), session.stream(), session.mr(), row_limit);

    std::vector<cudf::column_metadata> metadata;
    metadata.reserve(column_names.size());
    for (std::string const& column_name : column_names) {
      metadata.emplace_back(column_name);
    }
    schema       = cudf::to_arrow_schema(cudf_table->view(), metadata);
    device_array = cudf::to_arrow_device(std::move(*cudf_table), session.stream(), session.mr());
    session.stream().synchronize();
  }

  nb::capsule schema_capsule{schema.release(), "arrow_schema", [](void* pointer) noexcept {
                               auto* arrow_schema = static_cast<ArrowSchema*>(pointer);
                               if (arrow_schema->release != nullptr) {
                                 arrow_schema->release(arrow_schema);
                               }
                               delete arrow_schema;
                             }};
  nb::capsule array_capsule{
    device_array.release(), "arrow_device_array", [](void* pointer) noexcept {
      auto* arrow_array = static_cast<ArrowDeviceArray*>(pointer);
      if (arrow_array->array.release != nullptr) {
        arrow_array->array.release(&arrow_array->array);
      }
      delete arrow_array;
    }};
  return nb::make_tuple(schema_capsule, array_capsule);
}

}  // namespace

NB_MODULE(_native, m)
{
  m.doc() = "DBCompiler core bindings; use the pure-Python `dbcompiler` package instead.";

  m.attr("default_preload_tile_rows")  = dbcompiler::default_preload_tile_rows;
  m.attr("preload_tile_row_alignment") = dbcompiler::preload_tile_row_alignment;

  // Map dbcompiler::NotImplementedError to Python's built-in NotImplementedError so unsupported
  // plan shapes are distinguishable from other failures. Every other dbcompiler exception
  // (LogicError, CUDAError, ...) escapes this translator and hits nanobind's default handler,
  // which raises RuntimeError with the original message.
  nb::register_exception_translator([](std::exception_ptr const& exception, void*) {
    try {
      std::rethrow_exception(exception);
    } catch (dbcompiler::NotImplementedError const& error) {
      PyErr_SetString(PyExc_NotImplementedError, error.what());
    }
  });

  // ------------------------------------------------------------------------------------ DataType
  nb::class_<DataType> data_type(m, "DataType");
  nb::enum_<DataType::TypeId>(data_type, "TypeId")
    .value("BOOL", DataType::BOOL)
    .value("INT32", DataType::INT32)
    .value("INT64", DataType::INT64)
    .value("FLOAT32", DataType::FLOAT32)
    .value("FLOAT64", DataType::FLOAT64)
    .value("DATE", DataType::DATE)
    .value("DECIMAL64", DataType::DECIMAL64)
    .value("STRING", DataType::STRING);
  data_type.def_prop_ro("type_id", &DataType::type_id)
    .def_prop_ro("nullable", &DataType::nullable)
    .def_prop_ro("scale", &DataType::scale)
    .def("__eq__",
         [](DataType const& self, nb::object const& other) {
           if (!nb::isinstance<DataType>(other)) { return false; }
           return self == nb::cast<DataType>(other);
         })
    .def("__repr__", [](DataType const& self) {
      std::string repr = "DataType(" + std::to_string(static_cast<int>(self.type_id()));
      if (self.type_id() == DataType::DECIMAL64) {
        repr += ", scale=" + std::to_string(self.scale());
      }
      if (self.nullable()) { repr += ", nullable=True"; }
      return repr + ")";
    });

  // Single keyword-friendly factory instead of binding the two DataType constructors, so that
  // `scale` is always spellable by keyword and passing it for a non-decimal type fails loudly
  // instead of silently selecting a different overload.
  m.def(
    "make_data_type",
    [](DataType::TypeId type_id, int32_t scale, bool nullable) {
      if (type_id == DataType::DECIMAL64) { return DataType{type_id, scale, nullable}; }
      DBCOMPILER_EXPECTS(scale == 0, "scale is only supported for DECIMAL64");
      return DataType{type_id, nullable};
    },
    "type_id"_a,
    "scale"_a    = 0,
    "nullable"_a = false);

  // ------------------------------------------------------------------------------ ColumnEncoding
  // Codecs are named by their canonical serialization ("plain", "for_bitpack",
  // "rle(linear,plain)", ...). Python holds the text and C++ owns the grammar and the legal
  // combinations, so an encoding object exists only if the engine accepted it.
  nb::class_<dbcompiler::ColumnEncoding>(m, "ColumnEncoding")
    .def(
      "__init__",
      [](dbcompiler::ColumnEncoding* self,
         std::string const& values,
         bool has_pos_list,
         std::string const& codes) {
        dbcompiler::ColumnEncoding encoding{
          dbcompiler::parse_codec_spec(values), has_pos_list, dbcompiler::parse_codec_spec(codes)};
        dbcompiler::validate_column_encoding(encoding, "ColumnEncoding");
        new (self) dbcompiler::ColumnEncoding{std::move(encoding)};
      },
      "values"_a       = "plain",
      "has_pos_list"_a = false,
      "codes"_a        = "plain")
    .def_prop_ro(
      "values", [](dbcompiler::ColumnEncoding const& self) { return self.value_spec->serialize(); })
    .def_prop_ro("has_pos_list",
                 [](dbcompiler::ColumnEncoding const& self) { return self.has_pos_list; })
    .def_prop_ro(
      "codes",
      [](dbcompiler::ColumnEncoding const& self) { return self.pos_list_spec->serialize(); })
    .def_prop_ro("is_encoded",
                 [](dbcompiler::ColumnEncoding const& self) { return self.is_encoded(); })
    .def("__eq__",
         [](dbcompiler::ColumnEncoding const& self, nb::object const& other) {
           if (!nb::isinstance<dbcompiler::ColumnEncoding>(other)) { return false; }
           return self == nb::cast<dbcompiler::ColumnEncoding>(other);
         })
    .def("__repr__", [](dbcompiler::ColumnEncoding const& self) {
      return "ColumnEncoding(values='" + self.value_spec->serialize() +
             "', has_pos_list=" + (self.has_pos_list ? "True" : "False") + ", codes='" +
             self.pos_list_spec->serialize() + "')";
    });

  // --------------------------------------------------------------------------------- Expressions
  nb::enum_<dbcompiler::BinaryOperator>(m, "BinaryOperator")
    .value("ADD", dbcompiler::BinaryOperator::ADD)
    .value("SUB", dbcompiler::BinaryOperator::SUB)
    .value("MUL", dbcompiler::BinaryOperator::MUL)
    .value("DIV", dbcompiler::BinaryOperator::DIV)
    .value("LOGICAL_AND", dbcompiler::BinaryOperator::LOGICAL_AND)
    .value("LOGICAL_OR", dbcompiler::BinaryOperator::LOGICAL_OR)
    .value("EQUAL", dbcompiler::BinaryOperator::EQUAL)
    .value("NOT_EQUAL", dbcompiler::BinaryOperator::NOT_EQUAL)
    .value("LESS", dbcompiler::BinaryOperator::LESS)
    .value("GREATER", dbcompiler::BinaryOperator::GREATER)
    .value("LESS_EQUAL", dbcompiler::BinaryOperator::LESS_EQUAL)
    .value("GREATER_EQUAL", dbcompiler::BinaryOperator::GREATER_EQUAL)
    .value("STARTS_WITH", dbcompiler::BinaryOperator::STARTS_WITH)
    .value("ENDS_WITH", dbcompiler::BinaryOperator::ENDS_WITH);

  nb::enum_<dbcompiler::ExpressionInputSide>(m, "ExpressionInputSide")
    .value("UNSCOPED", dbcompiler::ExpressionInputSide::unscoped)
    .value("LEFT", dbcompiler::ExpressionInputSide::left)
    .value("RIGHT", dbcompiler::ExpressionInputSide::right);

  nb::enum_<dbcompiler::UnaryOperator>(m, "UnaryOperator")
    .value("IS_NULL", dbcompiler::UnaryOperator::IS_NULL)
    .value("IS_NOT_NULL", dbcompiler::UnaryOperator::IS_NOT_NULL)
    .value("YEAR", dbcompiler::UnaryOperator::YEAR)
    .value("LOGICAL_NOT", dbcompiler::UnaryOperator::LOGICAL_NOT);

  m.def("binary_expression_result_type",
        &dbcompiler::BinaryExpression::result_type,
        "op"_a,
        "left_type"_a,
        "right_type"_a);
  m.def("cast_expression_result_type",
        &dbcompiler::CastExpression::result_type,
        "source_type"_a,
        "target_type"_a);
  m.def("if_then_else_expression_result_type",
        &dbcompiler::IfThenElseExpression::result_type,
        "condition_type"_a,
        "then_type"_a,
        "else_type"_a);
  m.def("unary_expression_result_type",
        &dbcompiler::UnaryExpression::result_type,
        "op"_a,
        "child_type"_a);
  m.def("substring_expression_result_type",
        &dbcompiler::SubstringExpression::result_type,
        "child_type"_a,
        "start"_a,
        "length"_a);
  m.def("string_match_expression_result_type",
        &dbcompiler::StringMatchExpression::result_type,
        "child_type"_a);

  nb::class_<PyExpression>(m, "Expression").def_prop_ro("data_type", [](PyExpression const& self) {
    return self.expression->type();
  });

  m.def("literal_int32", [](int32_t value) {
    return PyExpression{std::make_shared<dbcompiler::LiteralExpression>(value)};
  });
  m.def("literal_int64", [](int64_t value) {
    return PyExpression{
      std::make_shared<dbcompiler::LiteralExpression>(dbcompiler::LiteralExpression::int64(value))};
  });
  m.def("literal_date", [](int32_t days_since_epoch) {
    return PyExpression{std::make_shared<dbcompiler::LiteralExpression>(
      dbcompiler::LiteralExpression::date(days_since_epoch))};
  });
  m.def("literal_decimal64", [](int64_t raw_value, int32_t scale) {
    return PyExpression{std::make_shared<dbcompiler::LiteralExpression>(
      dbcompiler::LiteralExpression::decimal64(raw_value, scale))};
  });
  m.def("literal_string", [](std::string value) {
    return PyExpression{std::make_shared<dbcompiler::LiteralExpression>(
      dbcompiler::LiteralExpression::string(std::move(value)))};
  });
  m.def(
    "column_ref",
    [](SizeType column_idx, DataType column_type, dbcompiler::ExpressionInputSide input_side) {
      return PyExpression{
        std::make_shared<dbcompiler::ColumnRefExpression>(column_idx, column_type, input_side)};
    },
    "column_idx"_a,
    "column_type"_a,
    "input_side"_a = dbcompiler::ExpressionInputSide::unscoped);
  m.def("binary_expression",
        [](dbcompiler::BinaryOperator op, PyExpression const& left, PyExpression const& right) {
          return PyExpression{
            std::make_shared<dbcompiler::BinaryExpression>(op, left.expression, right.expression)};
        });
  m.def("cast_decimal64_expression", [](PyExpression const& child, int32_t scale) {
    return PyExpression{std::make_shared<dbcompiler::CastExpression>(
      child.expression, DataType{DataType::DECIMAL64, scale})};
  });
  m.def("if_then_else_expression",
        [](PyExpression const& condition,
           PyExpression const& then_expression,
           PyExpression const& else_expression) {
          return PyExpression{std::make_shared<dbcompiler::IfThenElseExpression>(
            condition.expression, then_expression.expression, else_expression.expression)};
        });
  m.def("unary_expression", [](dbcompiler::UnaryOperator op, PyExpression const& child) {
    return PyExpression{std::make_shared<dbcompiler::UnaryExpression>(op, child.expression)};
  });
  m.def("substring_expression", [](PyExpression const& child, int32_t start, int32_t length) {
    return PyExpression{
      std::make_shared<dbcompiler::SubstringExpression>(child.expression, start, length)};
  });
  m.def(
    "string_match_expression", [](PyExpression const& child, std::vector<std::string> segments) {
      return PyExpression{
        std::make_shared<dbcompiler::StringMatchExpression>(child.expression, std::move(segments))};
    });

  // ---------------------------------------------------------------------------------- Plan nodes
  nb::enum_<dbcompiler::AggregationNode::AggregateFunction>(m, "AggregateFunction")
    .value("SUM", dbcompiler::AggregationNode::AggregateFunction::SUM)
    .value("COUNT", dbcompiler::AggregationNode::AggregateFunction::COUNT)
    .value("AVG", dbcompiler::AggregationNode::AggregateFunction::AVG)
    .value("MIN", dbcompiler::AggregationNode::AggregateFunction::MIN)
    .value("MAX", dbcompiler::AggregationNode::AggregateFunction::MAX);

  m.def("aggregate_output_type",
        &dbcompiler::aggregate_output_type,
        "function"_a,
        "input_type"_a.none() = nb::none());

  nb::enum_<dbcompiler::AggregationNode::GroupbyStrategy>(m, "GroupbyStrategy")
    .value("LOCAL_PREAGG_THEN_GLOBAL",
           dbcompiler::AggregationNode::GroupbyStrategy::local_preagg_then_global)
    .value("LOCAL_THEN_GLOBAL", dbcompiler::AggregationNode::GroupbyStrategy::local_then_global)
    .value("GLOBAL_ONLY", dbcompiler::AggregationNode::GroupbyStrategy::global_only);

  nb::enum_<dbcompiler::AggregationNode::HashFunction>(m, "GroupbyHashFunction")
    .value("XXHASH32", dbcompiler::AggregationNode::HashFunction::xxhash32)
    .value("IDENTITY", dbcompiler::AggregationNode::HashFunction::identity);

  nb::enum_<dbcompiler::JoinBuildStrategy>(m, "JoinBuildStrategy")
    .value("BUILD_LEFT", dbcompiler::JoinBuildStrategy::build_left)
    .value("BUILD_RIGHT", dbcompiler::JoinBuildStrategy::build_right);

  nb::enum_<dbcompiler::InnerJoinStrategy>(m, "InnerJoinStrategy")
    .value("GENERIC", dbcompiler::InnerJoinStrategy::generic)
    .value("DISTINCT_RIGHT_KEYS", dbcompiler::InnerJoinStrategy::distinct_right_keys);

  nb::enum_<dbcompiler::OuterJoinType>(m, "OuterJoinType")
    .value("LEFT", dbcompiler::OuterJoinType::left)
    .value("RIGHT", dbcompiler::OuterJoinType::right);

  nb::enum_<dbcompiler::OuterJoinStrategy>(m, "OuterJoinStrategy")
    .value("GENERIC", dbcompiler::OuterJoinStrategy::generic)
    .value("DISTINCT_BUILD_KEYS", dbcompiler::OuterJoinStrategy::distinct_build_keys);

  nb::enum_<dbcompiler::GroupJoinStrategy>(m, "GroupJoinStrategy")
    .value("GENERIC", dbcompiler::GroupJoinStrategy::generic)
    .value("PREAGGREGATE", dbcompiler::GroupJoinStrategy::preaggregate);

  nb::class_<PyAggregate>(m, "Aggregate")
    .def(
      "__init__",
      [](PyAggregate* self,
         std::optional<PyExpression> const& expression,
         dbcompiler::AggregationNode::AggregateFunction function) {
        new (self) PyAggregate{expression ? expression->expression : nullptr, function};
      },
      "expression"_a.none(),
      "function"_a)
    .def_prop_ro("data_type", &py_aggregate_output_type);

  nb::class_<PyPlanNode>(m, "PlanNode");

  nb::class_<dbcompiler::SortNode::Key>(m, "_SortKey")
    .def(nb::init<SizeType, bool, bool>(),
         "column_idx"_a,
         "ascending"_a   = true,
         "nulls_first"_a = false);

  m.def("table_scan_node",
        [](std::string const& table_name,
           std::vector<std::string> const& column_names,
           std::vector<std::string> const& cached_columns) {
          std::vector<dbcompiler::TableScanNode::CachedColumn> cached;
          cached.reserve(cached_columns.size());
          for (std::string const& column_name : cached_columns) {
            // Python exposes whole-column cache hints, which is the default. It doesn't use the
            // buffer masks C++ provides.
            cached.push_back(dbcompiler::TableScanNode::CachedColumn{column_name});
          }
          return PyPlanNode{std::make_shared<dbcompiler::TableScanNode>(
            table_name, column_names, std::move(cached))};
        });

  m.def(
    "filter_node",
    [](PyPlanNode const& input,
       PyExpression const& predicate,
       std::vector<SizeType> preload_columns,
       SizeType tile_rows) {
      return PyPlanNode{std::make_shared<dbcompiler::FilterNode>(
        input.node,
        predicate.expression,
        make_preload_config(std::move(preload_columns), tile_rows))};
    },
    "input"_a,
    "predicate"_a,
    "preload_columns"_a = std::vector<SizeType>{},
    "tile_rows"_a       = dbcompiler::default_preload_tile_rows);

  m.def(
    "semi_join_node",
    [](PyPlanNode const& left,
       PyPlanNode const& right,
       std::vector<PyExpression> const& left_keys,
       std::vector<PyExpression> const& right_keys,
       std::optional<PyExpression> const& residual_predicate,
       dbcompiler::JoinBuildStrategy build_strategy,
       std::vector<SizeType> left_preload_columns,
       std::vector<SizeType> right_preload_columns,
       SizeType tile_rows) {
      return PyPlanNode{std::make_shared<dbcompiler::SemiJoinNode>(
        left.node,
        right.node,
        unwrap_expressions(left_keys),
        unwrap_expressions(right_keys),
        residual_predicate ? residual_predicate->expression : nullptr,
        build_strategy,
        make_preload_config(std::move(left_preload_columns), tile_rows),
        make_preload_config(std::move(right_preload_columns), tile_rows))};
    },
    "left"_a,
    "right"_a,
    "left_keys"_a,
    "right_keys"_a,
    "residual_predicate"_a.none() = nb::none(),
    "build_strategy"_a            = dbcompiler::JoinBuildStrategy::build_left,
    "left_preload_columns"_a      = std::vector<SizeType>{},
    "right_preload_columns"_a     = std::vector<SizeType>{},
    "tile_rows"_a                 = dbcompiler::default_preload_tile_rows);

  m.def(
    "anti_join_node",
    [](PyPlanNode const& left,
       PyPlanNode const& right,
       std::vector<PyExpression> const& left_keys,
       std::vector<PyExpression> const& right_keys,
       std::optional<PyExpression> const& residual_predicate,
       dbcompiler::JoinBuildStrategy build_strategy,
       std::vector<SizeType> left_preload_columns,
       std::vector<SizeType> right_preload_columns,
       SizeType tile_rows) {
      return PyPlanNode{std::make_shared<dbcompiler::AntiJoinNode>(
        left.node,
        right.node,
        unwrap_expressions(left_keys),
        unwrap_expressions(right_keys),
        residual_predicate ? residual_predicate->expression : nullptr,
        build_strategy,
        make_preload_config(std::move(left_preload_columns), tile_rows),
        make_preload_config(std::move(right_preload_columns), tile_rows))};
    },
    "left"_a,
    "right"_a,
    "left_keys"_a,
    "right_keys"_a,
    "residual_predicate"_a.none() = nb::none(),
    "build_strategy"_a            = dbcompiler::JoinBuildStrategy::build_right,
    "left_preload_columns"_a      = std::vector<SizeType>{},
    "right_preload_columns"_a     = std::vector<SizeType>{},
    "tile_rows"_a                 = dbcompiler::default_preload_tile_rows);

  m.def(
    "singleton_join_node",
    [](PyPlanNode const& left,
       PyPlanNode const& right,
       PyExpression const& predicate,
       std::vector<SizeType> left_preload_columns,
       SizeType tile_rows) {
      return PyPlanNode{std::make_shared<dbcompiler::SingletonJoinNode>(
        left.node,
        right.node,
        predicate.expression,
        make_preload_config(std::move(left_preload_columns), tile_rows))};
    },
    "left"_a,
    "right"_a,
    "predicate"_a,
    "left_preload_columns"_a = std::vector<SizeType>{},
    "tile_rows"_a            = dbcompiler::default_preload_tile_rows);

  m.def(
    "inner_join_node",
    [](PyPlanNode const& left,
       PyPlanNode const& right,
       std::vector<PyExpression> const& left_keys,
       std::vector<PyExpression> const& right_keys,
       std::optional<PyExpression> const& residual_predicate,
       dbcompiler::InnerJoinStrategy strategy,
       std::vector<SizeType> left_preload_columns,
       SizeType tile_rows) {
      return PyPlanNode{std::make_shared<dbcompiler::InnerJoinNode>(
        left.node,
        right.node,
        unwrap_expressions(left_keys),
        unwrap_expressions(right_keys),
        residual_predicate ? residual_predicate->expression : nullptr,
        strategy,
        make_preload_config(std::move(left_preload_columns), tile_rows))};
    },
    "left"_a,
    "right"_a,
    "left_keys"_a,
    "right_keys"_a,
    "residual_predicate"_a.none() = nb::none(),
    "strategy"_a                  = dbcompiler::InnerJoinStrategy::generic,
    "left_preload_columns"_a      = std::vector<SizeType>{},
    "tile_rows"_a                 = dbcompiler::default_preload_tile_rows);

  m.def(
    "outer_join_node",
    [](PyPlanNode const& left,
       PyPlanNode const& right,
       std::vector<PyExpression> const& left_keys,
       std::vector<PyExpression> const& right_keys,
       std::optional<PyExpression> const& residual_predicate,
       dbcompiler::OuterJoinType join_type,
       std::optional<dbcompiler::JoinBuildStrategy> build_strategy,
       dbcompiler::OuterJoinStrategy strategy,
       std::vector<SizeType> left_preload_columns,
       std::vector<SizeType> right_preload_columns,
       SizeType tile_rows) {
      return PyPlanNode{std::make_shared<dbcompiler::OuterJoinNode>(
        left.node,
        right.node,
        unwrap_expressions(left_keys),
        unwrap_expressions(right_keys),
        residual_predicate ? residual_predicate->expression : nullptr,
        join_type,
        build_strategy,
        strategy,
        make_preload_config(std::move(left_preload_columns), tile_rows),
        make_preload_config(std::move(right_preload_columns), tile_rows))};
    },
    "left"_a,
    "right"_a,
    "left_keys"_a,
    "right_keys"_a,
    "residual_predicate"_a.none() = nb::none(),
    "join_type"_a                 = dbcompiler::OuterJoinType::left,
    "build_strategy"_a.none()     = nb::none(),
    "strategy"_a                  = dbcompiler::OuterJoinStrategy::generic,
    "left_preload_columns"_a      = std::vector<SizeType>{},
    "right_preload_columns"_a     = std::vector<SizeType>{},
    "tile_rows"_a                 = dbcompiler::default_preload_tile_rows);

  m.def(
    "distinct_build_key_group_join_node",
    [](PyPlanNode const& left,
       PyPlanNode const& right,
       std::vector<PyExpression> const& left_keys,
       std::vector<PyExpression> const& right_keys,
       std::vector<PyExpression> const& group_keys,
       std::vector<PyAggregate> const& aggregates,
       std::optional<PyExpression> const& residual_predicate,
       dbcompiler::OuterJoinType join_type,
       std::vector<SizeType> left_preload_columns,
       std::vector<SizeType> right_preload_columns,
       SizeType tile_rows,
       dbcompiler::GroupJoinStrategy strategy,
       dbcompiler::AggregationNode::HashFunction preaggregate_hash_function,
       std::optional<std::string> preaggregate_cardinality_upper_bound_table) {
      std::vector<dbcompiler::AggregationNode::Aggregate> core_aggregates;
      core_aggregates.reserve(aggregates.size());
      for (PyAggregate const& aggregate : aggregates) {
        core_aggregates.push_back({aggregate.expression, aggregate.function});
      }
      return PyPlanNode{std::make_shared<dbcompiler::DistinctBuildKeyGroupJoinNode>(
        left.node,
        right.node,
        unwrap_expressions(left_keys),
        unwrap_expressions(right_keys),
        unwrap_expressions(group_keys),
        std::move(core_aggregates),
        residual_predicate ? residual_predicate->expression : nullptr,
        join_type,
        make_preload_config(std::move(left_preload_columns), tile_rows),
        make_preload_config(std::move(right_preload_columns), tile_rows),
        dbcompiler::GroupJoinTuning{.strategy                   = strategy,
                                    .preaggregate_hash_function = preaggregate_hash_function,
                                    .preaggregate_cardinality_upper_bound_table =
                                      std::move(preaggregate_cardinality_upper_bound_table)})};
    },
    "left"_a,
    "right"_a,
    "left_keys"_a,
    "right_keys"_a,
    "group_keys"_a,
    "aggregates"_a,
    "residual_predicate"_a.none()  = nb::none(),
    "join_type"_a                  = dbcompiler::OuterJoinType::left,
    "left_preload_columns"_a       = std::vector<SizeType>{},
    "right_preload_columns"_a      = std::vector<SizeType>{},
    "tile_rows"_a                  = dbcompiler::default_preload_tile_rows,
    "strategy"_a                   = dbcompiler::GroupJoinStrategy::generic,
    "preaggregate_hash_function"_a = dbcompiler::AggregationNode::HashFunction::xxhash32,
    "preaggregate_cardinality_upper_bound_table"_a.none() = nb::none());

  m.def(
    "materialize_node",
    [](PyPlanNode const& input,
       std::vector<dbcompiler::SizeType> column_indices,
       std::vector<dbcompiler::SizeType> relocate_column_indices) {
      return PyPlanNode{std::make_shared<dbcompiler::MaterializeNode>(
        input.node, std::move(column_indices), std::move(relocate_column_indices))};
    },
    "input"_a,
    "column_indices"_a,
    "relocate_column_indices"_a = std::vector<SizeType>{});

  m.def(
    "reusable_materialize_node",
    [](PyPlanNode const& input) {
      return PyPlanNode{std::make_shared<dbcompiler::ReusableMaterializeNode>(input.node)};
    },
    "input"_a);

  m.def(
    "project_node",
    [](PyPlanNode const& input,
       std::vector<std::variant<dbcompiler::SizeType, PyExpression>> const& projections,
       std::vector<SizeType> preload_columns,
       SizeType tile_rows) {
      std::vector<dbcompiler::ProjectNode::Projection> core_projections;
      core_projections.reserve(projections.size());
      for (std::variant<dbcompiler::SizeType, PyExpression> const& projection : projections) {
        if (dbcompiler::SizeType const* column_idx =
              std::get_if<dbcompiler::SizeType>(&projection)) {
          core_projections.emplace_back(*column_idx);
        } else {
          core_projections.emplace_back(std::get<PyExpression>(projection).expression);
        }
      }
      return PyPlanNode{std::make_shared<dbcompiler::ProjectNode>(
        input.node,
        std::move(core_projections),
        make_preload_config(std::move(preload_columns), tile_rows))};
    },
    "input"_a,
    "projections"_a,
    "preload_columns"_a = std::vector<SizeType>{},
    "tile_rows"_a       = dbcompiler::default_preload_tile_rows);

  m.def(
    "aggregation_node",
    [](PyPlanNode const& input,
       std::optional<PyExpression> const& predicate,
       std::vector<PyAggregate> const& aggregates,
       std::vector<PyExpression> const& keys,
       dbcompiler::AggregationNode::GroupbyStrategy strategy,
       bool use_dict_preagg,
       dbcompiler::AggregationNode::HashFunction hash_function,
       std::optional<std::string> cardinality_upper_bound_table,
       std::vector<SizeType> mapping_preload_columns,
       std::vector<SizeType> aggregate_preload_columns,
       SizeType tile_rows) {
      std::vector<dbcompiler::AggregationNode::Aggregate> core_aggregates;
      core_aggregates.reserve(aggregates.size());
      for (PyAggregate const& aggregate : aggregates) {
        core_aggregates.push_back({aggregate.expression, aggregate.function});
      }
      std::vector<std::shared_ptr<dbcompiler::Expression const>> core_keys;
      core_keys.reserve(keys.size());
      for (PyExpression const& key : keys) {
        core_keys.push_back(key.expression);
      }
      dbcompiler::AggregationNode::Tuning tuning;
      tuning.strategy                      = strategy;
      tuning.use_dict_preagg               = use_dict_preagg;
      tuning.hash_function                 = hash_function;
      tuning.cardinality_upper_bound_table = std::move(cardinality_upper_bound_table);
      tuning.mapping_preload_columns       = std::move(mapping_preload_columns);
      tuning.aggregate_preload_columns     = std::move(aggregate_preload_columns);
      tuning.preload_tile_rows             = tile_rows;
      return PyPlanNode{
        std::make_shared<dbcompiler::AggregationNode>(input.node,
                                                      predicate ? predicate->expression : nullptr,
                                                      std::move(core_aggregates),
                                                      std::move(core_keys),
                                                      std::move(tuning))};
    },
    "input"_a,
    "predicate"_a.none(),
    "aggregates"_a,
    "keys"_a,
    "strategy"_a        = dbcompiler::AggregationNode::GroupbyStrategy::local_preagg_then_global,
    "use_dict_preagg"_a = false,
    "hash_function"_a   = dbcompiler::AggregationNode::HashFunction::xxhash32,
    "cardinality_upper_bound_table"_a.none() = nb::none(),
    "mapping_preload_columns"_a              = std::vector<SizeType>{},
    "aggregate_preload_columns"_a            = std::vector<SizeType>{},
    "tile_rows"_a                            = dbcompiler::default_preload_tile_rows);

  m.def(
    "sort_node",
    [](PyPlanNode const& input, std::vector<dbcompiler::SortNode::Key> keys) {
      return PyPlanNode{std::make_shared<dbcompiler::SortNode>(input.node, std::move(keys))};
    },
    "input"_a,
    "keys"_a);

  // ----------------------------------------------------------------------------- Session / query
  nb::class_<Session>(m, "Session")
    .def(nb::init<int32_t, int32_t, bool>(),
         "pool_percent_of_total_memory"_a = 90,
         "device_cache_percent_of_pool"_a = 80,
         "use_rmm_pool"_a                 = false)
    .def("cache_stats",
         [](Session& self) {
           dbcompiler::DeviceInputCacheStats const stats = self.cache_stats();
           nb::dict result;
           result["hits"]           = stats.hits;
           result["misses"]         = stats.misses;
           result["evictions"]      = stats.evictions;
           result["fallbacks"]      = stats.fallbacks;
           result["resident_bytes"] = stats.resident_bytes;
           result["num_entries"]    = stats.num_entries;
           return result;
         })
    .def(
      "register_table",
      [](Session& self, std::string const& table_name, nb::sequence const& schema) {
        self.register_table(table_name, to_catalog_schema(schema));
      },
      "table_name"_a,
      "schema"_a)
    .def("unregister_table",
         &Session::unregister_table,
         "table_name"_a,
         nb::call_guard<nb::gil_scoped_release>())
    // The schema is converted while the GIL is still held; only the file-metadata pass releases it.
    .def(
      "register_file_table",
      [](Session& self,
         std::string const& table_name,
         nb::sequence const& schema,
         std::vector<std::string> const& parquet_paths) {
        std::vector<dbcompiler::CatalogColumnSchema> catalog_schema = to_catalog_schema(schema);
        nb::gil_scoped_release release;
        self.register_file_table(table_name, std::move(catalog_schema), parquet_paths);
      },
      "table_name"_a,
      "schema"_a,
      "parquet_paths"_a)
    .def("load_parquet",
         &Session::load_parquet,
         "table_name"_a,
         "parquet_paths"_a,
         "soft_row_limit"_a,
         "residency"_a = "device",
         nb::call_guard<nb::gil_scoped_release>())
    .def("table_schema", &Session::table_schema, "table_name"_a)
    .def(
      "table_storage_stats",
      [](Session const& self, std::string const& table_name) {
        dbcompiler::CatalogTableStorageStats const stats = self.catalog().storage_stats(table_name);
        nb::list columns;
        for (dbcompiler::CatalogColumnStorageStats const& column : stats.columns) {
          nb::dict column_result;
          column_result["name"]                = column.name;
          column_result["value_bytes"]         = column.value_bytes;
          column_result["varlen_bytes"]        = column.varlen_bytes;
          column_result["position_list_bytes"] = column.position_list_bytes;
          column_result["validity_bytes"]      = column.validity_bytes;
          column_result["total_bytes"]         = column.total_bytes();
          columns.append(std::move(column_result));
        }
        nb::dict result;
        result["num_rows"]       = stats.num_rows;
        result["num_partitions"] = stats.num_partitions;
        result["columns"]        = std::move(columns);
        return result;
      },
      "table_name"_a);

  nb::class_<PyTable>(m, "Table")
    .def_prop_ro("num_rows", &PyTable::num_rows)
    .def_prop_ro("num_columns", &PyTable::num_columns)
    .def_prop_ro("is_valid", [](PyTable const& self) { return self.table != nullptr; })
    .def("_arrow_device_capsules",
         &export_arrow_device,
         "session"_a,
         "column_names"_a,
         "row_limit"_a.none() = nb::none());

  nb::class_<PyCompiledQuery>(m, "CompiledQuery")
    .def(
      "execute",
      [](PyCompiledQuery const& self, Session& session, SizeType num_threads) {
        dbcompiler::ExecuteOptions options;
        options.num_threads = num_threads;
        options.staging_mr  = session.staging_mr();
        options.input_cache = session.input_cache();
        std::unique_ptr<dbcompiler::Table> result =
          self.query.execute(session.catalog(), session.stream(), session.mr(), options);
        session.stream().synchronize();
        return PyTable{std::move(result)};
      },
      "session"_a,
      "num_threads"_a = 1,
      nb::call_guard<nb::gil_scoped_release>());

  m.def(
    "compile_plan",
    [](Session& session, PyPlanNode const& plan) {
      return PyCompiledQuery{dbcompiler::compile_plan(*plan.node, session.catalog())};
    },
    "session"_a,
    "plan"_a,
    nb::call_guard<nb::gil_scoped_release>());
}
