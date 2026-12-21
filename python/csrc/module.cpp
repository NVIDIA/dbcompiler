/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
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
#include <dbcompiler/plan/concatenate.hpp>
#include <dbcompiler/plan/exchange.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/plan/filter.hpp>
#include <dbcompiler/plan/group_join.hpp>
#include <dbcompiler/plan/inner_join.hpp>
#include <dbcompiler/plan/left_outer_join.hpp>
#include <dbcompiler/plan/materialize.hpp>
#include <dbcompiler/plan/project.hpp>
#include <dbcompiler/plan/reusable_materialize.hpp>
#include <dbcompiler/plan/semi_join.hpp>
#include <dbcompiler/plan/singleton_join.hpp>
#include <dbcompiler/plan/sort.hpp>
#include <dbcompiler/plan/string_id_mapping.hpp>
#include <dbcompiler/plan/table_scan.hpp>
#include <dbcompiler/plan/tma_preload.hpp>
#include <dbcompiler/runtime/cluster_control_plane.hpp>
#include <dbcompiler/runtime/cluster_runtime.hpp>
#include <dbcompiler/runtime/device_input_cache.hpp>
#include <dbcompiler/runtime/driver.hpp>
#include <dbcompiler/runtime/gpu_runtime.hpp>
#include <dbcompiler/sql/binder.hpp>
#include <dbcompiler/table/cudf_conversion.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/device.hpp>
#include <dbcompiler/utilities/parquet_loader.hpp>

#include <cudf/interop.hpp>
#include <cudf/table/table.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <chrono>
#include <memory>
#include <mutex>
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

// cuDF's explicit read resource covers returned columns, but some reader temporaries use the
// per-device default. Use the runtime-owned resource so any retained buffers outlive this scope.
// The mutex serializes Session loaders; unrelated RMM users must not change or use the defaults
// concurrently with loading.
// Making the runtime pool the permanent default is the obvious alternative, but RMM's default is a
// process-wide setting.
std::mutex parquet_default_resource_mutex;

class ScopedParquetResource {
 public:
  explicit ScopedParquetResource(dbcompiler::GPURuntime const& runtime)
    : device_{runtime.device().value},
      previous_{rmm::mr::set_per_device_resource(device_, runtime.mr())}
  {
  }

  ~ScopedParquetResource() { rmm::mr::set_per_device_resource(device_, std::move(previous_)); }

  ScopedParquetResource(ScopedParquetResource const&)            = delete;
  ScopedParquetResource& operator=(ScopedParquetResource const&) = delete;

 private:
  rmm::cuda_device_id device_;
  cuda::mr::any_resource<cuda::mr::device_accessible> previous_;
};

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

/// Shared with result handles and Arrow release callbacks, independently of Python object lifetime.
struct SessionResources {
  SessionResources(std::vector<std::shared_ptr<dbcompiler::GPURuntime>> selected,
                   SizeType compile_threads)
    : runtimes{std::move(selected)}, compile_service{compile_threads}
  {
  }

  ~SessionResources()
  {
    for (auto const& runtime : runtimes) {
      // A prior CUDA failure must not throw again while releasing the session.
      try {
        runtime->synchronize();
      } catch (...) {
      }
      try {
        runtime->clear_input_cache();
      } catch (...) {
      }
    }
  }

  std::vector<std::shared_ptr<dbcompiler::GPURuntime>> runtimes;
  dbcompiler::Catalog catalog;
  dbcompiler::JitCompileService compile_service;
  /// Null unless the session joined a cluster. Destroyed before the runtimes whose pools it
  /// registered.
  std::unique_ptr<dbcompiler::ClusterRuntime> cluster;
};

/**
 * @brief Runs `action`, aborting the session's cluster first when `action` throws.
 *
 * Every rank of a cluster compiles and executes the same queries in the same order. A rank that
 * fails one of those calls would otherwise leave the other ranks waiting for it at their next
 * barrier, without limit by default.
 */
template <typename Action>
decltype(auto) abort_cluster_on_failure(SessionResources const& resources, Action&& action)
{
  try {
    return std::forward<Action>(action)();
  } catch (std::exception const& error) {
    if (resources.cluster != nullptr && resources.cluster->world_size() > 1) {
      resources.cluster->control_plane().abort(error.what());
    }
    throw;
  }
}

/// What a session needs to join a cluster, as Python's Cluster object describes it.
struct ClusterJoinRequest {
  dbcompiler::ClusterEnvironment environment;
  dbcompiler::ClusterRuntimeOptions options;
};

/// Python's session owns a catalog and shared host storage plus one core runtime per selected GPU.
class Session {
 public:
  Session(int32_t pool_percent_of_total_memory,
          int32_t device_cache_percent_of_pool,
          dbcompiler::DevicePoolKind pool_kind,
          std::optional<std::vector<int>> const& gpus,
          SizeType compile_threads,
          std::optional<SizeType> num_threads,
          std::optional<ClusterJoinRequest> const& cluster,
          std::optional<std::size_t> staging_pool_bytes)
    : num_threads_{num_threads}
  {
    std::vector<dbcompiler::GPUDeviceId> devices;
    if (gpus.has_value()) {
      for (int device : *gpus) {
        devices.push_back(dbcompiler::GPUDeviceId{device});
      }
    } else {
      int device = 0;
      DBCOMPILER_CUDA_TRY(cudaGetDevice(&device));
      devices.push_back(dbcompiler::GPUDeviceId{device});
    }
    DBCOMPILER_EXPECTS(!num_threads.has_value() || *num_threads >= devices.size(),
                       "num_threads must provide at least one thread per enabled GPU");
    dbcompiler::GPURuntimeOptions const options{
      pool_percent_of_total_memory, device_cache_percent_of_pool, pool_kind};
    // Zero keeps each node's default initial size.
    dbcompiler::NumaNodeRuntimeOptions host_options;
    host_options.staging_pool_bytes = staging_pool_bytes.value_or(0);
    std::unique_ptr<dbcompiler::ClusterRuntime> joined;
    std::vector<std::shared_ptr<dbcompiler::GPURuntime>> runtimes;
    if (cluster.has_value()) {
      dbcompiler::ClusterRuntimeOptions cluster_options = cluster->options;
      cluster_options.num_threads                       = num_threads;

      joined = dbcompiler::ClusterRuntime::create(
        cluster->environment, devices, options, cluster_options, host_options);
      runtimes.assign(joined->runtimes().begin(), joined->runtimes().end());
    } else {
      runtimes = dbcompiler::GPURuntime::create_group(devices, options, host_options);
    }
    resources_ = std::shared_ptr<SessionResources>{
      new SessionResources{std::move(runtimes), compile_threads}, [](SessionResources* resources) {
        rmm::cuda_set_device_raii const guard{
          rmm::cuda_device_id{resources->runtimes.front()->device().value}};
        delete resources;
      }};
    resources_->cluster = std::move(joined);
  }

  /// The cluster this session runs across, or null when its queries run only on this node.
  [[nodiscard]] dbcompiler::ClusterRuntime const* multi_node_cluster() const
  {
    auto const& cluster = resources_->cluster;
    return cluster != nullptr && cluster->world_size() > 1 ? cluster.get() : nullptr;
  }

  /// Runs `action`, aborting the cluster when it throws in a session that spans several nodes.
  template <typename Action>
  decltype(auto) abort_cluster_on_failure(Action&& action) const
  { return ::abort_cluster_on_failure(*resources_, std::forward<Action>(action)); }

  /**
   * @brief Waits for every rank to reach this barrier. A local session returns immediately.
   */
  void barrier() const
  {
    abort_cluster_on_failure([this] {
      dbcompiler::ClusterRuntime const* const cluster = multi_node_cluster();
      if (cluster == nullptr) { return; }
      auto const run = cluster->acquire_run();
      cluster->control_plane().barrier();
    });
  }

  [[nodiscard]] std::shared_ptr<dbcompiler::GPURuntime> runtime(std::optional<int> gpu = {}) const
  {
    if (!gpu.has_value()) { return resources_->runtimes.front(); }
    for (auto const& runtime : resources_->runtimes) {
      if (runtime->device().value == *gpu) { return runtime; }
    }
    throw dbcompiler::LogicError{"GPU is not enabled in this session"};
  }

  /// Threads that a run uses when it does not choose, or null for one per selected GPU.
  [[nodiscard]] std::optional<SizeType> num_threads() const { return num_threads_; }

  [[nodiscard]] std::vector<int> gpus() const
  {
    std::vector<int> devices;
    for (auto const& runtime : resources_->runtimes) {
      devices.push_back(runtime->device().value);
    }
    return devices;
  }

  /// Match query execution's lock order even when a session's placement order is reversed.
  [[nodiscard]] auto ordered_runtimes() const
  {
    auto ordered = resources_->runtimes;
    std::sort(ordered.begin(), ordered.end(), [](auto const& left, auto const& right) {
      return left->device().value < right->device().value;
    });
    return ordered;
  }

  /// The CPU NUMA node runtimes of the session's GPUs, each once, ordered by their first GPU.
  [[nodiscard]] std::vector<std::shared_ptr<dbcompiler::NumaNodeRuntime>> host_runtimes() const
  {
    std::vector<std::shared_ptr<dbcompiler::NumaNodeRuntime>> hosts;
    for (auto const& runtime : resources_->runtimes) {
      auto const& host = runtime->host_runtime();
      if (host != nullptr && std::find(hosts.begin(), hosts.end(), host) == hosts.end()) {
        hosts.push_back(host);
      }
    }
    return hosts;
  }

  [[nodiscard]] std::shared_ptr<SessionResources> resources() const { return resources_; }
  [[nodiscard]] auto const& runtimes() const { return resources_->runtimes; }
  [[nodiscard]] dbcompiler::Catalog const& catalog() const { return resources_->catalog; }
  [[nodiscard]] dbcompiler::JitCompileService& compile_service() const
  { return resources_->compile_service; }

  void register_table(std::string const& table_name,
                      std::vector<dbcompiler::CatalogColumnSchema> schema)
  { resources_->catalog.register_table(table_name, std::move(schema)); }

  void register_file_table(std::string const& table_name,
                           std::vector<dbcompiler::CatalogColumnSchema> schema,
                           std::vector<std::string> const& parquet_paths)
  {
    dbcompiler::CUDADeviceGuard const guard{runtime()->device()};
    resources_->catalog.register_file_table(table_name, std::move(schema), parquet_paths);
  }

  /// Creates the pinned staging pool of every CPU NUMA node near a session GPU that has none yet.
  /// A file scan would otherwise create its node's pool inside the first execution, where
  /// populating and pinning the pool's whole initial size would be timed as query work.
  void create_staging_pools()
  {
    for (auto const& gpu_runtime : resources_->runtimes) {
      auto const& host = gpu_runtime->host_runtime();
      if (host == nullptr) { continue; }
      // A new pool asks how the current device reaches host memory, so a GPU near the node is
      // made current. GPUs that share a node find its pool already created.
      dbcompiler::CUDADeviceGuard const guard{gpu_runtime->device()};
      static_cast<void>(host->staging_mr());
    }
  }

  void unregister_table(std::string const& table_name)
  {
    DBCOMPILER_EXPECTS(catalog().has_table(table_name),
                       "Session::unregister_table: table name is not registered");
    std::vector<dbcompiler::Table const*> partitions;
    if (!catalog().is_file_backed(table_name)) {
      for (auto const& partition : catalog().get_partitions(table_name)) {
        partitions.push_back(partition.get());
      }
    }
    std::vector<std::unique_lock<std::mutex>> locks;
    for (auto const& runtime : ordered_runtimes()) {
      locks.push_back(runtime->acquire_execution());
      runtime->synchronize();
      dbcompiler::CUDADeviceGuard const guard{runtime->device()};
      if (runtime->input_cache() != nullptr) {
        DBCOMPILER_EXPECTS(runtime->input_cache()->invalidate_partitions(partitions),
                           "Session::unregister_table: input-cache entries are still in use");
      }
    }
    resources_->catalog.unregister_table(table_name);
  }

  void maintain_dictionaries(SizeType max_cardinality)
  {
    abort_cluster_on_failure([&] {
      std::lock_guard phase_lock{setup_mutex_};
      DBCOMPILER_EXPECTS(!compilation_started_,
                         "Dictionary maintenance must run before the first query compilation");
      std::vector<dbcompiler::ParquetLoadDestination> devices;
      for (auto const& candidate : runtimes()) {
        devices.push_back(
          {candidate->device(), candidate->stream(), candidate->mr(), candidate->mr()});
      }
      resources_->catalog.maintain_dictionaries(devices, max_cardinality);
    });
  }

  // Closing setup is irreversible, including when compilation later fails.
  void begin_compilation()
  {
    std::lock_guard phase_lock{setup_mutex_};
    compilation_started_ = true;
  }

  void load_parquet(std::string const& table_name,
                    std::vector<std::string> const& parquet_paths,
                    std::size_t soft_row_limit,
                    std::string const& residency,
                    std::optional<int> gpu,
                    std::optional<std::vector<int>> const& gpus)
  {
    abort_cluster_on_failure([&] {
      std::lock_guard phase_lock{setup_mutex_};
      dbcompiler::ClusterRuntime* shard_cluster =
        residency == "host" ? resources_->cluster.get() : nullptr;
      std::unique_lock<std::mutex> cluster_lock;
      if (shard_cluster != nullptr) { cluster_lock = shard_cluster->acquire_run(); }
      DBCOMPILER_EXPECTS(!(gpu.has_value() && gpus.has_value()), "Specify either gpu or gpus");
      DBCOMPILER_EXPECTS(residency == "host" || residency == "device",
                         "load_parquet: residency must be 'device' or 'host'");
      std::vector<std::shared_ptr<dbcompiler::GPURuntime>> selected;
      if (gpu.has_value()) {
        selected.push_back(runtime(gpu));
      } else if (gpus.has_value()) {
        for (int device : *gpus) {
          auto candidate = runtime(device);
          DBCOMPILER_EXPECTS(
            std::find(selected.begin(), selected.end(), candidate) == selected.end(),
            "Duplicate GPU in loading group");
          selected.push_back(std::move(candidate));
        }
      } else {
        selected.push_back(resources_->runtimes.front());
      }
      DBCOMPILER_EXPECTS(!selected.empty(), "Loading GPU group must not be empty");
      // Acquire in device order, matching cooperative query execution.
      std::vector<std::unique_lock<std::mutex>> locks;
      for (auto const& candidate : ordered_runtimes()) {
        if (std::find(selected.begin(), selected.end(), candidate) != selected.end()) {
          locks.push_back(candidate->acquire_execution());
        }
      }
      std::vector<std::string> column_names;
      for (dbcompiler::CatalogColumnSchema const& column : catalog().get_schema(table_name)) {
        column_names.push_back(column.name);
      }
      std::vector<dbcompiler::ParquetLoadDestination> destinations;
      for (auto const& candidate : selected) {
        dbcompiler::CUDADeviceGuard const guard{candidate->device()};
        rmm::device_async_resource_ref storage = candidate->mr();
        if (residency == "host") {
          DBCOMPILER_EXPECTS(candidate->host_runtime() != nullptr,
                             "Host loading requires a known CPU NUMA home",
                             dbcompiler::NotImplementedError);
          storage = candidate->host_runtime()->host_mr();
        }
        destinations.push_back(
          {candidate->device(), candidate->stream(), candidate->mr(), storage});
      }
      std::lock_guard resource_lock{parquet_default_resource_mutex};
      std::vector<std::unique_ptr<ScopedParquetResource>> resource_guards;
      for (auto const& candidate : selected) {
        resource_guards.push_back(std::make_unique<ScopedParquetResource>(*candidate));
      }
      dbcompiler::load_parquet_to_catalog(
        resources_->catalog,
        table_name,
        parquet_paths,
        column_names,
        soft_row_limit,
        destinations,
        shard_cluster == nullptr ? nullptr : &shard_cluster->control_plane());
    });
  }

  [[nodiscard]] std::vector<std::tuple<std::string, DataType, dbcompiler::ColumnEncoding>>
  table_schema(std::string const& table_name) const
  {
    std::vector<std::tuple<std::string, DataType, dbcompiler::ColumnEncoding>> schema;
    for (dbcompiler::CatalogColumnSchema const& column : catalog().get_schema(table_name)) {
      schema.emplace_back(column.name, column.type, column.encoding);
    }
    return schema;
  }

 private:
  std::optional<SizeType> num_threads_;
  std::shared_ptr<SessionResources> resources_;
  // Serialize loading, maintenance, and the transition into query compilation.
  std::mutex setup_mutex_;
  bool compilation_started_ = false;
};

/// Result-table handle. `table` becomes null once the handle is consumed by the Arrow export.
struct PyTable {
  std::shared_ptr<SessionResources> session;
  std::shared_ptr<dbcompiler::GPURuntime> runtime;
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
 * @brief A compilation that Python has not retrieved yet.
 *
 * Holding the session's resources keeps its compile service and GPUs alive until `result` prepares
 * the code, even if the Python session is released first. `retrieved` is checked and set while the
 * GIL is held, so two threads calling `result` at once cannot both reach `PendingQuery::get`.
 */
struct PyPendingQuery {
  std::shared_ptr<SessionResources> session;
  dbcompiler::PendingQuery pending;
  bool retrieved = false;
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
    auto execution = self.runtime->acquire_execution();
    dbcompiler::CUDADeviceGuard const guard{self.runtime->device()};
    auto cudf_table = dbcompiler::to_cudf(
      std::move(self.table), self.runtime->stream(), self.runtime->mr(), row_limit);

    std::vector<cudf::column_metadata> metadata;
    metadata.reserve(column_names.size());
    for (std::string const& column_name : column_names) {
      metadata.emplace_back(column_name);
    }
    schema = cudf::to_arrow_schema(cudf_table->view(), metadata);
    device_array =
      cudf::to_arrow_device(std::move(*cudf_table), self.runtime->stream(), self.runtime->mr());
    self.runtime->synchronize();

    // The consumer moves ArrowArray, including this release callback. Retain native owners there,
    // rather than relying on the Python Table or Session staying alive after export.
    struct ArrowOwner {
      std::shared_ptr<SessionResources> session;
      std::shared_ptr<dbcompiler::GPURuntime> runtime;
      void* private_data;
      void (*release)(ArrowArray*);
    };
    ArrowArray& array = device_array->array;
    auto owner =
      std::make_unique<ArrowOwner>(self.session, self.runtime, array.private_data, array.release);
    array.private_data = owner.release();
    array.release      = [](ArrowArray* array) {
      auto owner = std::unique_ptr<ArrowOwner>{static_cast<ArrowOwner*>(array->private_data)};
      rmm::cuda_set_device_raii const guard{rmm::cuda_device_id{owner->runtime->device().value}};
      array->private_data = owner->private_data;
      array->release      = owner->release;
      array->release(array);
    };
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

#ifdef DBCOMPILER_ENABLE_NIXL
  m.attr("nixl_enabled") = true;
#else
  m.attr("nixl_enabled") = false;
#endif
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
    .value("DECIMAL128", DataType::DECIMAL128)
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
      if (self.type_id() == DataType::DECIMAL64 || self.type_id() == DataType::DECIMAL128) {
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
      if (type_id == DataType::DECIMAL64 || type_id == DataType::DECIMAL128) {
        return DataType{type_id, scale, nullable};
      }
      DBCOMPILER_EXPECTS(scale == 0, "scale is only supported for decimal types");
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

  nb::enum_<dbcompiler::AggregationNode::Algorithm>(m, "AggregateAlgorithm")
    .value("HASH", dbcompiler::AggregationNode::Algorithm::hash)
    .value("RLE_RUN", dbcompiler::AggregationNode::Algorithm::rle_run);

  nb::enum_<dbcompiler::AggregationNode::HashFunction>(m, "GroupbyHashFunction")
    .value("XXHASH32", dbcompiler::AggregationNode::HashFunction::xxhash32)
    .value("IDENTITY", dbcompiler::AggregationNode::HashFunction::identity);

  nb::enum_<dbcompiler::JoinBuildStrategy>(m, "JoinBuildStrategy")
    .value("BUILD_LEFT", dbcompiler::JoinBuildStrategy::build_left)
    .value("BUILD_RIGHT", dbcompiler::JoinBuildStrategy::build_right);

  nb::enum_<dbcompiler::InnerJoinStrategy>(m, "InnerJoinStrategy")
    .value("GENERIC", dbcompiler::InnerJoinStrategy::generic)
    .value("DISTINCT_RIGHT_KEYS", dbcompiler::InnerJoinStrategy::distinct_right_keys);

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
       SizeType tile_rows,
       bool replicated_build) {
      return PyPlanNode{std::make_shared<dbcompiler::SemiJoinNode>(
        left.node,
        right.node,
        unwrap_expressions(left_keys),
        unwrap_expressions(right_keys),
        residual_predicate ? residual_predicate->expression : nullptr,
        build_strategy,
        make_preload_config(std::move(left_preload_columns), tile_rows),
        make_preload_config(std::move(right_preload_columns), tile_rows),
        replicated_build)};
    },
    "left"_a,
    "right"_a,
    "left_keys"_a,
    "right_keys"_a,
    "residual_predicate"_a.none() = nb::none(),
    "build_strategy"_a            = dbcompiler::JoinBuildStrategy::build_left,
    "left_preload_columns"_a      = std::vector<SizeType>{},
    "right_preload_columns"_a     = std::vector<SizeType>{},
    "tile_rows"_a                 = dbcompiler::default_preload_tile_rows,
    "replicated_build"_a          = false);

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
       SizeType tile_rows,
       bool replicated_build) {
      return PyPlanNode{std::make_shared<dbcompiler::AntiJoinNode>(
        left.node,
        right.node,
        unwrap_expressions(left_keys),
        unwrap_expressions(right_keys),
        residual_predicate ? residual_predicate->expression : nullptr,
        build_strategy,
        make_preload_config(std::move(left_preload_columns), tile_rows),
        make_preload_config(std::move(right_preload_columns), tile_rows),
        replicated_build)};
    },
    "left"_a,
    "right"_a,
    "left_keys"_a,
    "right_keys"_a,
    "residual_predicate"_a.none() = nb::none(),
    "build_strategy"_a            = dbcompiler::JoinBuildStrategy::build_right,
    "left_preload_columns"_a      = std::vector<SizeType>{},
    "right_preload_columns"_a     = std::vector<SizeType>{},
    "tile_rows"_a                 = dbcompiler::default_preload_tile_rows,
    "replicated_build"_a          = false);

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
    "left_outer_join_node",
    [](PyPlanNode const& left,
       PyPlanNode const& right,
       std::vector<PyExpression> const& left_keys,
       std::vector<PyExpression> const& right_keys,
       std::optional<PyExpression> const& residual_predicate,
       std::optional<dbcompiler::JoinBuildStrategy> build_strategy,
       dbcompiler::OuterJoinStrategy strategy,
       std::vector<SizeType> left_preload_columns,
       std::vector<SizeType> right_preload_columns,
       SizeType tile_rows) {
      return PyPlanNode{std::make_shared<dbcompiler::LeftOuterJoinNode>(
        left.node,
        right.node,
        unwrap_expressions(left_keys),
        unwrap_expressions(right_keys),
        residual_predicate ? residual_predicate->expression : nullptr,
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
    "left_preload_columns"_a       = std::vector<SizeType>{},
    "right_preload_columns"_a      = std::vector<SizeType>{},
    "tile_rows"_a                  = dbcompiler::default_preload_tile_rows,
    "strategy"_a                   = dbcompiler::GroupJoinStrategy::generic,
    "preaggregate_hash_function"_a = dbcompiler::AggregationNode::HashFunction::xxhash32,
    "preaggregate_cardinality_upper_bound_table"_a.none() = nb::none());

  m.def(
    "broadcast_node",
    [](PyPlanNode const& input) {
      return PyPlanNode{std::make_shared<dbcompiler::BroadcastNode>(input.node)};
    },
    "input"_a);
  m.def(
    "hash_shuffle_node",
    [](PyPlanNode const& input,
       std::vector<PyExpression> const& keys,
       std::vector<SizeType> preload_columns,
       SizeType tile_rows) {
      return PyPlanNode{std::make_shared<dbcompiler::ShuffleNode>(
        input.node,
        dbcompiler::HashPartitioner{unwrap_expressions(keys),
                                    make_preload_config(std::move(preload_columns), tile_rows)})};
    },
    "input"_a,
    "keys"_a,
    "preload_columns"_a = std::vector<SizeType>{},
    "tile_rows"_a       = dbcompiler::default_preload_tile_rows);
  m.def(
    "split_shuffle_node",
    [](PyPlanNode const& input) {
      return PyPlanNode{
        std::make_shared<dbcompiler::ShuffleNode>(input.node, dbcompiler::SplitPartitioner{})};
    },
    "input"_a);
  m.def(
    "gather_node",
    [](PyPlanNode const& input) {
      return PyPlanNode{std::make_shared<dbcompiler::GatherNode>(input.node)};
    },
    "input"_a);
  m.def(
    "concatenate_node",
    [](PyPlanNode const& input) {
      return PyPlanNode{std::make_shared<dbcompiler::ConcatenateNode>(input.node)};
    },
    "input"_a);

  for (bool to_string : {false, true}) {
    m.def(
      to_string ? "id_to_string_node" : "string_to_id_node",
      [to_string](PyPlanNode const& input,
                  std::vector<SizeType> const& indices,
                  std::string const& table_name,
                  std::vector<std::string> const& names) {
        DBCOMPILER_EXPECTS(indices.size() == names.size(),
                           "Dictionary column names must match indices");
        std::vector<dbcompiler::StringIdMappingColumn> columns;
        for (SizeType mapping_idx = 0; mapping_idx < indices.size(); ++mapping_idx) {
          columns.push_back({indices[mapping_idx], table_name, names[mapping_idx]});
        }
        return PyPlanNode{
          std::make_shared<dbcompiler::StringIdMappingNode>(input.node, columns, to_string)};
      },
      "input"_a,
      "indices"_a,
      "table_name"_a,
      "names"_a);
  }

  m.def(
    "materialize_node",
    [](PyPlanNode const& input,
       std::vector<dbcompiler::SizeType> column_indices,
       std::vector<dbcompiler::SizeType> relocate_column_indices,
       std::vector<dbcompiler::SizeType> compact_column_indices) {
      return PyPlanNode{
        std::make_shared<dbcompiler::MaterializeNode>(input.node,
                                                      std::move(column_indices),
                                                      std::move(relocate_column_indices),
                                                      std::move(compact_column_indices))};
    },
    "input"_a,
    "column_indices"_a,
    "relocate_column_indices"_a = std::vector<SizeType>{},
    "compact_column_indices"_a  = std::vector<SizeType>{});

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
       SizeType tile_rows,
       dbcompiler::AggregationNode::Algorithm algorithm) {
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
      tuning.algorithm                     = algorithm;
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
    "tile_rows"_a                            = dbcompiler::default_preload_tile_rows,
    "algorithm"_a                            = dbcompiler::AggregationNode::Algorithm::hash);

  m.def(
    "sort_node",
    [](PyPlanNode const& input,
       std::vector<dbcompiler::SortNode::Key> keys,
       std::optional<SizeType> limit) {
      return PyPlanNode{std::make_shared<dbcompiler::SortNode>(input.node, std::move(keys), limit)};
    },
    "input"_a,
    "keys"_a,
    "limit"_a = nb::none());

  // ----------------------------------------------------------------------------- Session / query
  nb::enum_<dbcompiler::DevicePoolKind>(m, "DevicePoolKind")
    .value("AUTOMATIC", dbcompiler::DevicePoolKind::automatic)
    .value("RMM", dbcompiler::DevicePoolKind::rmm)
    .value("CUDA_ASYNC", dbcompiler::DevicePoolKind::cuda_async)
    .value("RMM_FABRIC", dbcompiler::DevicePoolKind::rmm_fabric);

  // The launcher's variables, which Python's Cluster object reads and passes to Session.
  nb::class_<dbcompiler::ClusterEnvironment>(m, "ClusterEnvironment")
    .def(
      "__init__",
      [](dbcompiler::ClusterEnvironment* self,
         int rank,
         int world_size,
         int local_rank,
         std::string master_address,
         std::uint16_t master_port,
         std::string job_token) {
        new (self) dbcompiler::ClusterEnvironment{rank,
                                                  world_size,
                                                  local_rank,
                                                  std::move(master_address),
                                                  master_port,
                                                  std::move(job_token)};
      },
      "rank"_a,
      "world_size"_a,
      "local_rank"_a,
      "master_address"_a,
      "master_port"_a,
      "job_token"_a)
    .def_static("from_environment", &dbcompiler::ClusterEnvironment::from_environment)
    .def_ro("rank", &dbcompiler::ClusterEnvironment::rank)
    .def_ro("world_size", &dbcompiler::ClusterEnvironment::world_size)
    .def_ro("local_rank", &dbcompiler::ClusterEnvironment::local_rank);

  nb::class_<ClusterJoinRequest>(m, "ClusterJoinRequest")
    .def(
      "__init__",
      [](ClusterJoinRequest* self,
         dbcompiler::ClusterEnvironment environment,
         std::vector<std::string> nixl_backends,
         std::optional<double> barrier_timeout_seconds,
         std::string const& transport) {
        DBCOMPILER_EXPECTS(transport == "vmm" || transport == "nixl", "Invalid cluster transport");
        dbcompiler::ClusterRuntimeOptions options;
        options.transport     = transport == "vmm" ? dbcompiler::ClusterTransport::vmm
                                                   : dbcompiler::ClusterTransport::nixl;
        options.nixl_backends = std::move(nixl_backends);
        if (barrier_timeout_seconds.has_value()) {
          options.control_plane.barrier_timeout =
            std::chrono::milliseconds{static_cast<int64_t>(*barrier_timeout_seconds * 1000)};
        }
        new (self) ClusterJoinRequest{std::move(environment), std::move(options)};
      },
      "environment"_a,
      "nixl_backends"_a,
      "barrier_timeout_seconds"_a.none() = nb::none(),
      "transport"_a                      = "vmm");

  nb::class_<Session>(m, "Session")
    // A compile_threads of zero uses one compile thread per hardware thread. Joining a cluster
    // waits for the other ranks, so the GIL is released.
    .def(nb::init<int32_t,
                  int32_t,
                  dbcompiler::DevicePoolKind,
                  std::optional<std::vector<int>> const&,
                  SizeType,
                  std::optional<SizeType>,
                  std::optional<ClusterJoinRequest> const&,
                  std::optional<std::size_t>>(),
         "pool_percent_of_total_memory"_a = 90,
         "device_cache_percent_of_pool"_a = 80,
         "pool_kind"_a                    = dbcompiler::DevicePoolKind::automatic,
         "gpus"_a.none()                  = nb::none(),
         "compile_threads"_a              = 0,
         "num_threads"_a.none()           = nb::none(),
         "cluster"_a.none()               = nb::none(),
         "staging_pool_bytes"_a.none()    = nb::none(),
         nb::call_guard<nb::gil_scoped_release>())
    .def_prop_ro("gpus", &Session::gpus)
    .def("barrier", &Session::barrier, nb::call_guard<nb::gil_scoped_release>())
    .def(
      "abort_cluster",
      [](Session const& session, std::string const& reason) {
        if (auto const* cluster = session.multi_node_cluster()) {
          cluster->control_plane().abort(reason);
        }
      },
      "reason"_a,
      nb::call_guard<nb::gil_scoped_release>())
    .def(
      "cache_stats",
      [](Session& self, std::optional<int> gpu) {
        dbcompiler::DeviceInputCacheStats const stats = self.runtime(gpu)->cache_stats();
        nb::dict result;
        result["hits"]           = stats.hits;
        result["misses"]         = stats.misses;
        result["evictions"]      = stats.evictions;
        result["fallbacks"]      = stats.fallbacks;
        result["resident_bytes"] = stats.resident_bytes;
        result["num_entries"]    = stats.num_entries;
        return result;
      },
      "gpu"_a.none() = nb::none())
    // One entry per CPU NUMA node, because the GPUs near a node share its I/O cache and summing
    // per GPU would count that cache more than once.
    .def("io_cache_stats",
         [](Session& self) {
           nb::list result;
           for (auto const& host : self.host_runtimes()) {
             dbcompiler::io::IOCacheStats const stats = host->io_cache_stats();
             nb::dict node_stats;
             node_stats["numa_node"]          = host->node().value;
             node_stats["hits"]               = stats.hits;
             node_stats["misses"]             = stats.misses;
             node_stats["evictions"]          = stats.evictions;
             node_stats["resident_bytes"]     = stats.resident_bytes;
             node_stats["num_entries"]        = stats.num_entries;
             node_stats["staging_pool_bytes"] = host->staging_pool_bytes();
             result.append(node_stats);
           }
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
    .def("create_staging_pools",
         &Session::create_staging_pools,
         nb::call_guard<nb::gil_scoped_release>())
    .def("load_parquet",
         &Session::load_parquet,
         "table_name"_a,
         "parquet_paths"_a,
         "soft_row_limit"_a,
         "residency"_a   = "device",
         "gpu"_a.none()  = nb::none(),
         "gpus"_a.none() = nb::none(),
         nb::call_guard<nb::gil_scoped_release>())
    .def(
      "table_partition_locations",
      [](Session const& self, std::string const& table_name) {
        nb::list locations;
        for (auto const& placement : self.catalog().get_partition_placements(table_name)) {
          nb::dict location;
          location["numa_node"] =
            placement.host_node ? nb::cast(placement.host_node->value) : nb::none();
          location["gpu"] = placement.device ? nb::cast(placement.device->value) : nb::none();
          location["unknown_host"] = placement.has_unknown_host;
          locations.append(std::move(location));
        }
        return locations;
      },
      "table_name"_a)
    .def("maintain_dictionaries",
         &Session::maintain_dictionaries,
         "max_cardinality"_a = 65536,
         nb::call_guard<nb::gil_scoped_release>())
    .def(
      "dictionary_info",
      [](Session const& self, std::string const& table_name, std::string const& column_name) {
        auto const& schema = self.catalog().get_schema(table_name);
        auto column        = std::find_if(schema.begin(), schema.end(), [&](auto const& candidate) {
          return candidate.name == column_name;
        });
        DBCOMPILER_EXPECTS(column != schema.end(), "Unknown dictionary column");
        nb::dict info;
        info["scope"] =
          column->encoding.has_pos_list ? (column->dict_is_global ? "global" : "local") : "none";
        info["cardinality"] = nb::none();
        if (column->dict_is_global) {
          auto const& partitions    = self.catalog().get_partitions(table_name);
          SizeType const column_idx = std::distance(schema.begin(), column);
          info["cardinality"] =
            nb::cast(partitions.front()->column(column_idx)->data_size() / sizeof(uint64_t));
        }
        return info;
      },
      "table_name"_a,
      "column_name"_a)
    .def("table_schema", &Session::table_schema, "table_name"_a)
    .def(
      "plan_sql",
      [](Session const& self, std::string const& sql) {
        auto bound = dbcompiler::sql::plan_sql(self.catalog(), sql);
        return nb::make_tuple(
          PyPlanNode{std::move(bound.plan)}, std::move(bound.names), std::move(bound.types));
      },
      "sql"_a)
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
    .def_prop_ro("device", [](PyTable const& self) { return self.runtime->device().value; })
    .def_prop_ro("num_rows", &PyTable::num_rows)
    .def_prop_ro("num_columns", &PyTable::num_columns)
    .def_prop_ro("is_valid", [](PyTable const& self) { return self.table != nullptr; })
    .def("_arrow_device_capsules",
         &export_arrow_device,
         "column_names"_a,
         "row_limit"_a.none() = nb::none());

  nb::class_<PyCompiledQuery>(m, "CompiledQuery")
    .def(
      "execute",
      [](PyCompiledQuery const& self,
         Session& session,
         std::optional<SizeType> num_threads,
         std::optional<int> gpu,
         std::optional<std::vector<int>> const& gpus,
         std::optional<SizeType> num_instances,
         std::optional<SizeType> num_hash_partitions,
         std::optional<std::string> const& exchange_delivery) -> std::optional<PyTable> {
        return session.abort_cluster_on_failure([&]() -> std::optional<PyTable> {
          DBCOMPILER_EXPECTS(!(gpu.has_value() && gpus.has_value()), "Specify either gpu or gpus");
          dbcompiler::ExecuteOptions options;
          options.num_threads   = num_threads.has_value() ? num_threads : session.num_threads();
          options.num_instances = num_instances;
          options.num_hash_partitions = num_hash_partitions;
          if (exchange_delivery.has_value()) {
            DBCOMPILER_EXPECTS(*exchange_delivery == "borrow" || *exchange_delivery == "copy",
                               "exchange_delivery must be 'borrow' or 'copy'");
            options.exchange_delivery = *exchange_delivery == "borrow"
                                          ? dbcompiler::ExchangeDeliveryClass::borrow
                                          : dbcompiler::ExchangeDeliveryClass::copy;
          }
          if (auto const* cluster = session.multi_node_cluster()) {
            DBCOMPILER_EXPECTS(!gpu.has_value() && !gpus.has_value(),
                               "A session that spans several nodes runs every query on all of its "
                               "GPUs, so gpu and gpus must be None");
            auto result = self.query.execute(session.catalog(), *cluster, options);
            if (result == nullptr) { return std::nullopt; }
            return PyTable{session.resources(), session.runtime(), std::move(result)};
          }
          options.gpus.emplace();
          if (gpus.has_value()) {
            for (int device : *gpus) {
              options.gpus->push_back(dbcompiler::GPUDeviceId{device});
            }
          } else {
            options.gpus->push_back(session.runtime(gpu)->device());
          }
          auto result  = self.query.execute(session.catalog(), session.runtimes(), options);
          auto runtime = session.runtime(options.gpus->front().value);
          return PyTable{session.resources(), std::move(runtime), std::move(result)};
        });
      },
      "session"_a,
      "num_threads"_a.none()         = nb::none(),
      "gpu"_a.none()                 = nb::none(),
      "gpus"_a.none()                = nb::none(),
      "num_instances"_a.none()       = nb::none(),
      "num_hash_partitions"_a.none() = nb::none(),
      "exchange_delivery"_a.none()   = nb::none(),
      nb::call_guard<nb::gil_scoped_release>())
    .def_prop_ro("link_timings", [](PyCompiledQuery const& self) {
      nb::list entries;
      for (dbcompiler::LinkUnitTimings const& link_unit : self.query.link_unit_timings()) {
        nb::dict entry;
        entry["container_idx"]      = link_unit.container_idx;
        entry["pipeline_idx"]       = link_unit.pipeline_idx;
        entry["operator_idx"]       = link_unit.operator_idx;
        entry["unit_idx"]           = link_unit.unit_idx;
        entry["kernel_names"]       = link_unit.kernel_names;
        entry["compile_ms"]         = link_unit.timings.compile_ms;
        entry["fatbin_load_ms"]     = link_unit.timings.fatbin_load_ms;
        entry["jitlink_ms"]         = link_unit.timings.jitlink_ms;
        entry["module_load_ms"]     = link_unit.timings.module_load_ms;
        entry["ltoir_size"]         = link_unit.timings.ltoir_size;
        entry["kernel_object_size"] = link_unit.timings.kernel_object_size;
        entry["cubin_size"]         = link_unit.timings.cubin_size;
        entries.append(std::move(entry));
      }
      return entries;
    });

  nb::class_<PyPendingQuery>(m, "PendingQuery")
    .def("done", [](PyPendingQuery const& self) { return self.pending.is_ready(); })
    .def("result", [](PyPendingQuery& self) {
      DBCOMPILER_EXPECTS(!self.retrieved, "PendingQuery.result: the query was already retrieved");
      self.retrieved = true;
      nb::gil_scoped_release release;
      return abort_cluster_on_failure(*self.session,
                                      [&] { return PyCompiledQuery{self.pending.get()}; });
    });

  // Lowering runs before this returns, so plan errors are raised here. Compiling and linking
  // continue on the session's compile service.
  m.def(
    "compile_plan_async",
    [](Session& session, PyPlanNode const& plan) {
      session.begin_compilation();
      return session.abort_cluster_on_failure([&] {
        std::vector<dbcompiler::GPUDeviceId> devices;
        for (auto const& runtime : session.runtimes()) {
          devices.push_back(runtime->device());
        }
        bool const multi_node = session.multi_node_cluster() != nullptr;
        return PyPendingQuery{
          session.resources(),
          dbcompiler::compile_plan_async(
            *plan.node, session.catalog(), devices, session.compile_service(), multi_node)};
      });
    },
    "session"_a,
    "plan"_a,
    nb::call_guard<nb::gil_scoped_release>());
}
