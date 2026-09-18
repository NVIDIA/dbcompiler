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

#include "concrete_operator_blueprints.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/error.hpp>
#ifdef DBCOMPILER_ENABLE_PARQUET
#include <dbcompiler/operator/parquet_scan.hpp>
#endif

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace dbcompiler {

namespace {

/**
 * @brief Combines endpoint and input-storage dependencies without deduplicating them.
 *
 * `PhysicalPipelineBuilder` deduplicates the declarations when it adds them to a pipeline.
 */
[[nodiscard]] std::vector<PipelineId> merge_dependencies(std::vector<PipelineId> endpoint_ids,
                                                         std::vector<PipelineId> const& storage_ids)
{
  endpoint_ids.insert(endpoint_ids.end(), storage_ids.begin(), storage_ids.end());
  return endpoint_ids;
}

}  // namespace

TableScanBlueprint::TableScanBlueprint(std::string table_name,
                                       std::vector<SizeType> projection,
                                       std::vector<BufferMask> cached_buffers)
  : table_name_{std::move(table_name)}, projection_{std::move(projection)}
{
  if (cached_buffers.empty()) { return; }

  DBCOMPILER_EXPECTS(cached_buffers.size() == projection_.size(),
                     "TableScanBlueprint: cached buffers must parallel the projection");

  cached_buffer_policies_.resize(cached_buffers.size());
  std::uint8_t const supported_bits = static_cast<std::uint8_t>(all_buffers);
  for (SizeType column_idx = 0; column_idx < cached_buffers.size(); ++column_idx) {
    std::uint8_t const cached_bits = static_cast<std::uint8_t>(cached_buffers[column_idx]);
    DBCOMPILER_EXPECTS((cached_bits & static_cast<std::uint8_t>(~supported_bits)) == 0,
                       "TableScanBlueprint: cached buffer mask contains an unsupported buffer");

    for (std::size_t buffer_idx = 0; buffer_idx < column_buffer_kinds.size(); ++buffer_idx) {
      if ((cached_buffers[column_idx] & column_buffer_kinds[buffer_idx]) != 0) {
        // We start with the streaming. During plan lowering, cached-buffer provenance is tracked
        // and promoted when longer ownership is discovered
        cached_buffer_policies_[column_idx][buffer_idx] = CachedBufferReleaseClass::streaming;
      }
    }
  }
}

void TableScanBlueprint::promote_cached_buffers(SizeType column_idx,
                                                BufferMask buffers,
                                                CachedBufferReleaseClass release_class)
{
  DBCOMPILER_EXPECTS(column_idx < cached_buffer_policies_.size(),
                     "TableScanBlueprint: release classification named an uncached column");

  CachedBufferReleasePolicy& release_policy = cached_buffer_policies_[column_idx];
  std::uint8_t const requested_bits         = static_cast<std::uint8_t>(buffers);
  std::uint8_t found_bits                   = 0;
  for (std::size_t buffer_idx = 0; buffer_idx < column_buffer_kinds.size(); ++buffer_idx) {
    BufferMask const buffer = column_buffer_kinds[buffer_idx];
    if ((buffers & buffer) != 0 && release_policy[buffer_idx].has_value()) {
      found_bits |= static_cast<std::uint8_t>(buffer);
    }
  }

  DBCOMPILER_EXPECTS(found_bits == requested_bits,
                     "TableScanBlueprint: release classification named uncached buffers");

  for (std::size_t buffer_idx = 0; buffer_idx < column_buffer_kinds.size(); ++buffer_idx) {
    BufferMask const buffer = column_buffer_kinds[buffer_idx];
    if ((buffers & buffer) == 0) { continue; }

    std::optional<CachedBufferReleaseClass>& current_class = release_policy[buffer_idx];
    if (static_cast<std::uint8_t>(*current_class) < static_cast<std::uint8_t>(release_class)) {
      current_class = release_class;
    }
  }
}

std::unique_ptr<Operator> TableScanBlueprint::make_operator(RunContext const& context) const
{
  if (context.catalog->is_file_backed(table_name_)) {
#ifdef DBCOMPILER_ENABLE_PARQUET
    DBCOMPILER_EXPECTS(context.staging_mr.has_value(),
                       "TableScanBlueprint: file-backed tables require a pinned staging resource");
    return std::make_unique<ParquetScanOperator>(
      context.catalog, table_name_, projection_, *context.staging_mr);
#else
    throw NotImplementedError{
      "TableScanBlueprint: this build does not include the NVCOMP-parquet streaming scan; "
      "reconfigure with -DDBCOMPILER_ENABLE_PARQUET=ON"};
#endif
  }
  if (context.input_cache != nullptr && !cached_buffer_policies_.empty()) {
    return std::make_unique<CachedTableScanOperator>(context.catalog,
                                                     table_name_,
                                                     projection_,
                                                     cached_buffer_policies_,
                                                     context.input_cache,
                                                     context.escaping_cache_pins);
  }
  return std::make_unique<TableScanOperator>(context.catalog, table_name_, projection_);
}

ResultEmitterBlueprint::ResultEmitterBlueprint(PipelineId input_pipeline_id,
                                               ResultEmission emission,
                                               std::vector<PipelineId> input_storage_dependencies)
  : input_pipeline_id_{input_pipeline_id},
    emission_{emission},
    input_storage_dependencies_{std::move(input_storage_dependencies)}
{
}

std::unique_ptr<Operator> ResultEmitterBlueprint::make_operator(RunContext const& context) const
{
  DBCOMPILER_EXPECTS(input_pipeline_id_ < context.pipeline_endpoints.size(),
                     "ResultEmitterBlueprint: input pipeline has not executed yet");
  return std::make_unique<ResultEmitter>(context.pipeline_endpoints[input_pipeline_id_], emission_);
}

std::vector<PipelineId> ResultEmitterBlueprint::execution_dependencies() const
{ return merge_dependencies({input_pipeline_id_}, input_storage_dependencies_); }

ReusableMaterializeBlueprint::ReusableMaterializeBlueprint(
  SizeType num_columns,
  std::vector<SizeType> string_columns,
  std::vector<PipelineId> input_storage_dependencies)
  : num_columns_{num_columns},
    string_columns_{std::move(string_columns)},
    input_storage_dependencies_{std::move(input_storage_dependencies)}
{
}

bool ReusableMaterializeBlueprint::is_pipeline_sink() const { return true; }

bool ReusableMaterializeBlueprint::is_borrowable_result_sink() const { return true; }

std::vector<PipelineId> ReusableMaterializeBlueprint::execution_dependencies() const
{ return input_storage_dependencies_; }

std::unique_ptr<Operator> ReusableMaterializeBlueprint::make_operator(
  RunContext const& /* context */) const
{ return std::make_unique<ReusableMaterializeSinkOperator>(num_columns_, string_columns_); }

FilterBlueprint::FilterBlueprint(NvvmSource predicate_source,
                                 std::vector<PipelineId> input_storage_dependencies,
                                 SizeType tile_rows)
  : code_{std::make_unique<FilterCodeContainer>(std::move(predicate_source))},
    input_storage_dependencies_{std::move(input_storage_dependencies)},
    tile_rows_{tile_rows}
{
}

CodeContainer* FilterBlueprint::code_container() { return code_.get(); }

std::vector<PipelineId> FilterBlueprint::execution_dependencies() const
{ return input_storage_dependencies_; }

std::unique_ptr<Operator> FilterBlueprint::make_operator(RunContext const& /* context */) const
{ return std::make_unique<FilterOperator>(code_.get(), tile_rows_); }

MaterializeBlueprint::MaterializeBlueprint(std::vector<MaterializeRequest> materialize_requests,
                                           std::vector<PipelineId> input_storage_dependencies,
                                           std::vector<BufferRelocationRequest> relocation_requests)
  : materialize_requests_{std::move(materialize_requests)},
    relocation_requests_{std::move(relocation_requests)},
    input_storage_dependencies_{std::move(input_storage_dependencies)}
{
}

std::unique_ptr<Operator> MaterializeBlueprint::make_operator(RunContext const& /* context */) const
{ return std::make_unique<MaterializeOperator>(relocation_requests_, materialize_requests_); }

std::vector<PipelineId> MaterializeBlueprint::execution_dependencies() const
{ return input_storage_dependencies_; }

ProjectBlueprint::ProjectBlueprint(std::vector<SizeType> column_indices)
  : tile_rows_{project_default_tma_preload_tile_rows}
{
  output_columns_.reserve(column_indices.size());
  for (SizeType const column_idx : column_indices) {
    output_columns_.push_back(MovedInputColumn{column_idx});
  }
}

ProjectBlueprint::ProjectBlueprint(NvvmSource source,
                                   std::vector<ProjectColumn> output_columns,
                                   SizeType tile_rows)
  : output_columns_{std::move(output_columns)},
    code_{std::make_unique<ProjectCodeContainer>(std::move(source))},
    tile_rows_{tile_rows}
{
}

CodeContainer* ProjectBlueprint::code_container() { return code_.get(); }

std::unique_ptr<Operator> ProjectBlueprint::make_operator(RunContext const& /* context */) const
{ return std::make_unique<ProjectOperator>(code_.get(), output_columns_, tile_rows_); }

JoinBuildBlueprint::JoinBuildBlueprint(NvvmSource hasher_source,
                                       JoinBuildSide build_side,
                                       Layout layout,
                                       std::vector<SizeType> output_column_indices,
                                       std::vector<DataType> output_column_types,
                                       std::vector<PipelineId> input_storage_dependencies,
                                       bool append_null_output_row)
  : layout_{layout},
    output_column_indices_{std::move(output_column_indices)},
    output_column_types_{std::move(output_column_types)},
    input_storage_dependencies_{std::move(input_storage_dependencies)},
    append_null_output_row_{append_null_output_row},
    code_{std::make_unique<JoinBuildCodeContainer>(std::move(hasher_source), build_side)}
{
}

CodeContainer* JoinBuildBlueprint::code_container() { return code_.get(); }

bool JoinBuildBlueprint::is_pipeline_sink() const { return true; }

std::vector<PipelineId> JoinBuildBlueprint::execution_dependencies() const
{ return input_storage_dependencies_; }

std::unique_ptr<Operator> JoinBuildBlueprint::make_operator(RunContext const& /* context */) const
{
  if (layout_ == Layout::multi_chunk) {
    return std::make_unique<JoinBuildMultiChunkOperator>(
      code_.get(), output_column_indices_, output_column_types_, /*enable_bloom_filter=*/true);
  }
  return std::make_unique<JoinBuildConcatenateOperator>(code_.get(),
                                                        output_column_indices_,
                                                        output_column_types_,
                                                        /*enable_bloom_filter=*/true,
                                                        append_null_output_row_);
}

SemiJoinBuildRightProbeBlueprint::SemiJoinBuildRightProbeBlueprint(
  NvvmSource left_hasher_source,
  NvvmSource predicate_source,
  PipelineId build_pipeline_id,
  std::vector<PipelineId> input_storage_dependencies,
  SizeType tile_rows)
  : build_pipeline_id_{build_pipeline_id},
    input_storage_dependencies_{std::move(input_storage_dependencies)},
    code_{std::make_unique<SemiJoinBuildRightProbeCodeContainer>(std::move(left_hasher_source),
                                                                 std::move(predicate_source))},
    tile_rows_{tile_rows}
{
}

CodeContainer* SemiJoinBuildRightProbeBlueprint::code_container() { return code_.get(); }

std::vector<PipelineId> SemiJoinBuildRightProbeBlueprint::execution_dependencies() const
{ return merge_dependencies({build_pipeline_id_}, input_storage_dependencies_); }

std::unique_ptr<Operator> SemiJoinBuildRightProbeBlueprint::make_operator(
  RunContext const& context) const
{
  DBCOMPILER_EXPECTS(build_pipeline_id_ < context.pipeline_endpoints.size(),
                     "SemiJoinBuildRightProbeBlueprint: build pipeline has not executed yet");
  JoinBuildMultiChunkOperator const* const build =
    dynamic_cast<JoinBuildMultiChunkOperator*>(context.pipeline_endpoints[build_pipeline_id_]);
  DBCOMPILER_EXPECTS(build != nullptr,
                     "SemiJoinBuildRightProbeBlueprint: build endpoint has the wrong type");
  return std::make_unique<SemiJoinBuildRightProbeOperator>(code_.get(), build, tile_rows_);
}

SingletonBuildBlueprint::SingletonBuildBlueprint(std::vector<PipelineId> input_storage_dependencies)
  : input_storage_dependencies_{std::move(input_storage_dependencies)}
{
}

bool SingletonBuildBlueprint::is_pipeline_sink() const { return true; }

std::vector<PipelineId> SingletonBuildBlueprint::execution_dependencies() const
{ return input_storage_dependencies_; }

std::unique_ptr<Operator> SingletonBuildBlueprint::make_operator(
  RunContext const& /* context */) const
{ return std::make_unique<SingletonBuildOperator>(); }

SingletonJoinProbeBlueprint::SingletonJoinProbeBlueprint(
  NvvmSource predicate_source,
  PipelineId build_pipeline_id,
  std::vector<PipelineId> input_storage_dependencies,
  SizeType tile_rows)
  : build_pipeline_id_{build_pipeline_id},
    input_storage_dependencies_{std::move(input_storage_dependencies)},
    code_{std::make_unique<SingletonJoinProbeCodeContainer>(std::move(predicate_source))},
    tile_rows_{tile_rows}
{
}

CodeContainer* SingletonJoinProbeBlueprint::code_container() { return code_.get(); }

std::vector<PipelineId> SingletonJoinProbeBlueprint::execution_dependencies() const
{ return merge_dependencies({build_pipeline_id_}, input_storage_dependencies_); }

std::unique_ptr<Operator> SingletonJoinProbeBlueprint::make_operator(
  RunContext const& context) const
{
  DBCOMPILER_EXPECTS(build_pipeline_id_ < context.pipeline_endpoints.size(),
                     "SingletonJoinProbeBlueprint: build pipeline has not executed yet");
  SingletonBuildOperator const* const build =
    dynamic_cast<SingletonBuildOperator*>(context.pipeline_endpoints[build_pipeline_id_]);
  DBCOMPILER_EXPECTS(build != nullptr,
                     "SingletonJoinProbeBlueprint: build endpoint has the wrong type");
  return std::make_unique<SingletonJoinProbeOperator>(code_.get(), build, tile_rows_);
}

AntiJoinBuildRightProbeBlueprint::AntiJoinBuildRightProbeBlueprint(
  NvvmSource left_hasher_source,
  NvvmSource predicate_source,
  PipelineId build_pipeline_id,
  std::vector<PipelineId> input_storage_dependencies,
  SizeType tile_rows)
  : build_pipeline_id_{build_pipeline_id},
    input_storage_dependencies_{std::move(input_storage_dependencies)},
    code_{std::make_unique<AntiJoinBuildRightProbeCodeContainer>(std::move(left_hasher_source),
                                                                 std::move(predicate_source))},
    tile_rows_{tile_rows}
{
}

CodeContainer* AntiJoinBuildRightProbeBlueprint::code_container() { return code_.get(); }

std::vector<PipelineId> AntiJoinBuildRightProbeBlueprint::execution_dependencies() const
{ return merge_dependencies({build_pipeline_id_}, input_storage_dependencies_); }

std::unique_ptr<Operator> AntiJoinBuildRightProbeBlueprint::make_operator(
  RunContext const& context) const
{
  DBCOMPILER_EXPECTS(build_pipeline_id_ < context.pipeline_endpoints.size(),
                     "AntiJoinBuildRightProbeBlueprint: build pipeline has not executed yet");
  JoinBuildMultiChunkOperator const* const build =
    dynamic_cast<JoinBuildMultiChunkOperator*>(context.pipeline_endpoints[build_pipeline_id_]);
  DBCOMPILER_EXPECTS(build != nullptr,
                     "AntiJoinBuildRightProbeBlueprint: build endpoint has the wrong type");
  return std::make_unique<AntiJoinBuildRightProbeOperator>(code_.get(), build, tile_rows_);
}

SemiJoinBuildLeftProbeBlueprint::SemiJoinBuildLeftProbeBlueprint(
  NvvmSource right_hasher_source,
  NvvmSource predicate_source,
  PipelineId build_pipeline_id,
  std::vector<PipelineId> input_storage_dependencies,
  SizeType tile_rows)
  : build_pipeline_id_{build_pipeline_id},
    input_storage_dependencies_{std::move(input_storage_dependencies)},
    code_{std::make_unique<SemiJoinBuildLeftProbeCodeContainer>(std::move(right_hasher_source),
                                                                std::move(predicate_source))},
    tile_rows_{tile_rows}
{
}

CodeContainer* SemiJoinBuildLeftProbeBlueprint::code_container() { return code_.get(); }

bool SemiJoinBuildLeftProbeBlueprint::is_pipeline_sink() const { return true; }

std::vector<PipelineId> SemiJoinBuildLeftProbeBlueprint::execution_dependencies() const
{ return merge_dependencies({build_pipeline_id_}, input_storage_dependencies_); }

std::unique_ptr<Operator> SemiJoinBuildLeftProbeBlueprint::make_operator(
  RunContext const& context) const
{
  DBCOMPILER_EXPECTS(build_pipeline_id_ < context.pipeline_endpoints.size(),
                     "SemiJoinBuildLeftProbeBlueprint: build pipeline has not executed yet");
  JoinBuildMultiChunkOperator const* const build =
    dynamic_cast<JoinBuildMultiChunkOperator*>(context.pipeline_endpoints[build_pipeline_id_]);
  DBCOMPILER_EXPECTS(build != nullptr,
                     "SemiJoinBuildLeftProbeBlueprint: build endpoint has the wrong type");
  return std::make_unique<SemiJoinBuildLeftProbeOperator>(code_.get(), build, tile_rows_);
}

RleSemiJoinBuildLeftProbeBlueprint::RleSemiJoinBuildLeftProbeBlueprint(
  NvvmSource hash_source,
  NvvmSource residual_source,
  CodecKind run_values_codec,
  SizeType build_key_column_idx,
  SizeType probe_key_column_idx,
  PipelineId build_pipeline_id,
  std::vector<PipelineId> input_storage_dependencies)
  : build_key_column_idx_{build_key_column_idx},
    probe_key_column_idx_{probe_key_column_idx},
    build_pipeline_id_{build_pipeline_id},
    input_storage_dependencies_{std::move(input_storage_dependencies)},
    code_{std::make_unique<RleSemiJoinBuildLeftProbeCodeContainer>(
      std::move(hash_source), std::move(residual_source), run_values_codec)}
{
}

CodeContainer* RleSemiJoinBuildLeftProbeBlueprint::code_container() { return code_.get(); }

bool RleSemiJoinBuildLeftProbeBlueprint::is_pipeline_sink() const { return true; }

std::vector<PipelineId> RleSemiJoinBuildLeftProbeBlueprint::execution_dependencies() const
{ return merge_dependencies({build_pipeline_id_}, input_storage_dependencies_); }

std::unique_ptr<Operator> RleSemiJoinBuildLeftProbeBlueprint::make_operator(
  RunContext const& context) const
{
  DBCOMPILER_EXPECTS(build_pipeline_id_ < context.pipeline_endpoints.size(),
                     "RleSemiJoinBuildLeftProbeBlueprint: build pipeline has not executed yet");
  JoinBuildMultiChunkOperator const* const build =
    dynamic_cast<JoinBuildMultiChunkOperator*>(context.pipeline_endpoints[build_pipeline_id_]);
  DBCOMPILER_EXPECTS(build != nullptr,
                     "RleSemiJoinBuildLeftProbeBlueprint: build endpoint has the wrong type");
  return std::make_unique<RleSemiJoinBuildLeftProbeOperator>(
    code_.get(), build, build_key_column_idx_, probe_key_column_idx_);
}

SemiJoinBuildLeftEmitBlueprint::SemiJoinBuildLeftEmitBlueprint(PipelineId build_pipeline_id,
                                                               PipelineId probe_pipeline_id)
  : build_pipeline_id_{build_pipeline_id}, probe_pipeline_id_{probe_pipeline_id}
{
}

std::unique_ptr<Operator> SemiJoinBuildLeftEmitBlueprint::make_operator(
  RunContext const& context) const
{
  DBCOMPILER_EXPECTS(build_pipeline_id_ < context.pipeline_endpoints.size(),
                     "SemiJoinBuildLeftEmitBlueprint: build pipeline has not executed yet");
  DBCOMPILER_EXPECTS(probe_pipeline_id_ < context.pipeline_endpoints.size(),
                     "SemiJoinBuildLeftEmitBlueprint: probe pipeline has not executed yet");
  JoinBuildMultiChunkOperator const* const build =
    dynamic_cast<JoinBuildMultiChunkOperator*>(context.pipeline_endpoints[build_pipeline_id_]);
  MatchMaskSource const* const probe =
    dynamic_cast<MatchMaskSource*>(context.pipeline_endpoints[probe_pipeline_id_]);
  DBCOMPILER_EXPECTS(build != nullptr,
                     "SemiJoinBuildLeftEmitBlueprint: build endpoint has the wrong type");
  DBCOMPILER_EXPECTS(probe != nullptr,
                     "SemiJoinBuildLeftEmitBlueprint: probe endpoint has the wrong type");
  return std::make_unique<SemiJoinBuildLeftEmitOperator>(build, probe);
}

std::vector<PipelineId> SemiJoinBuildLeftEmitBlueprint::execution_dependencies() const
{ return {build_pipeline_id_, probe_pipeline_id_}; }

AntiJoinBuildLeftEmitBlueprint::AntiJoinBuildLeftEmitBlueprint(PipelineId build_pipeline_id,
                                                               PipelineId probe_pipeline_id)
  : build_pipeline_id_{build_pipeline_id}, probe_pipeline_id_{probe_pipeline_id}
{
}

std::unique_ptr<Operator> AntiJoinBuildLeftEmitBlueprint::make_operator(
  RunContext const& context) const
{
  DBCOMPILER_EXPECTS(build_pipeline_id_ < context.pipeline_endpoints.size(),
                     "AntiJoinBuildLeftEmitBlueprint: build pipeline has not executed yet");
  DBCOMPILER_EXPECTS(probe_pipeline_id_ < context.pipeline_endpoints.size(),
                     "AntiJoinBuildLeftEmitBlueprint: probe pipeline has not executed yet");
  JoinBuildMultiChunkOperator const* const build =
    dynamic_cast<JoinBuildMultiChunkOperator*>(context.pipeline_endpoints[build_pipeline_id_]);
  MatchMaskSource const* const probe =
    dynamic_cast<MatchMaskSource*>(context.pipeline_endpoints[probe_pipeline_id_]);
  DBCOMPILER_EXPECTS(build != nullptr,
                     "AntiJoinBuildLeftEmitBlueprint: build endpoint has the wrong type");
  DBCOMPILER_EXPECTS(probe != nullptr,
                     "AntiJoinBuildLeftEmitBlueprint: probe endpoint has the wrong type");
  return std::make_unique<AntiJoinBuildLeftEmitOperator>(build, probe);
}

std::vector<PipelineId> AntiJoinBuildLeftEmitBlueprint::execution_dependencies() const
{ return {build_pipeline_id_, probe_pipeline_id_}; }

InnerJoinProbeBlueprint::InnerJoinProbeBlueprint(NvvmSource left_hasher_source,
                                                 NvvmSource predicate_source,
                                                 PipelineId build_pipeline_id,
                                                 InnerJoinStrategy strategy,
                                                 std::vector<PipelineId> input_storage_dependencies,
                                                 SizeType tile_rows)
  : build_pipeline_id_{build_pipeline_id},
    strategy_{strategy},
    input_storage_dependencies_{std::move(input_storage_dependencies)},
    tile_rows_{tile_rows}
{
  if (strategy_ == InnerJoinStrategy::distinct_right_keys) {
    distinct_code_ = std::make_unique<DistinctKeyInnerJoinProbeCodeContainer>(
      std::move(left_hasher_source), std::move(predicate_source));
  } else {
    generic_code_ = std::make_unique<GenericInnerJoinProbeCodeContainer>(
      std::move(left_hasher_source), std::move(predicate_source));
  }
}

CodeContainer* InnerJoinProbeBlueprint::code_container()
{
  return distinct_code_ != nullptr ? static_cast<CodeContainer*>(distinct_code_.get())
                                   : static_cast<CodeContainer*>(generic_code_.get());
}

std::vector<PipelineId> InnerJoinProbeBlueprint::execution_dependencies() const
{ return merge_dependencies({build_pipeline_id_}, input_storage_dependencies_); }

std::unique_ptr<Operator> InnerJoinProbeBlueprint::make_operator(RunContext const& context) const
{
  DBCOMPILER_EXPECTS(build_pipeline_id_ < context.pipeline_endpoints.size(),
                     "InnerJoinProbeBlueprint: build pipeline has not executed yet");
  JoinBuildConcatenateOperator const* const build =
    dynamic_cast<JoinBuildConcatenateOperator*>(context.pipeline_endpoints[build_pipeline_id_]);
  DBCOMPILER_EXPECTS(build != nullptr,
                     "InnerJoinProbeBlueprint: build endpoint has the wrong type");
  if (strategy_ == InnerJoinStrategy::distinct_right_keys) {
    return std::make_unique<DistinctKeyInnerJoinProbeOperator>(
      distinct_code_.get(), build, tile_rows_);
  }
  return std::make_unique<GenericInnerJoinProbeOperator>(generic_code_.get(), build, tile_rows_);
}

OuterJoinProbeBlueprint::OuterJoinProbeBlueprint(NvvmSource probe_hasher_source,
                                                 NvvmSource predicate_source,
                                                 JoinBuildSide probe_side,
                                                 PipelineId build_pipeline_id,
                                                 bool preserve_probe,
                                                 OuterJoinStrategy strategy,
                                                 std::vector<DataType> probe_output_types,
                                                 std::vector<PipelineId> input_storage_dependencies,
                                                 SizeType tile_rows)
  : build_pipeline_id_{build_pipeline_id},
    preserve_probe_{preserve_probe},
    strategy_{strategy},
    probe_output_types_{std::move(probe_output_types)},
    input_storage_dependencies_{std::move(input_storage_dependencies)},
    code_{std::make_unique<OuterJoinProbeCodeContainer>(
      std::move(probe_hasher_source), std::move(predicate_source), probe_side)},
    tile_rows_{tile_rows}
{
}

CodeContainer* OuterJoinProbeBlueprint::code_container() { return code_.get(); }

std::vector<PipelineId> OuterJoinProbeBlueprint::execution_dependencies() const
{ return merge_dependencies({build_pipeline_id_}, input_storage_dependencies_); }

std::unique_ptr<Operator> OuterJoinProbeBlueprint::make_operator(RunContext const& context) const
{
  DBCOMPILER_EXPECTS(build_pipeline_id_ < context.pipeline_endpoints.size(),
                     "OuterJoinProbeBlueprint: build pipeline has not executed yet");
  JoinBuildConcatenateOperator const* const build =
    dynamic_cast<JoinBuildConcatenateOperator*>(context.pipeline_endpoints[build_pipeline_id_]);
  DBCOMPILER_EXPECTS(build != nullptr,
                     "OuterJoinProbeBlueprint: build endpoint has the wrong type");
  return std::make_unique<OuterJoinProbeOperator>(
    code_.get(), build, preserve_probe_, strategy_, probe_output_types_, tile_rows_);
}

OuterJoinBuildPreservedEmitBlueprint::OuterJoinBuildPreservedEmitBlueprint(
  PipelineId build_pipeline_id, PipelineId probe_pipeline_id)
  : build_pipeline_id_{build_pipeline_id}, probe_pipeline_id_{probe_pipeline_id}
{
}

std::vector<PipelineId> OuterJoinBuildPreservedEmitBlueprint::execution_dependencies() const
{ return {build_pipeline_id_, probe_pipeline_id_}; }

std::unique_ptr<Operator> OuterJoinBuildPreservedEmitBlueprint::make_operator(
  RunContext const& context) const
{
  DBCOMPILER_EXPECTS(build_pipeline_id_ < context.pipeline_endpoints.size(),
                     "OuterJoinBuildPreservedEmitBlueprint: build pipeline has not executed yet");
  DBCOMPILER_EXPECTS(probe_pipeline_id_ < context.pipeline_endpoints.size(),
                     "OuterJoinBuildPreservedEmitBlueprint: probe pipeline has not executed yet");
  JoinBuildConcatenateOperator const* const build =
    dynamic_cast<JoinBuildConcatenateOperator*>(context.pipeline_endpoints[build_pipeline_id_]);
  OuterJoinProbeOperator* const probe =
    dynamic_cast<OuterJoinProbeOperator*>(context.pipeline_endpoints[probe_pipeline_id_]);
  DBCOMPILER_EXPECTS(build != nullptr,
                     "OuterJoinBuildPreservedEmitBlueprint: build endpoint has the wrong type");
  DBCOMPILER_EXPECTS(probe != nullptr,
                     "OuterJoinBuildPreservedEmitBlueprint: probe endpoint has the wrong type");
  return std::make_unique<OuterJoinBuildPreservedEmitOperator>(build, probe);
}

GroupJoinBlueprint::GroupJoinBlueprint(NvvmSource probe_hasher_source,
                                       NvvmSource predicate_source,
                                       GroupJoinBitcode aggregate_bitcode,
                                       JoinBuildSide probe_side,
                                       PipelineId build_pipeline_id,
                                       std::vector<DataType> probe_column_types,
                                       std::vector<PipelineId> input_storage_dependencies,
                                       SizeType tile_rows)
  : build_pipeline_id_{build_pipeline_id},
    aggregate_state_size_{aggregate_bitcode.state_size},
    probe_column_types_{std::move(probe_column_types)},
    key_column_types_{std::move(aggregate_bitcode.key_column_types)},
    output_aggregate_column_types_{std::move(aggregate_bitcode.output_aggregate_column_types)},
    input_storage_dependencies_{std::move(input_storage_dependencies)},
    code_{std::make_unique<GroupJoinCodeContainer>(std::move(probe_hasher_source),
                                                   std::move(predicate_source),
                                                   std::move(aggregate_bitcode.init_source),
                                                   std::move(aggregate_bitcode.update_source),
                                                   std::move(aggregate_bitcode.extract_source),
                                                   probe_side)},
    tile_rows_{tile_rows}
{
}

CodeContainer* GroupJoinBlueprint::code_container() { return code_.get(); }

bool GroupJoinBlueprint::is_pipeline_sink() const { return true; }

bool GroupJoinBlueprint::is_result_sink() const { return true; }

std::vector<PipelineId> GroupJoinBlueprint::execution_dependencies() const
{ return merge_dependencies({build_pipeline_id_}, input_storage_dependencies_); }

std::unique_ptr<Operator> GroupJoinBlueprint::make_operator(RunContext const& context) const
{
  DBCOMPILER_EXPECTS(build_pipeline_id_ < context.pipeline_endpoints.size(),
                     "GroupJoinBlueprint: build pipeline has not executed yet");
  JoinBuildConcatenateOperator const* const build =
    dynamic_cast<JoinBuildConcatenateOperator*>(context.pipeline_endpoints[build_pipeline_id_]);
  DBCOMPILER_EXPECTS(build != nullptr, "GroupJoinBlueprint: build endpoint has the wrong type");
  return std::make_unique<GroupJoinOperator>(code_.get(),
                                             build,
                                             aggregate_state_size_,
                                             probe_column_types_,
                                             key_column_types_,
                                             output_aggregate_column_types_,
                                             tile_rows_);
}

PreaggregatedGroupJoinProbeBlueprint::PreaggregatedGroupJoinProbeBlueprint(
  PackedGroupbyKeyBitcode key_bitcode,
  PipelineId preaggregation_pipeline_id,
  std::vector<SizeType> key_column_indices,
  std::vector<PipelineId> input_storage_dependencies,
  SizeType tile_rows)
  : preaggregation_pipeline_id_{preaggregation_pipeline_id},
    key_column_indices_{std::move(key_column_indices)},
    key_column_types_{std::move(key_bitcode.key_column_types)},
    input_storage_dependencies_{std::move(input_storage_dependencies)},
    code_{std::make_unique<PreaggregatedGroupJoinProbeCodeContainer>(
      std::move(key_bitcode.hasher_source), std::move(key_bitcode.row_pack_source))},
    tile_rows_{tile_rows}
{
}

CodeContainer* PreaggregatedGroupJoinProbeBlueprint::code_container() { return code_.get(); }

std::vector<PipelineId> PreaggregatedGroupJoinProbeBlueprint::execution_dependencies() const
{ return merge_dependencies({preaggregation_pipeline_id_}, input_storage_dependencies_); }

std::unique_ptr<Operator> PreaggregatedGroupJoinProbeBlueprint::make_operator(
  RunContext const& context) const
{
  DBCOMPILER_EXPECTS(preaggregation_pipeline_id_ < context.pipeline_endpoints.size(),
                     "PreaggregatedGroupJoinProbeBlueprint: preaggregation pipeline has not "
                     "executed yet");
  GlobalGroupbyRetainedOperator const* const preaggregation =
    dynamic_cast<GlobalGroupbyRetainedOperator const*>(
      context.pipeline_endpoints[preaggregation_pipeline_id_]);
  DBCOMPILER_EXPECTS(
    preaggregation != nullptr,
    "PreaggregatedGroupJoinProbeBlueprint: preaggregation endpoint is not retained");
  return std::make_unique<PreaggregatedGroupJoinProbeOperator>(
    code_.get(), preaggregation, key_column_indices_, key_column_types_, tile_rows_);
}

RleDistinctKeyInnerJoinProbeBlueprint::RleDistinctKeyInnerJoinProbeBlueprint(
  NvvmSource hash_source,
  NvvmSource residual_source,
  CodecKind run_values_codec,
  SizeType build_key_column_idx,
  SizeType probe_key_column_idx,
  bool has_residual,
  PipelineId build_pipeline_id,
  std::vector<PipelineId> input_storage_dependencies)
  : build_key_column_idx_{build_key_column_idx},
    probe_key_column_idx_{probe_key_column_idx},
    has_residual_{has_residual},
    build_pipeline_id_{build_pipeline_id},
    input_storage_dependencies_{std::move(input_storage_dependencies)},
    code_{std::make_unique<RleDistinctKeyInnerJoinProbeCodeContainer>(
      std::move(hash_source), std::move(residual_source), run_values_codec)}
{
}

CodeContainer* RleDistinctKeyInnerJoinProbeBlueprint::code_container() { return code_.get(); }

std::vector<PipelineId> RleDistinctKeyInnerJoinProbeBlueprint::execution_dependencies() const
{ return merge_dependencies({build_pipeline_id_}, input_storage_dependencies_); }

std::unique_ptr<Operator> RleDistinctKeyInnerJoinProbeBlueprint::make_operator(
  RunContext const& context) const
{
  DBCOMPILER_EXPECTS(build_pipeline_id_ < context.pipeline_endpoints.size(),
                     "RleDistinctKeyInnerJoinProbeBlueprint: build pipeline has not executed yet");
  JoinBuildConcatenateOperator const* const build =
    dynamic_cast<JoinBuildConcatenateOperator*>(context.pipeline_endpoints[build_pipeline_id_]);
  DBCOMPILER_EXPECTS(build != nullptr,
                     "RleDistinctKeyInnerJoinProbeBlueprint: build endpoint has the wrong type");
  return std::make_unique<RleDistinctKeyInnerJoinProbeOperator>(
    code_.get(), build, build_key_column_idx_, probe_key_column_idx_, has_residual_);
}

LocalGroupbyBlueprint::LocalGroupbyBlueprint(LocalGroupbyBitcode bitcode,
                                             bool use_preagg,
                                             bool use_dict_preagg,
                                             std::vector<PipelineId> input_storage_dependencies,
                                             SizeType tile_rows)
  : state_size_{bitcode.state_size},
    key_input_column_indices_{std::move(bitcode.key_input_column_indices)},
    key_column_types_{std::move(bitcode.key_column_types)},
    partial_column_types_{std::move(bitcode.partial_column_types)},
    input_storage_dependencies_{std::move(input_storage_dependencies)},
    tile_rows_{tile_rows}
{
  if (bitcode.has_filter) {
    code_ = std::make_unique<LocalGroupbyCodeContainer>(std::move(bitcode.hasher_source),
                                                        std::move(bitcode.comparator_source),
                                                        std::move(bitcode.init_source),
                                                        std::move(bitcode.update_source),
                                                        std::move(bitcode.extract_source),
                                                        std::move(bitcode.filter_source),
                                                        use_preagg,
                                                        use_dict_preagg);
  } else {
    code_ = std::make_unique<LocalGroupbyCodeContainer>(std::move(bitcode.hasher_source),
                                                        std::move(bitcode.comparator_source),
                                                        std::move(bitcode.init_source),
                                                        std::move(bitcode.update_source),
                                                        std::move(bitcode.extract_source),
                                                        use_preagg,
                                                        use_dict_preagg);
  }
}

CodeContainer* LocalGroupbyBlueprint::code_container() { return code_.get(); }

std::vector<PipelineId> LocalGroupbyBlueprint::execution_dependencies() const
{ return input_storage_dependencies_; }

std::unique_ptr<Operator> LocalGroupbyBlueprint::make_operator(
  RunContext const& /* context */) const
{
  return std::make_unique<LocalGroupbyOperator>(code_.get(),
                                                state_size_,
                                                key_input_column_indices_,
                                                key_column_types_,
                                                partial_column_types_,
                                                tile_rows_);
}

GlobalGroupbyBlueprint::GlobalGroupbyBlueprint(GlobalGroupbyBitcode bitcode,
                                               std::vector<PipelineId> input_storage_dependencies,
                                               SizeType cardinality_upper_bound,
                                               SizeType tile_rows,
                                               GlobalGroupbyOutputMode output_mode)
  : state_size_{bitcode.state_size},
    key_input_column_indices_{std::move(bitcode.key_input_column_indices)},
    key_column_types_{std::move(bitcode.key_column_types)},
    final_column_types_{std::move(bitcode.final_column_types)},
    input_storage_dependencies_{std::move(input_storage_dependencies)},
    cardinality_upper_bound_{cardinality_upper_bound},
    tile_rows_{tile_rows},
    output_mode_{output_mode}
{
  if (bitcode.has_row_pack) {
    code_ = std::make_unique<GlobalGroupbyCodeContainer>(std::move(bitcode.hasher_source),
                                                         std::move(bitcode.comparator_source),
                                                         std::move(bitcode.row_pack_source),
                                                         std::move(bitcode.row_unpack_source),
                                                         std::move(bitcode.init_source),
                                                         std::move(bitcode.update_source),
                                                         std::move(bitcode.extract_source),
                                                         output_mode_);
  } else {
    code_ = std::make_unique<GlobalGroupbyCodeContainer>(std::move(bitcode.hasher_source),
                                                         std::move(bitcode.comparator_source),
                                                         std::move(bitcode.init_source),
                                                         std::move(bitcode.update_source),
                                                         std::move(bitcode.extract_source),
                                                         output_mode_);
  }
}

CodeContainer* GlobalGroupbyBlueprint::code_container() { return code_.get(); }

bool GlobalGroupbyBlueprint::is_pipeline_sink() const { return true; }

bool GlobalGroupbyBlueprint::is_result_sink() const
{ return output_mode_ == GlobalGroupbyOutputMode::materialize; }

std::vector<PipelineId> GlobalGroupbyBlueprint::execution_dependencies() const
{ return input_storage_dependencies_; }

std::unique_ptr<Operator> GlobalGroupbyBlueprint::make_operator(
  RunContext const& /* context */) const
{
  if (output_mode_ == GlobalGroupbyOutputMode::materialize) {
    return std::make_unique<GlobalGroupbyResultOperator>(code_.get(),
                                                         state_size_,
                                                         key_input_column_indices_,
                                                         key_column_types_,
                                                         final_column_types_,
                                                         cardinality_upper_bound_,
                                                         tile_rows_);
  }
  return std::make_unique<GlobalGroupbyRetainedOperator>(code_.get(),
                                                         state_size_,
                                                         key_input_column_indices_,
                                                         key_column_types_,
                                                         final_column_types_,
                                                         cardinality_upper_bound_,
                                                         tile_rows_);
}

ReduceBlueprint::ReduceBlueprint(ReduceBitcode bitcode,
                                 std::vector<PipelineId> input_storage_dependencies,
                                 SizeType tile_rows)
  : state_size_{bitcode.state_size},
    output_column_types_{std::move(bitcode.output_column_types)},
    input_storage_dependencies_{std::move(input_storage_dependencies)},
    tile_rows_{tile_rows}
{
  if (bitcode.filter_source.bitcode.empty()) {
    code_ = std::make_unique<ReduceCodeContainer>(std::move(bitcode.aggregate_source));
  } else {
    code_ = std::make_unique<ReduceCodeContainer>(std::move(bitcode.aggregate_source),
                                                  std::move(bitcode.filter_source));
  }
}

CodeContainer* ReduceBlueprint::code_container() { return code_.get(); }

bool ReduceBlueprint::is_pipeline_sink() const { return true; }

bool ReduceBlueprint::is_result_sink() const { return true; }

std::vector<PipelineId> ReduceBlueprint::execution_dependencies() const
{ return input_storage_dependencies_; }

std::unique_ptr<Operator> ReduceBlueprint::make_operator(RunContext const& context) const
{
  return std::make_unique<ReduceOperator>(
    code_.get(), state_size_, output_column_types_, context.stream, context.mr, tile_rows_);
}

PrecompiledGlobalSortBlueprint::PrecompiledGlobalSortBlueprint(
  std::vector<SortKey> keys, std::vector<PipelineId> input_storage_dependencies)
  : keys_{std::move(keys)}, input_storage_dependencies_{std::move(input_storage_dependencies)}
{
}

bool PrecompiledGlobalSortBlueprint::is_pipeline_sink() const { return true; }

bool PrecompiledGlobalSortBlueprint::is_result_sink() const { return true; }

std::vector<PipelineId> PrecompiledGlobalSortBlueprint::execution_dependencies() const
{ return input_storage_dependencies_; }

std::unique_ptr<Operator> PrecompiledGlobalSortBlueprint::make_operator(
  RunContext const& /* context */) const
{ return std::make_unique<PrecompiledGlobalSortOperator>(keys_); }

}  // namespace dbcompiler
