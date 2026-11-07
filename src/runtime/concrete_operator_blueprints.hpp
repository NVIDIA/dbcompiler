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

#pragma once

#include "operator_blueprint.hpp"

#include <dbcompiler/llvm/group_join.hpp>
#include <dbcompiler/llvm/groupby.hpp>
#include <dbcompiler/llvm/reduce.hpp>
#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/operator/anti_join.hpp>
#include <dbcompiler/operator/cached_table_scan.hpp>
#include <dbcompiler/operator/filter.hpp>
#include <dbcompiler/operator/global_groupby.hpp>
#include <dbcompiler/operator/group_join.hpp>
#include <dbcompiler/operator/inner_join.hpp>
#include <dbcompiler/operator/join_build.hpp>
#include <dbcompiler/operator/local_groupby.hpp>
#include <dbcompiler/operator/materialize.hpp>
#include <dbcompiler/operator/outer_join.hpp>
#include <dbcompiler/operator/preaggregated_group_join.hpp>
#include <dbcompiler/operator/project.hpp>
#include <dbcompiler/operator/reduce.hpp>
#include <dbcompiler/operator/result_emitter.hpp>
#include <dbcompiler/operator/reusable_materialize.hpp>
#include <dbcompiler/operator/rle_inner_join.hpp>
#include <dbcompiler/operator/rle_run_aggregate.hpp>
#include <dbcompiler/operator/rle_semi_join.hpp>
#include <dbcompiler/operator/semi_join.hpp>
#include <dbcompiler/operator/singleton_join.hpp>
#include <dbcompiler/operator/sort.hpp>
#include <dbcompiler/operator/table_scan.hpp>
#include <dbcompiler/plan/join.hpp>
#include <dbcompiler/plan/string_id_mapping.hpp>

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace dbcompiler {

/**
 * @brief Reads a table's columns from in-memory catalog and feeds them into the pipeline.
 */
class TableScanBlueprint : public OperatorBlueprint {
 public:
  /**
   * @brief Constructs a blueprint for scanning a catalog table.
   *
   * `cached_buffers` is empty when caching is disabled. Otherwise, it contains one buffer mask for
   * each output position in `projection`. A zero mask leaves that column uncached.
   *
   * @param[in] table_name     Name of the table to scan.
   * @param[in] projection     Catalog column indices to emit, in output order.
   * @param[in] cached_buffers Buffers to request from the device cache for each output column.
   */
  TableScanBlueprint(std::string table_name,
                     std::vector<SizeType> projection,
                     std::vector<BufferMask> cached_buffers = {});

  /// Returns the catalog table read by this logical scan.
  [[nodiscard]] std::string const& table_name() const { return table_name_; }

  /**
   * @brief Extends selected cached-buffer lifetimes to at least `release_class`.
   *
   * Buffers that already have a longer lifetime remain unchanged.
   *
   * @param[in] column_idx    Output position in `projection`.
   * @param[in] buffers       Cached buffers whose lifetimes to extend.
   * @param[in] release_class Minimum required lifetime for the selected buffers.
   *
   * @throw LogicError if `buffers` includes a buffer not cached for `column_idx`.
   */
  void promote_cached_buffers(SizeType column_idx,
                              BufferMask buffers,
                              CachedBufferReleaseClass release_class);

  [[nodiscard]] std::unique_ptr<Operator> make_operator(RunContext const& context) const override;
  void add_to_fingerprint(Fingerprint& fingerprint) const override;

 private:
  std::string table_name_;
  std::vector<SizeType> projection_;
  std::vector<CachedBufferReleasePolicy> cached_buffer_policies_;
};

/**
 * @brief Starts a continuation pipeline from a completed result sink.
 *
 * Transfer mode moves a table out of the input endpoint; its storage dependencies name any earlier
 * endpoints whose buffers that table still references. Borrow mode emits views owned by the input
 * endpoint itself. In both modes, the source keeps every required endpoint alive until the
 * continuation pipeline completes.
 */
class ResultEmitterBlueprint : public OperatorBlueprint {
 public:
  ResultEmitterBlueprint(PipelineId input_pipeline_id,
                         ResultEmission emission,
                         std::vector<PipelineId> input_storage_dependencies);

  [[nodiscard]] std::unique_ptr<Operator> make_operator(RunContext const& context) const override;
  [[nodiscard]] std::vector<PipelineId> execution_dependencies() const override;
  void add_to_fingerprint(Fingerprint& fingerprint) const override;

 private:
  PipelineId input_pipeline_id_;
  ResultEmission emission_;
  std::vector<PipelineId> input_storage_dependencies_;
};

/**
 * @brief Builds a sink that preserves reusable materialized chunks for one execution.
 */
class ReusableMaterializeBlueprint : public OperatorBlueprint {
 public:
  ReusableMaterializeBlueprint(SizeType num_columns,
                               std::vector<SizeType> string_columns,
                               std::vector<PipelineId> input_storage_dependencies);

  [[nodiscard]] bool is_pipeline_sink() const override;
  [[nodiscard]] bool is_borrowable_result_sink() const override;
  [[nodiscard]] std::vector<PipelineId> execution_dependencies() const override;
  [[nodiscard]] std::unique_ptr<Operator> make_operator(RunContext const& context) const override;
  void add_to_fingerprint(Fingerprint& fingerprint) const override;

 private:
  SizeType num_columns_;
  std::vector<SizeType> string_columns_;
  std::vector<PipelineId> input_storage_dependencies_;
};

class FilterBlueprint : public OperatorBlueprint {
 public:
  FilterBlueprint(NvvmSource predicate_source,
                  std::vector<PipelineId> input_storage_dependencies,
                  SizeType tile_rows);

  [[nodiscard]] CodeContainer* code_container() override;
  [[nodiscard]] InputRetention input_retention(SizeType /*input_column_idx*/) const override
  { return InputRetention::none; }
  [[nodiscard]] std::vector<PipelineId> execution_dependencies() const override;
  [[nodiscard]] std::unique_ptr<Operator> make_operator(RunContext const& context) const override;
  void add_to_fingerprint(Fingerprint& fingerprint) const override;

 private:
  std::unique_ptr<FilterCodeContainer> code_;
  std::vector<PipelineId> input_storage_dependencies_;
  SizeType tile_rows_;
};

class MaterializeBlueprint : public OperatorBlueprint {
 public:
  MaterializeBlueprint(std::vector<MaterializeRequest> materialize_requests,
                       std::vector<PipelineId> input_storage_dependencies,
                       std::vector<BufferRelocationRequest> relocation_requests = {});

  [[nodiscard]] std::unique_ptr<Operator> make_operator(RunContext const& context) const override;
  [[nodiscard]] InputRetention input_retention(SizeType /*input_column_idx*/) const override
  { return InputRetention::none; }
  [[nodiscard]] std::vector<PipelineId> execution_dependencies() const override;
  void add_to_fingerprint(Fingerprint& fingerprint) const override;

 private:
  std::vector<MaterializeRequest> materialize_requests_;
  std::vector<BufferRelocationRequest> relocation_requests_;
  std::vector<PipelineId> input_storage_dependencies_;
};

class StringIdMappingBlueprint : public OperatorBlueprint {
 public:
  StringIdMappingBlueprint(std::vector<StringIdMappingColumn> columns,
                           bool to_string,
                           std::vector<Column const*> dictionaries)
    : columns_{std::move(columns)}, to_string_{to_string}, dictionaries_{std::move(dictionaries)}
  {
  }
  [[nodiscard]] InputRetention input_retention(SizeType /*input_column_idx*/) const override
  { return InputRetention::none; }
  std::unique_ptr<Operator> make_operator(RunContext const& context) const override;
  void add_to_fingerprint(Fingerprint& fingerprint) const override;
  [[nodiscard]] std::vector<StringIdMappingColumn> const& columns() const { return columns_; }

 private:
  std::vector<StringIdMappingColumn> columns_;
  bool to_string_;
  std::vector<Column const*> dictionaries_;
};

class ProjectBlueprint : public OperatorBlueprint {
 public:
  explicit ProjectBlueprint(std::vector<SizeType> column_indices);
  ProjectBlueprint(NvvmSource source,
                   std::vector<ProjectColumn> output_columns,
                   SizeType tile_rows);

  [[nodiscard]] CodeContainer* code_container() override;
  [[nodiscard]] InputRetention input_retention(SizeType /*input_column_idx*/) const override
  { return InputRetention::none; }
  [[nodiscard]] std::unique_ptr<Operator> make_operator(RunContext const& context) const override;
  void add_to_fingerprint(Fingerprint& fingerprint) const override;

 private:
  std::vector<ProjectColumn> output_columns_;
  std::unique_ptr<ProjectCodeContainer> code_;
  SizeType tile_rows_;
};

class JoinBuildBlueprint : public OperatorBlueprint {
 public:
  enum class Layout { multi_chunk, concatenate };

  JoinBuildBlueprint(NvvmSource hasher_source,
                     Layout layout,
                     std::vector<SizeType> output_column_indices,
                     std::vector<DataType> output_column_types,
                     std::vector<PipelineId> input_storage_dependencies,
                     bool append_null_output_row = false);

  [[nodiscard]] CodeContainer* code_container() override;
  [[nodiscard]] bool is_pipeline_sink() const override;
  [[nodiscard]] std::vector<PipelineId> execution_dependencies() const override;
  [[nodiscard]] std::unique_ptr<Operator> make_operator(RunContext const& context) const override;
  void add_to_fingerprint(Fingerprint& fingerprint) const override;

 private:
  Layout layout_;
  std::vector<SizeType> output_column_indices_;
  std::vector<DataType> output_column_types_;
  std::vector<PipelineId> input_storage_dependencies_;
  bool append_null_output_row_;
  std::unique_ptr<JoinBuildCodeContainer> code_;
};

/**
 * @brief Builds the sink that holds a singleton join's one right row.
 *
 * The sink runs no generated code, so the blueprint has no code container.
 */
class SingletonBuildBlueprint : public OperatorBlueprint {
 public:
  explicit SingletonBuildBlueprint(std::vector<PipelineId> input_storage_dependencies);

  [[nodiscard]] bool is_pipeline_sink() const override;
  [[nodiscard]] std::vector<PipelineId> execution_dependencies() const override;
  [[nodiscard]] std::unique_ptr<Operator> make_operator(RunContext const& context) const override;
  void add_to_fingerprint(Fingerprint& fingerprint) const override;

 private:
  std::vector<PipelineId> input_storage_dependencies_;
};

/**
 * @brief Builds the singleton join probe, which keeps left rows whose predicate returns true.
 */
class SingletonJoinProbeBlueprint : public OperatorBlueprint {
 public:
  SingletonJoinProbeBlueprint(NvvmSource predicate_source,
                              PipelineId build_pipeline_id,
                              std::vector<PipelineId> input_storage_dependencies,
                              SizeType tile_rows);

  [[nodiscard]] CodeContainer* code_container() override;
  [[nodiscard]] InputRetention input_retention(SizeType /*input_column_idx*/) const override
  { return InputRetention::none; }
  [[nodiscard]] std::vector<PipelineId> execution_dependencies() const override;
  [[nodiscard]] std::unique_ptr<Operator> make_operator(RunContext const& context) const override;
  void add_to_fingerprint(Fingerprint& fingerprint) const override;

 private:
  PipelineId build_pipeline_id_;
  std::vector<PipelineId> input_storage_dependencies_;
  std::unique_ptr<SingletonJoinProbeCodeContainer> code_;
  SizeType tile_rows_;
};

class SemiJoinBuildRightProbeBlueprint : public OperatorBlueprint {
 public:
  SemiJoinBuildRightProbeBlueprint(NvvmSource probe_hasher_source,
                                   NvvmSource predicate_source,
                                   PipelineId build_pipeline_id,
                                   std::vector<PipelineId> input_storage_dependencies,
                                   SizeType tile_rows);

  [[nodiscard]] CodeContainer* code_container() override;
  [[nodiscard]] InputRetention input_retention(SizeType /*input_column_idx*/) const override
  { return InputRetention::none; }
  [[nodiscard]] std::vector<PipelineId> execution_dependencies() const override;
  [[nodiscard]] std::unique_ptr<Operator> make_operator(RunContext const& context) const override;
  void add_to_fingerprint(Fingerprint& fingerprint) const override;

 private:
  PipelineId build_pipeline_id_;
  std::vector<PipelineId> input_storage_dependencies_;
  std::unique_ptr<SemiJoinBuildRightProbeCodeContainer> code_;
  SizeType tile_rows_;
};

class AntiJoinBuildRightProbeBlueprint : public OperatorBlueprint {
 public:
  AntiJoinBuildRightProbeBlueprint(NvvmSource probe_hasher_source,
                                   NvvmSource predicate_source,
                                   PipelineId build_pipeline_id,
                                   std::vector<PipelineId> input_storage_dependencies,
                                   SizeType tile_rows);

  [[nodiscard]] CodeContainer* code_container() override;
  [[nodiscard]] InputRetention input_retention(SizeType /*input_column_idx*/) const override
  { return InputRetention::none; }
  [[nodiscard]] std::vector<PipelineId> execution_dependencies() const override;
  [[nodiscard]] std::unique_ptr<Operator> make_operator(RunContext const& context) const override;
  void add_to_fingerprint(Fingerprint& fingerprint) const override;

 private:
  PipelineId build_pipeline_id_;
  std::vector<PipelineId> input_storage_dependencies_;
  std::unique_ptr<AntiJoinBuildRightProbeCodeContainer> code_;
  SizeType tile_rows_;
};

class SemiJoinBuildLeftProbeBlueprint : public OperatorBlueprint {
 public:
  SemiJoinBuildLeftProbeBlueprint(NvvmSource probe_hasher_source,
                                  NvvmSource predicate_source,
                                  PipelineId build_pipeline_id,
                                  std::vector<PipelineId> input_storage_dependencies,
                                  SizeType tile_rows);

  [[nodiscard]] CodeContainer* code_container() override;
  [[nodiscard]] InputRetention input_retention(SizeType /*input_column_idx*/) const override
  { return InputRetention::none; }
  [[nodiscard]] bool is_pipeline_sink() const override;
  [[nodiscard]] std::vector<PipelineId> execution_dependencies() const override;
  [[nodiscard]] std::unique_ptr<Operator> make_operator(RunContext const& context) const override;
  void add_to_fingerprint(Fingerprint& fingerprint) const override;

 private:
  PipelineId build_pipeline_id_;
  std::vector<PipelineId> input_storage_dependencies_;
  std::unique_ptr<SemiJoinBuildLeftProbeCodeContainer> code_;
  SizeType tile_rows_;
};

// Run-oriented replacement for `SemiJoinBuildLeftProbeBlueprint`, shared by semi and anti joins
// because both only mark the build-side match mask. It provides the same `MatchMaskSource`
// interface as the row-oriented probe, so mask exchange and local emit can use either probe.
class RleSemiJoinBuildLeftProbeBlueprint : public OperatorBlueprint {
 public:
  /**
   * @param[in] hash_source           Bitcode defining `rle_probe_hash`.
   * @param[in] residual_source       Bitcode defining `rle_probe_residual`.
   * @param[in] run_values_codec      Encoding of the probe key's run values, which selects the
   *                                  kernel.
   * @param[in] build_key_column_idx  Index of the join key in the build input.
   * @param[in] probe_key_column_idx  Index of the RLE join key in the probe input.
   */
  RleSemiJoinBuildLeftProbeBlueprint(NvvmSource hash_source,
                                     NvvmSource residual_source,
                                     CodecKind run_values_codec,
                                     SizeType build_key_column_idx,
                                     SizeType probe_key_column_idx,
                                     PipelineId build_pipeline_id,
                                     std::vector<PipelineId> input_storage_dependencies);

  [[nodiscard]] CodeContainer* code_container() override;
  [[nodiscard]] InputRetention input_retention(SizeType /*input_column_idx*/) const override
  { return InputRetention::none; }
  [[nodiscard]] bool is_pipeline_sink() const override;
  [[nodiscard]] std::vector<PipelineId> execution_dependencies() const override;
  [[nodiscard]] std::unique_ptr<Operator> make_operator(RunContext const& context) const override;
  void add_to_fingerprint(Fingerprint& fingerprint) const override;

 private:
  SizeType build_key_column_idx_;
  SizeType probe_key_column_idx_;
  PipelineId build_pipeline_id_;
  std::vector<PipelineId> input_storage_dependencies_;
  std::unique_ptr<RleSemiJoinBuildLeftProbeCodeContainer> code_;
};

class SemiJoinMatchMaskSourceBlueprint : public OperatorBlueprint {
 public:
  SemiJoinMatchMaskSourceBlueprint(PipelineId build, PipelineId probe)
    : build_{build}, probe_{probe}
  {
  }
  std::vector<PipelineId> execution_dependencies() const override { return {build_, probe_}; }
  std::unique_ptr<Operator> make_operator(RunContext const& context) const override;
  void add_to_fingerprint(Fingerprint& fingerprint) const override;

 private:
  PipelineId build_;
  PipelineId probe_;
};

class SemiJoinBuildLeftEmitBlueprint : public OperatorBlueprint {
 public:
  SemiJoinBuildLeftEmitBlueprint(PipelineId build_pipeline_id,
                                 PipelineId probe_pipeline_id,
                                 std::optional<PipelineId> mask_exchange = std::nullopt);

  [[nodiscard]] std::unique_ptr<Operator> make_operator(RunContext const& context) const override;
  [[nodiscard]] std::vector<PipelineId> execution_dependencies() const override;
  [[nodiscard]] std::vector<PipelineId> exchange_dependencies() const override;
  void add_to_fingerprint(Fingerprint& fingerprint) const override;

 private:
  PipelineId build_pipeline_id_;
  PipelineId probe_pipeline_id_;
  std::optional<PipelineId> mask_exchange_;
};

class AntiJoinBuildLeftEmitBlueprint : public OperatorBlueprint {
 public:
  AntiJoinBuildLeftEmitBlueprint(PipelineId build_pipeline_id,
                                 PipelineId probe_pipeline_id,
                                 std::optional<PipelineId> mask_exchange = std::nullopt);

  [[nodiscard]] std::unique_ptr<Operator> make_operator(RunContext const& context) const override;
  [[nodiscard]] std::vector<PipelineId> execution_dependencies() const override;
  [[nodiscard]] std::vector<PipelineId> exchange_dependencies() const override;
  void add_to_fingerprint(Fingerprint& fingerprint) const override;

 private:
  PipelineId build_pipeline_id_;
  PipelineId probe_pipeline_id_;
  std::optional<PipelineId> mask_exchange_;
};

class InnerJoinProbeBlueprint : public OperatorBlueprint {
 public:
  InnerJoinProbeBlueprint(NvvmSource probe_hasher_source,
                          NvvmSource predicate_source,
                          PipelineId build_pipeline_id,
                          InnerJoinStrategy strategy,
                          std::vector<PipelineId> input_storage_dependencies,
                          SizeType tile_rows);

  [[nodiscard]] CodeContainer* code_container() override;
  [[nodiscard]] InputRetention input_retention(SizeType /*input_column_idx*/) const override
  { return InputRetention::none; }
  [[nodiscard]] std::vector<PipelineId> execution_dependencies() const override;
  [[nodiscard]] std::unique_ptr<Operator> make_operator(RunContext const& context) const override;
  void add_to_fingerprint(Fingerprint& fingerprint) const override;

 private:
  PipelineId build_pipeline_id_;
  InnerJoinStrategy strategy_;
  std::vector<PipelineId> input_storage_dependencies_;
  std::unique_ptr<DistinctKeyInnerJoinProbeCodeContainer> distinct_code_;
  std::unique_ptr<GenericInnerJoinProbeCodeContainer> generic_code_;
  SizeType tile_rows_;
};

/**
 * @brief Builds an outer-join probe for either logical probe side and probe strategy.
 */
class OuterJoinProbeBlueprint : public OperatorBlueprint {
 public:
  OuterJoinProbeBlueprint(NvvmSource probe_hasher_source,
                          NvvmSource predicate_source,
                          PipelineId build_pipeline_id,
                          bool preserve_probe,
                          OuterJoinStrategy strategy,
                          std::vector<DataType> probe_output_types,
                          std::vector<PipelineId> input_storage_dependencies,
                          SizeType tile_rows);

  [[nodiscard]] CodeContainer* code_container() override;
  [[nodiscard]] InputRetention input_retention(SizeType /*input_column_idx*/) const override
  { return InputRetention::none; }
  [[nodiscard]] std::vector<PipelineId> execution_dependencies() const override;
  [[nodiscard]] std::unique_ptr<Operator> make_operator(RunContext const& context) const override;
  void add_to_fingerprint(Fingerprint& fingerprint) const override;

 private:
  PipelineId build_pipeline_id_;
  bool preserve_probe_;
  OuterJoinStrategy strategy_;
  std::vector<DataType> probe_output_types_;
  std::vector<PipelineId> input_storage_dependencies_;
  std::unique_ptr<OuterJoinProbeCodeContainer> code_;
  SizeType tile_rows_;
};

/**
 * @brief The distinct-key inner join probe for a whole-column RLE probe key.
 *
 * Lowering picks this over `InnerJoinProbeBlueprint` when the probe key's encoding lets the runs be
 * read directly. The join semantics and output schema are identical; only the probe's traversal
 * differs.
 */
class RleDistinctKeyInnerJoinProbeBlueprint : public OperatorBlueprint {
 public:
  /**
   * @param[in] hash_source           Bitcode defining `rle_probe_hash`.
   * @param[in] residual_source       Bitcode defining `rle_probe_residual`.
   * @param[in] run_values_codec      Encoding of the probe key's run values, which selects the
   *                                  kernel.
   * @param[in] build_key_column_idx  Index of the join key in the concatenated build table.
   * @param[in] probe_key_column_idx  Index of the RLE join key in the probe input.
   * @param[in] has_residual          Whether the join has a residual predicate, which decides
   *                                  whether the probe tests rows or emits whole runs.
   */
  RleDistinctKeyInnerJoinProbeBlueprint(NvvmSource hash_source,
                                        NvvmSource residual_source,
                                        CodecKind run_values_codec,
                                        SizeType build_key_column_idx,
                                        SizeType probe_key_column_idx,
                                        bool has_residual,
                                        PipelineId build_pipeline_id,
                                        std::vector<PipelineId> input_storage_dependencies);

  [[nodiscard]] CodeContainer* code_container() override;
  [[nodiscard]] InputRetention input_retention(SizeType /*input_column_idx*/) const override
  { return InputRetention::none; }
  [[nodiscard]] std::vector<PipelineId> execution_dependencies() const override;
  [[nodiscard]] std::unique_ptr<Operator> make_operator(RunContext const& context) const override;
  void add_to_fingerprint(Fingerprint& fingerprint) const override;

 private:
  SizeType build_key_column_idx_;
  SizeType probe_key_column_idx_;
  bool has_residual_;
  PipelineId build_pipeline_id_;
  std::vector<PipelineId> input_storage_dependencies_;
  std::unique_ptr<RleDistinctKeyInnerJoinProbeCodeContainer> code_;
};

/**
 * @brief Builds a fused distinct outer-join probe and direct build-row aggregation sink.
 */
class GroupJoinBlueprint : public OperatorBlueprint {
 public:
  GroupJoinBlueprint(NvvmSource probe_hasher_source,
                     NvvmSource predicate_source,
                     GroupJoinBitcode aggregate_bitcode,
                     PipelineId build_pipeline_id,
                     std::vector<DataType> probe_column_types,
                     std::vector<PipelineId> input_storage_dependencies,
                     SizeType tile_rows);

  [[nodiscard]] CodeContainer* code_container() override;
  [[nodiscard]] InputRetention input_retention(SizeType /*input_column_idx*/) const override
  { return InputRetention::none; }
  [[nodiscard]] bool is_pipeline_sink() const override;
  [[nodiscard]] bool is_result_sink() const override;
  [[nodiscard]] std::vector<PipelineId> execution_dependencies() const override;
  [[nodiscard]] std::unique_ptr<Operator> make_operator(RunContext const& context) const override;
  void add_to_fingerprint(Fingerprint& fingerprint) const override;

 private:
  PipelineId build_pipeline_id_;
  SizeType aggregate_state_size_;
  std::vector<DataType> probe_column_types_;
  std::vector<DataType> key_column_types_;
  std::vector<DataType> output_aggregate_column_types_;
  std::vector<PipelineId> input_storage_dependencies_;
  std::unique_ptr<GroupJoinCodeContainer> code_;
  SizeType tile_rows_;
};

/**
 * @brief Probes a retained packed global-groupby table and emits preaggregated GroupJoin counts.
 */
class PreaggregatedGroupJoinProbeBlueprint : public OperatorBlueprint {
 public:
  PreaggregatedGroupJoinProbeBlueprint(PackedGroupbyKeyBitcode key_bitcode,
                                       PipelineId preaggregation_pipeline_id,
                                       std::vector<SizeType> key_column_indices,
                                       std::vector<PipelineId> input_storage_dependencies,
                                       SizeType tile_rows);

  [[nodiscard]] CodeContainer* code_container() override;
  [[nodiscard]] InputRetention input_retention(SizeType /*input_column_idx*/) const override
  { return InputRetention::none; }
  [[nodiscard]] std::vector<PipelineId> execution_dependencies() const override;
  [[nodiscard]] std::unique_ptr<Operator> make_operator(RunContext const& context) const override;
  void add_to_fingerprint(Fingerprint& fingerprint) const override;

 private:
  PipelineId preaggregation_pipeline_id_;
  std::vector<SizeType> key_column_indices_;
  std::vector<DataType> key_column_types_;
  std::vector<PipelineId> input_storage_dependencies_;
  std::unique_ptr<PreaggregatedGroupJoinProbeCodeContainer> code_;
  SizeType tile_rows_;
};

class LocalGroupbyBlueprint : public OperatorBlueprint {
 public:
  LocalGroupbyBlueprint(LocalGroupbyBitcode bitcode,
                        bool use_preagg,
                        bool use_dict_preagg,
                        std::vector<PipelineId> input_storage_dependencies,
                        SizeType tile_rows);

  [[nodiscard]] CodeContainer* code_container() override;
  [[nodiscard]] InputRetention input_retention(SizeType /*input_column_idx*/) const override
  { return InputRetention::none; }
  [[nodiscard]] std::vector<PipelineId> execution_dependencies() const override;
  [[nodiscard]] std::unique_ptr<Operator> make_operator(RunContext const& context) const override;
  void add_to_fingerprint(Fingerprint& fingerprint) const override;

 private:
  std::unique_ptr<LocalGroupbyCodeContainer> code_;
  SizeType state_size_;
  std::vector<SizeType> key_input_column_indices_;
  std::vector<DataType> key_column_types_;
  std::vector<DataType> partial_column_types_;
  std::vector<PipelineId> input_storage_dependencies_;
  SizeType tile_rows_;
};

/// Run-local reduction whose outputs require a subsequent compatible grouped merge.
class RleRunAggregateBlueprint : public OperatorBlueprint {
 public:
  RleRunAggregateBlueprint(GlobalGroupbyBitcode bitcode,
                           std::vector<PipelineId> input_storage_dependencies);
  [[nodiscard]] CodeContainer* code_container() override { return code_.get(); }
  [[nodiscard]] InputRetention input_retention(SizeType) const override
  { return InputRetention::none; }
  [[nodiscard]] std::vector<PipelineId> execution_dependencies() const override
  { return input_storage_dependencies_; }
  [[nodiscard]] std::unique_ptr<Operator> make_operator(RunContext const&) const override;
  void add_to_fingerprint(Fingerprint& fingerprint) const override;

 private:
  SizeType key_column_idx_;
  std::vector<DataType> key_types_;
  std::vector<DataType> aggregate_types_;
  std::vector<PipelineId> input_storage_dependencies_;
  std::unique_ptr<RleRunAggregateCodeContainer> code_;
};

class GlobalGroupbyBlueprint : public OperatorBlueprint {
 public:
  GlobalGroupbyBlueprint(
    GlobalGroupbyBitcode bitcode,
    std::vector<PipelineId> input_storage_dependencies,
    SizeType cardinality_upper_bound,
    SizeType tile_rows,
    GlobalGroupbyOutputMode output_mode = GlobalGroupbyOutputMode::materialize);

  [[nodiscard]] CodeContainer* code_container() override;
  [[nodiscard]] bool is_pipeline_sink() const override;
  [[nodiscard]] bool is_result_sink() const override;
  [[nodiscard]] std::vector<PipelineId> execution_dependencies() const override;
  [[nodiscard]] std::unique_ptr<Operator> make_operator(RunContext const& context) const override;
  void add_to_fingerprint(Fingerprint& fingerprint) const override;

 private:
  SizeType state_size_;
  std::vector<SizeType> key_input_column_indices_;
  std::vector<DataType> key_column_types_;
  std::vector<DataType> final_column_types_;
  bool uses_rle_runs_{false};
  std::vector<PipelineId> input_storage_dependencies_;
  SizeType cardinality_upper_bound_;
  SizeType tile_rows_;
  GlobalGroupbyOutputMode output_mode_;
  std::unique_ptr<GlobalGroupbyCodeContainer> code_;
};

class ReduceBlueprint : public OperatorBlueprint {
 public:
  ReduceBlueprint(ReduceBitcode bitcode,
                  std::vector<PipelineId> input_storage_dependencies,
                  SizeType tile_rows);

  [[nodiscard]] CodeContainer* code_container() override;
  [[nodiscard]] InputRetention input_retention(SizeType /*input_column_idx*/) const override
  { return InputRetention::none; }
  [[nodiscard]] bool is_pipeline_sink() const override;
  [[nodiscard]] bool is_result_sink() const override;
  [[nodiscard]] std::vector<PipelineId> execution_dependencies() const override;
  [[nodiscard]] std::unique_ptr<Operator> make_operator(RunContext const& context) const override;
  void add_to_fingerprint(Fingerprint& fingerprint) const override;

 private:
  SizeType state_size_;
  std::vector<DataType> output_column_types_;
  std::vector<PipelineId> input_storage_dependencies_;
  std::unique_ptr<ReduceCodeContainer> code_;
  SizeType tile_rows_;
};

/**
 * @brief Builds a fresh precompiled global sort sink for each execution.
 */
class PrecompiledGlobalSortBlueprint : public OperatorBlueprint {
 public:
  PrecompiledGlobalSortBlueprint(std::vector<SortKey> keys,
                                 std::vector<PipelineId> input_storage_dependencies,
                                 std::optional<SizeType> limit = std::nullopt);

  [[nodiscard]] bool is_pipeline_sink() const override;
  [[nodiscard]] bool is_result_sink() const override;
  [[nodiscard]] std::vector<PipelineId> execution_dependencies() const override;
  [[nodiscard]] std::unique_ptr<Operator> make_operator(RunContext const& context) const override;
  void add_to_fingerprint(Fingerprint& fingerprint) const override;

 private:
  std::optional<SizeType> limit_;
  std::vector<SortKey> keys_;
  std::vector<PipelineId> input_storage_dependencies_;
};

}  // namespace dbcompiler
