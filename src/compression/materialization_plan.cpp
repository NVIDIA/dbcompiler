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

#include <dbcompiler/compression/materialization_plan.hpp>
#include <dbcompiler/error.hpp>

#include <memory>
#include <string>
#include <string_view>
#include <variant>

namespace dbcompiler {

namespace {

[[nodiscard]] std::string describe(ColumnEncoding const& encoding, std::string_view context)
{ return encoding.describe() + " (" + std::string{context} + ")"; }

[[nodiscard]] std::shared_ptr<CodecSpec const> restore_run_ends(
  std::shared_ptr<CodecSpec const> const& spec,
  ColumnEncoding const& encoding,
  std::string_view context)
{
  RleSpec const& rle = std::get<RleSpec>(spec->node());
  DBCOMPILER_EXPECTS(rle.run_ends->kind() == CodecKind::delta_bitpack,
                     "materialize: no decode restores the " + rle.run_ends->serialize() +
                       " run boundaries of " + describe(encoding, context),
                     NotImplementedError);
  DBCOMPILER_EXPECTS(rle.run_values->num_nodes() == 1,
                     "materialize: cannot restore the run boundaries of " +
                       describe(encoding, context) + ", whose run values are themselves a cascade",
                     NotImplementedError);
  return CodecSpec::replace_subtree(spec, rle.run_ends->preorder_offset(), plain_spec());
}

[[nodiscard]] std::shared_ptr<CodecSpec const> restore_run_values(
  std::shared_ptr<CodecSpec const> const& spec,
  ColumnEncoding const& encoding,
  std::string_view context)
{
  RleSpec const& rle = std::get<RleSpec>(spec->node());
  DBCOMPILER_EXPECTS(rle.run_values->num_nodes() == 1,
                     "materialize: no decode restores the " + rle.run_values->serialize() +
                       " run values of " + describe(encoding, context),
                     NotImplementedError);
  return CodecSpec::replace_subtree(spec, rle.run_values->preorder_offset(), plain_spec());
}

void plan_rle_access(DataType type,
                     ColumnEncoding const& encoding,
                     MaterializationTarget target,
                     std::string_view context,
                     MaterializationPlan& plan)
{
  RleSpec const& initial_runs = std::get<RleSpec>(plan.result.value_spec->node());
  if (!initial_runs.run_ends->is_plain()) {
    plan.result.value_spec = restore_run_ends(plan.result.value_spec, encoding, context);
    plan.codec_recipe.push_back(CodecAccessAction::decode_run_ends);
    if (plan.result.satisfies(target)) { return; }
  }

  RleSpec const& runs = std::get<RleSpec>(plan.result.value_spec->node());
  if (runs.run_values->access_class() > AccessClass::random) {
    plan.result.value_spec = restore_run_values(plan.result.value_spec, encoding, context);
    plan.codec_recipe.push_back(CodecAccessAction::decode_run_values);
    if (plan.result.satisfies(target)) { return; }
  }

  if (plan.result.has_pos_list && !plan.result.pos_list_spec->is_plain()) {
    plan.result.pos_list_spec = plain_spec();
    plan.codec_recipe.push_back(CodecAccessAction::decode_position_list);
    if (plan.result.satisfies(target)) { return; }
  }

  DBCOMPILER_EXPECTS(
    type.type_id() == DataType::INT64,
    "materialize: resolving RLE supports only INT64, not " + describe(encoding, context),
    NotImplementedError);
  plan.result = plan.result.has_pos_list
                  ? ColumnEncoding{plain_spec(), /*has_pos_list=*/true, plain_spec()}
                  : ColumnEncoding{};
  plan.codec_recipe.push_back(CodecAccessAction::dispatch_rle_strategy);
}

void plan_value_stream_access(ColumnEncoding const& encoding,
                              MaterializationTarget target,
                              std::string_view context,
                              MaterializationPlan& plan)
{
  if (!plan.result.has_pos_list) {
    DBCOMPILER_EXPECTS(
      plan.result.value_spec->num_nodes() == 1,
      "materialize: no whole-stream decode restores " + describe(encoding, context),
      NotImplementedError);
    plan.result = ColumnEncoding{};
    plan.codec_recipe.push_back(CodecAccessAction::decode_value_stream);
    return;
  }

  if (plan.result.value_spec->num_nodes() == 1 &&
      plan.result.value_spec->access_class() > AccessClass::random) {
    plan.result.value_spec = plain_spec();
    plan.codec_recipe.push_back(CodecAccessAction::decode_value_stream);
    if (plan.result.satisfies(target)) { return; }
  }

  if (!plan.result.pos_list_spec->is_plain() &&
      plan.result.pos_list_spec->access_class() > target.codec_access) {
    plan.result.pos_list_spec = plain_spec();
    plan.codec_recipe.push_back(CodecAccessAction::decode_position_list);
    if (plan.result.satisfies(target)) { return; }
  }

  DBCOMPILER_EXPECTS(plan.result.value_spec->access_class() <= target.codec_access,
                     "materialize: no whole-stream decode preserves the position list over " +
                       describe(encoding, context),
                     NotImplementedError);
}

void plan_codec_access(DataType type,
                       ColumnEncoding const& encoding,
                       MaterializationTarget target,
                       std::string_view context,
                       MaterializationPlan& plan)
{
  if (encoding.value_spec->kind() == CodecKind::rle) {
    plan_rle_access(type, encoding, target, context, plan);
  } else {
    plan_value_stream_access(encoding, target, context, plan);
  }
}

void plan_gather_to_dense(DataType type,
                          ColumnEncoding const& encoding,
                          std::string_view context,
                          MaterializationPlan& plan)
{
  DBCOMPILER_EXPECTS(encoding.has_pos_list, "materialize: a dense gather requires a position list");
  DBCOMPILER_EXPECTS(
    encoding.pos_list_spec->num_nodes() == 1 && encoding.pos_list_spec->kind() != CodecKind::rle,
    "materialize: no gather reads the " + encoding.pos_list_spec->serialize() +
      " position list of " + describe(encoding, context),
    NotImplementedError);
  bool const rle_values = encoding.value_spec->kind() == CodecKind::rle;
  if (rle_values) {
    DBCOMPILER_EXPECTS(type.type_id() == DataType::INT64 && !type.nullable(),
                       "materialize: resolving RLE supports only non-nullable INT64, not " +
                         describe(encoding, context),
                       NotImplementedError);
    RleSpec const& runs = std::get<RleSpec>(encoding.value_spec->node());
    DBCOMPILER_EXPECTS(
      runs.run_values->num_nodes() == 1,
      "materialize: no gather reads nested RLE run values in " + describe(encoding, context),
      NotImplementedError);
    DBCOMPILER_EXPECTS(
      runs.run_ends->is_plain() || runs.run_ends->kind() == CodecKind::delta_bitpack,
      "materialize: no gather restores " + runs.run_ends->serialize() + " run boundaries in " +
        describe(encoding, context),
      NotImplementedError);
    if (!runs.run_ends->is_plain()) {
      plan.codec_recipe.push_back(CodecAccessAction::decode_run_ends);
    }
    if (runs.run_values->access_class() > AccessClass::random) {
      plan.codec_recipe.push_back(CodecAccessAction::decode_run_values);
    }
  } else {
    DBCOMPILER_EXPECTS(
      encoding.value_spec->num_nodes() == 1,
      "materialize: no gather reads the value tree of " + describe(encoding, context),
      NotImplementedError);
    DBCOMPILER_EXPECTS(
      encoding.value_spec->is_plain() || !type.nullable(),
      "materialize: encoded nullable values are unsupported in " + describe(encoding, context),
      NotImplementedError);
    if (encoding.value_spec->access_class() > AccessClass::random) {
      plan.codec_recipe.push_back(CodecAccessAction::decode_value_stream);
    }
  }
  if (encoding.pos_list_spec->access_class() > AccessClass::random) {
    plan.codec_recipe.push_back(CodecAccessAction::decode_position_list);
  }
  if (rle_values) { plan.codec_recipe.push_back(CodecAccessAction::dispatch_rle_strategy); }
  plan.result          = ColumnEncoding{};
  plan.gather_to_dense = true;
}

}  // namespace

MaterializationPlan plan_materialization(DataType type,
                                         ColumnEncoding const& encoding,
                                         MaterializationTarget target,
                                         std::string_view context)
{
  MaterializationPlan plan{encoding, {}, false};
  if (plan.result.satisfies(target)) { return plan; }

  bool const target_positioned = target.row_layout == RowLayout::positioned;
  if (plan.result.has_pos_list == target_positioned) {
    plan_codec_access(type, encoding, target, context, plan);
    return plan;
  }

  DBCOMPILER_EXPECTS(plan.result.has_pos_list,
                     "materialize: cannot create a position list for " + encoding.describe() +
                       " (" + std::string{context} + ")",
                     NotImplementedError);
  plan_gather_to_dense(type, encoding, context, plan);
  return plan;
}

}  // namespace dbcompiler
