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

/// Decode and gather operations supported for a codec by the current kernels.
struct CodecCapabilities {
  bool supports_full_stream_decode;
  bool supports_position_list_lookup;
  bool supports_indexed_value_decode;
};

[[nodiscard]] CodecCapabilities codec_capabilities(CodecKind kind)
{
  switch (kind) {
    case CodecKind::plain: return {true, true, true};
    case CodecKind::for_bitpack: return {true, true, true};
    case CodecKind::linear: return {true, false, true};
    case CodecKind::delta_bitpack: return {true, false, false};
    case CodecKind::rle: return {false, false, false};
  }
  throw LogicError{"plan_materialization: unhandled codec"};
}

/**
 * @brief Returns the run-values subtree an RLE node hands over when it becomes indirection.
 *
 * The values are peeled out with their codec intact, so what was `rle(x, ends)` under a row
 * position list becomes `x` under a run-index position list.
 */
[[nodiscard]] std::shared_ptr<CodecSpec const> run_values_of(
  std::shared_ptr<CodecSpec const> const& spec)
{
  // Pre-order numbers the run values immediately after the RLE node itself.
  return CodecSpec::subtree(spec, spec->preorder_offset() + 1);
}

/// Returns `spec` with its RLE run ends replaced by the plain ones a decode restores them to.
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
  // The run-ends decode addresses the boundary slot by a fixed offset, which only names it while
  // the run values occupy a single node.
  DBCOMPILER_EXPECTS(rle.run_values->num_nodes() == 1,
                     "materialize: cannot restore the run boundaries of " +
                       describe(encoding, context) + ", whose run values are themselves a cascade",
                     NotImplementedError);
  return CodecSpec::replace_subtree(spec, rle.run_ends->preorder_offset(), plain_spec());
}

/// @brief Validates that the remaining encoding can be materialized to one plain buffer.
void validate_materialize_to_plain(DataType type,
                                   ColumnEncoding const& encoding,
                                   std::string_view context)
{
  if (!encoding.has_pos_list) {
    DBCOMPILER_EXPECTS(codec_capabilities(encoding.value_spec->kind()).supports_full_stream_decode,
                       "materialize: no decode restores the whole " +
                         encoding.value_spec->serialize() + " value stream of " +
                         describe(encoding, context),
                       NotImplementedError);
    return;
  }
  DBCOMPILER_EXPECTS(codec_capabilities(encoding.value_spec->kind()).supports_indexed_value_decode,
                     "materialize: no gather reads the " + encoding.value_spec->serialize() +
                       " values of " + describe(encoding, context) +
                       " at the rows its position list names",
                     NotImplementedError);
  // Unpacking an index and decoding a value are fused into the same pass over the rows, and no
  // kernel does both at once.
  DBCOMPILER_EXPECTS(encoding.pos_list_spec->is_plain() || encoding.value_spec->is_plain(),
                     "materialize: cannot gather the " + encoding.value_spec->serialize() +
                       " values of " + describe(encoding, context) +
                       " through its compressed position list",
                     NotImplementedError);
  // The fused decode-gather writes values without their validity, so a nullable column can only be
  // resolved where the gather alone carries the mask across.
  DBCOMPILER_EXPECTS(encoding.value_spec->is_plain() || !type.nullable(),
                     "materialize: cannot decode-gather the nullable " +
                       encoding.value_spec->serialize() + " value stream of " +
                       describe(encoding, context),
                     NotImplementedError);
}

}  // namespace

MaterializationPlan plan_materialization(DataType type,
                                         ColumnEncoding const& encoding,
                                         AccessClass target,
                                         std::string_view context)
{
  MaterializationPlan plan{encoding, {}};
  auto const reaches_target = [&plan, target] { return plan.result.access_class() <= target; };
  if (reaches_target()) { return plan; }

  // Restoring the boundaries is what makes the run holding a row findable, because the search reads
  // them as a dense array.
  if (plan.result.value_spec->kind() == CodecKind::rle &&
      !std::get<RleSpec>(plan.result.value_spec->node()).run_ends->is_plain()) {
    plan.result.value_spec = restore_run_ends(plan.result.value_spec, encoding, context);
    plan.actions.push_back(MaterializationAction::decode_run_ends);
    if (reaches_target()) { return plan; }
  }

  // Codes no gather can read where they lie have to be restored before anything indexes or composes
  // them, and only a delta stream has such a decode.
  if (plan.result.has_pos_list &&
      !codec_capabilities(plan.result.pos_list_spec->kind()).supports_position_list_lookup) {
    DBCOMPILER_EXPECTS(plan.result.pos_list_spec->kind() == CodecKind::delta_bitpack,
                       "materialize: no decode restores the " +
                         plan.result.pos_list_spec->serialize() + " position list of " +
                         describe(encoding, context),
                       NotImplementedError);
    plan.result.pos_list_spec = plain_spec();
    plan.actions.push_back(MaterializationAction::decode_position_list);
    if (reaches_target()) { return plan; }
  }

  // Turning the RLE node into indirection: each row names its run in a new position list, and the
  // run values keep their codec because nothing has gathered them yet. A column with no position
  // list of its own comes out naming its own rows in order.
  if (plan.result.value_spec->kind() == CodecKind::rle) {
    DBCOMPILER_EXPECTS(
      type.type_id() == DataType::INT64,
      "materialize: rewriting runs into a position list supports only INT64, not " +
        describe(encoding, context),
      NotImplementedError);
    // Finding each row's run reads the existing indices at arbitrary offsets.
    DBCOMPILER_EXPECTS(!plan.result.has_pos_list || plan.result.pos_list_spec->is_plain(),
                       "materialize: cannot find the runs of " + describe(encoding, context) +
                         " through its compressed position list",
                       NotImplementedError);
    plan.result.value_spec    = run_values_of(plan.result.value_spec);
    plan.result.has_pos_list  = true;
    plan.result.pos_list_spec = plain_spec();
    plan.actions.push_back(MaterializationAction::map_rows_to_runs);
    if (reaches_target()) { return plan; }
  }

  // Restore value streams that cannot be decoded at an arbitrary index before gathering.
  CodecCapabilities const value_codec = codec_capabilities(plan.result.value_spec->kind());
  if (!value_codec.supports_indexed_value_decode && value_codec.supports_full_stream_decode) {
    plan.result.value_spec = plain_spec();
    plan.actions.push_back(MaterializationAction::decode_value_stream);
    if (reaches_target()) { return plan; }
  }

  // Nothing cheaper reached the target, so every stream is gathered into one plain buffer.
  validate_materialize_to_plain(type, plan.result, context);
  plan.result = ColumnEncoding{};
  plan.actions.push_back(MaterializationAction::materialize_to_plain);
  return plan;
}

}  // namespace dbcompiler
