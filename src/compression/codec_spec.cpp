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

#include <dbcompiler/compression/codec_spec.hpp>
#include <dbcompiler/error.hpp>

#include <algorithm>
#include <memory>
#include <string>
#include <utility>
#include <variant>

namespace dbcompiler {

CodecSpec::CodecSpec(Node node) : CodecSpec(std::move(node), 0) {}

CodecSpec::CodecSpec(Node node, unsigned int preorder_offset)
  : node_(std::move(node)), preorder_offset_(preorder_offset)
{
  RleSpec* rle = std::get_if<RleSpec>(&node_);
  if (rle == nullptr) { return; }  // A leaf is one node and has nothing to number below it.

  DBCOMPILER_EXPECTS(rle->run_values != nullptr && rle->run_ends != nullptr,
                     "CodecSpec: an RLE node requires both a run-values and a run-ends child");
  // Depth-first pre-order: this node, then all of run_values, then all of run_ends.
  rle->run_values = rebase(rle->run_values, preorder_offset + 1);
  rle->run_ends   = rebase(rle->run_ends, preorder_offset + 1 + rle->run_values->num_nodes_);
  num_nodes_      = 1 + rle->run_values->num_nodes_ + rle->run_ends->num_nodes_;
}

std::shared_ptr<CodecSpec const> CodecSpec::rebase(std::shared_ptr<CodecSpec const> const& spec,
                                                   unsigned int preorder_offset)
{
  // A node numbered the way this tree needs it already numbers its descendants that way too, so it
  // can be shared outright. Only the offsets differ between an unshared clone and the original;
  // specs are immutable, so nothing observes which one it got.
  if (spec->preorder_offset_ == preorder_offset) { return spec; }
  return std::shared_ptr<CodecSpec const>{new CodecSpec{spec->node_, preorder_offset}};
}

std::shared_ptr<CodecSpec const> const& CodecSpec::owning_node_at(
  std::shared_ptr<CodecSpec const> const& spec, unsigned int preorder_offset)
{
  DBCOMPILER_EXPECTS(preorder_offset >= spec->preorder_offset_ &&
                       preorder_offset < spec->preorder_offset_ + spec->num_nodes_,
                     "CodecSpec: pre-order offset is outside this subtree");
  if (preorder_offset == spec->preorder_offset_) { return spec; }
  // Only an interior node spans more than its own offset, so the range check above got us here.
  RleSpec const& rle = std::get<RleSpec>(spec->node_);
  return preorder_offset < rle.run_ends->preorder_offset_
           ? owning_node_at(rle.run_values, preorder_offset)
           : owning_node_at(rle.run_ends, preorder_offset);
}

AccessClass CodecSpec::access_class() const
{
  switch (kind()) {
    case CodecKind::plain:
    case CodecKind::for_bitpack:
    case CodecKind::linear: return AccessClass::random;
    case CodecKind::delta_bitpack: return AccessClass::sequential;
    case CodecKind::rle: {
      RleSpec const& rle = std::get<RleSpec>(node_);
      // The binary search needs to land on an arbitrary run end; without that there is no way in
      // other than walking the runs. Given it, a lookup still has to reach the run's value, so the
      // whole node is no cheaper than `run_values` is.
      if (rle.run_ends->access_class() != AccessClass::random) { return AccessClass::sequential; }
      return std::max(AccessClass::searchable, rle.run_values->access_class());
    }
  }
  throw LogicError{"CodecSpec::access_class: unhandled codec kind"};
}

std::string CodecSpec::serialize() const
{
  switch (kind()) {
    case CodecKind::plain: return "plain";
    case CodecKind::for_bitpack: return "for_bitpack";
    case CodecKind::delta_bitpack: return "delta_bitpack";
    case CodecKind::linear: return "linear";
    case CodecKind::rle: {
      RleSpec const& rle = std::get<RleSpec>(node_);
      return "rle(" + rle.run_values->serialize() + "," + rle.run_ends->serialize() + ")";
    }
  }
  throw LogicError{"CodecSpec::serialize: unhandled codec kind"};
}

CodecSpec const& CodecSpec::node_at(unsigned int preorder_offset) const
{
  DBCOMPILER_EXPECTS(
    preorder_offset >= preorder_offset_ && preorder_offset < preorder_offset_ + num_nodes_,
    "CodecSpec::node_at: pre-order offset is outside this subtree");
  if (preorder_offset == preorder_offset_) { return *this; }
  RleSpec const& rle = std::get<RleSpec>(node_);
  return preorder_offset < rle.run_ends->preorder_offset_ ? rle.run_values->node_at(preorder_offset)
                                                          : rle.run_ends->node_at(preorder_offset);
}

std::shared_ptr<CodecSpec const> CodecSpec::subtree(std::shared_ptr<CodecSpec const> const& spec,
                                                    unsigned int preorder_offset)
{
  DBCOMPILER_EXPECTS(spec != nullptr, "CodecSpec::subtree: spec must not be null");
  // Standing on its own means being numbered from zero, which is what `rebase` does here; the whole
  // tree is already numbered that way and comes back unchanged.
  return rebase(owning_node_at(spec, preorder_offset), 0);
}

std::shared_ptr<CodecSpec const> CodecSpec::replace_subtree(
  std::shared_ptr<CodecSpec const> const& spec,
  unsigned int preorder_offset,
  std::shared_ptr<CodecSpec const> const& replacement)
{
  DBCOMPILER_EXPECTS(spec != nullptr && replacement != nullptr,
                     "CodecSpec::replace_subtree: spec and replacement must not be null");
  DBCOMPILER_EXPECTS(replacement->preorder_offset_ == 0,
                     "CodecSpec::replace_subtree: replacement must be the root of its tree");
  DBCOMPILER_EXPECTS(preorder_offset >= spec->preorder_offset_ &&
                       preorder_offset < spec->preorder_offset_ + spec->num_nodes_,
                     "CodecSpec::replace_subtree: pre-order offset is outside this subtree");
  if (preorder_offset == spec->preorder_offset_) {
    return rebase(replacement, spec->preorder_offset_);
  }

  // RLE is the only interior node, so descending means picking one of its two children. Factor the
  // child traversal out if a second composite codec is ever added.
  DBCOMPILER_EXPECTS(spec->kind() == CodecKind::rle,
                     "CodecSpec::replace_subtree: only an RLE node has children to descend into");
  RleSpec replaced = std::get<RleSpec>(spec->node_);
  if (preorder_offset < replaced.run_ends->preorder_offset_) {
    replaced.run_values = replace_subtree(replaced.run_values, preorder_offset, replacement);
  } else {
    replaced.run_ends = replace_subtree(replaced.run_ends, preorder_offset, replacement);
  }
  return std::shared_ptr<CodecSpec const>{
    new CodecSpec{Node{std::move(replaced)}, spec->preorder_offset_}};
}

std::shared_ptr<CodecSpec const> plain_spec()
{
  // Shape carries no per-column state, so every plain sequence in the process shares one node.
  static std::shared_ptr<CodecSpec const> const spec =
    std::make_shared<CodecSpec const>(CodecSpec::Node{PlainSpec{}});
  return spec;
}

std::shared_ptr<CodecSpec const> for_bitpack_spec()
{
  static std::shared_ptr<CodecSpec const> const spec =
    std::make_shared<CodecSpec const>(CodecSpec::Node{ForBitpackSpec{}});
  return spec;
}

std::shared_ptr<CodecSpec const> delta_bitpack_spec()
{
  static std::shared_ptr<CodecSpec const> const spec =
    std::make_shared<CodecSpec const>(CodecSpec::Node{DeltaBitpackSpec{}});
  return spec;
}

std::shared_ptr<CodecSpec const> linear_spec()
{
  static std::shared_ptr<CodecSpec const> const spec =
    std::make_shared<CodecSpec const>(CodecSpec::Node{LinearSpec{}});
  return spec;
}

std::shared_ptr<CodecSpec const> rle_spec(std::shared_ptr<CodecSpec const> run_values,
                                          std::shared_ptr<CodecSpec const> run_ends)
{
  return std::make_shared<CodecSpec const>(
    CodecSpec::Node{RleSpec{std::move(run_values), std::move(run_ends)}});
}

}  // namespace dbcompiler
