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
#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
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
  DBCOMPILER_EXPECTS(spec->contains(preorder_offset),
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
    case CodecKind::plain: return AccessClass::plain;
    case CodecKind::for_bitpack:
    case CodecKind::linear: return AccessClass::random;
    case CodecKind::delta_bitpack: return AccessClass::sequential;
    case CodecKind::rle: {
      RleSpec const& rle = std::get<RleSpec>(node_);
      // The binary search needs to land on an arbitrary run end; without that there is no way in
      // other than walking the runs. Given it, a lookup still has to reach the run's value, so the
      // whole node is no cheaper than `run_values` is.
      if (rle.run_ends->access_class() > AccessClass::random) { return AccessClass::sequential; }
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
  DBCOMPILER_EXPECTS(contains(preorder_offset),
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
  DBCOMPILER_EXPECTS(spec->contains(preorder_offset),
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

namespace {

/**
 * @brief Recursive-descent parser for the grammar `CodecSpec::serialize()` emits.
 *
 * The parser never skips characters: a codec name has to start where the previous token ended, and
 * the input has to end where the tree does. That makes the accepted language exactly the set of
 * canonical serializations, so text is a faithful stand-in for a spec wherever specs cross a
 * process or language boundary.
 */
class CodecSpecParser {
 public:
  explicit CodecSpecParser(std::string_view text) : text_{text} {}

  [[nodiscard]] std::shared_ptr<CodecSpec const> parse()
  {
    std::shared_ptr<CodecSpec const> spec = parse_spec();
    expect(cursor_ == text_.size(), "unexpected trailing characters");
    return spec;
  }

 private:
  void expect(bool condition, std::string const& reason) const
  {
    DBCOMPILER_EXPECTS(condition,
                       "parse_codec_spec: " + reason + " at offset " + std::to_string(cursor_) +
                         " of '" + std::string{text_} + "'");
  }

  /// Consumes one codec name, i.e. the longest run of lowercase letters, digits and underscores.
  [[nodiscard]] std::string_view take_name()
  {
    std::size_t const start = cursor_;
    while (cursor_ < text_.size() &&
           (text_[cursor_] == '_' || (text_[cursor_] >= '0' && text_[cursor_] <= '9') ||
            (text_[cursor_] >= 'a' && text_[cursor_] <= 'z'))) {
      ++cursor_;
    }
    expect(cursor_ > start, "expected a codec name");
    return text_.substr(start, cursor_ - start);
  }

  void take(char expected)
  {
    expect(cursor_ < text_.size() && text_[cursor_] == expected,
           std::string{"expected '"} + expected + "'");
    ++cursor_;
  }

  [[nodiscard]] std::shared_ptr<CodecSpec const> parse_spec()
  {
    std::string_view const name = take_name();
    if (name == "plain") { return plain_spec(); }
    if (name == "for_bitpack") { return for_bitpack_spec(); }
    if (name == "delta_bitpack") { return delta_bitpack_spec(); }
    if (name == "linear") { return linear_spec(); }
    expect(name == "rle", "unknown codec name '" + std::string{name} + "'");

    take('(');
    std::shared_ptr<CodecSpec const> run_values = parse_spec();
    take(',');
    std::shared_ptr<CodecSpec const> run_ends = parse_spec();
    take(')');
    return rle_spec(std::move(run_values), std::move(run_ends));
  }

  std::string_view text_;
  std::size_t cursor_ = 0;
};

}  // namespace

std::shared_ptr<CodecSpec const> parse_codec_spec(std::string_view text)
{ return CodecSpecParser{text}.parse(); }

}  // namespace dbcompiler
