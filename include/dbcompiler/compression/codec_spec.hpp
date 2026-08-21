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

#include <memory>
#include <string>
#include <string_view>
#include <variant>

namespace dbcompiler {

class CodecSpec;

/**
 * @brief Describes an unencoded sequence.
 *
 * A plain spec is a single leaf with directly indexable elements.
 */
struct PlainSpec {};

/**
 * @brief Describes a frame-of-reference bit-packed sequence.
 *
 * The reference value and bit width are stored in the encoded slot's metadata.
 */
struct ForBitpackSpec {};

/**
 * @brief Describes a whole-sequence adjacent-delta bit-packed sequence.
 *
 * The base value and bit width are stored in the encoded slot's metadata. Individual elements
 * cannot be read directly; the sequence must be fully decoded before use.
 */
struct DeltaBitpackSpec {};

/**
 * @brief Describes a whole-column LINEAR sequence.
 *
 * Each row stores a bit-packed residual from `slope * row + intercept`.
 */
struct LinearSpec {};

/**
 * @brief Describes a run-length-encoded sequence.
 *
 * `run_values` describes the per-run values and `run_ends` describes the run boundaries. The run
 * count is stored in the encoded slot's metadata.
 */
struct RleSpec {
  std::shared_ptr<CodecSpec const> run_values;  ///< One value per run.
  std::shared_ptr<CodecSpec const> run_ends;    ///< Run boundaries.
};

/// @brief Identifies the codec stored by a `CodecSpec` node.
enum class CodecKind {
  plain,
  for_bitpack,
  rle,
  delta_bitpack,
  linear,
};

/**
 * @brief Classifies the cost of accessing an encoded value at an arbitrary row.
 *
 * Classes are ordered from cheapest to most expensive. An encoding satisfies a consumer's demand
 * when its class is less than or equal to the demanded class.
 */
enum class AccessClass {
  plain,       ///< A bare indexed load, i.e. a plain leaf reached without indirection.
  random,      ///< O(1) with decode arithmetic, e.g. a FOR-bitpacked or LINEAR leaf.
  searchable,  ///< O(log n), e.g. RLE resolved by binary search over its run ends.
  sequential,  ///< Neither; the row's value cannot be reached without reading what precedes it.
};

/**
 * @brief Describes the codec tree for one logical sequence.
 *
 * A spec records the nested codec shape. Data-dependent parameters are stored separately in the
 * corresponding encoded slots. Nodes are numbered in depth-first pre-order from zero.
 */
class CodecSpec {
 public:
  /// A codec node and its child specs, if any.
  using Node = std::
    variant<PlainSpec, ForBitpackSpec, RleSpec, DeltaBitpackSpec, LinearSpec>;

  /**
   * @brief Constructs the root of a tree, numbering it and its descendants from zero.
   *
   * Children that already carry the pre-order numbers this tree gives them are shared as-is;
   * others are rebased into fresh nodes, so a child spec is never mutated by being reused.
   *
   * @throw LogicError if an interior node is missing a child.
   */
  explicit CodecSpec(Node node);

  /// @brief Returns this node's codec and, for an interior node, its children.
  [[nodiscard]] Node const& node() const { return node_; }

  /// @brief Returns which codec this node holds.
  [[nodiscard]] CodecKind kind() const { return static_cast<CodecKind>(node_.index()); }

  /// @brief Returns whether this is a lone plain leaf, i.e. the sequence is not encoded at all.
  [[nodiscard]] bool is_plain() const { return kind() == CodecKind::plain; }

  /// @brief Returns this node's depth-first pre-order position in the tree it belongs to.
  [[nodiscard]] unsigned int preorder_offset() const { return preorder_offset_; }

  /// @brief Returns the number of nodes in the subtree rooted here, including this node.
  [[nodiscard]] unsigned int num_nodes() const { return num_nodes_; }

  /**
   * @brief Returns the access pattern supported by this encoding.
   *
   * Composite codecs include the cost of locating and reading a value.
   */
  [[nodiscard]] AccessClass access_class() const;

  /**
   * @brief Returns the canonical serialization of this subtree.
   *
   * For example, an RLE spec may serialize as `rle(for_bitpack,plain)`.
   */
  [[nodiscard]] std::string serialize() const;

  /**
   * @brief Returns the node at `preorder_offset`, numbered within this tree.
   *
   * @throw LogicError if the offset is outside the subtree rooted at this node.
   */
  [[nodiscard]] CodecSpec const& node_at(unsigned int preorder_offset) const;

  /**
   * @brief Returns the subtree rooted at `preorder_offset` as a tree of its own.
   *
   * The returned subtree is numbered from zero. If the offset names the root, `spec` is returned
   * unchanged.
   *
   * @throw LogicError if `spec` is null or the offset is outside it.
   *
   * @param[in] spec            Tree containing the subtree.
   * @param[in] preorder_offset Depth-first pre-order offset of the subtree root.
   *
   * @return The selected subtree, numbered from zero.
   */
  [[nodiscard]] static std::shared_ptr<CodecSpec const> subtree(
    std::shared_ptr<CodecSpec const> const& spec, unsigned int preorder_offset);

  /**
   * @brief Returns `spec` with the subtree at `preorder_offset` swapped for `replacement`.
   *
   * The returned tree is numbered from zero. `spec` and `replacement` are not modified.
   *
   * @throw LogicError if either argument is null, `replacement` is not the root of its tree, or the
   *        offset is outside `spec`.
   *
   * @param[in] spec            Tree containing the subtree to replace.
   * @param[in] preorder_offset Depth-first pre-order offset of the subtree root.
   * @param[in] replacement     Replacement tree, numbered from zero.
   *
   * @return The updated tree, numbered from zero.
   */
  [[nodiscard]] static std::shared_ptr<CodecSpec const> replace_subtree(
    std::shared_ptr<CodecSpec const> const& spec,
    unsigned int preorder_offset,
    std::shared_ptr<CodecSpec const> const& replacement);

 private:
  /// Constructs a node numbered from `preorder_offset`, rebasing its children onto it.
  CodecSpec(Node node, unsigned int preorder_offset);

  /// Returns whether `preorder_offset` names a node of the subtree rooted here.
  [[nodiscard]] bool contains(unsigned int preorder_offset) const
  { return preorder_offset >= preorder_offset_ && preorder_offset < preorder_offset_ + num_nodes_; }

  /// Returns `spec` if it is already numbered from `preorder_offset`, else a renumbered clone.
  [[nodiscard]] static std::shared_ptr<CodecSpec const> rebase(
    std::shared_ptr<CodecSpec const> const& spec, unsigned int preorder_offset);

  /// Returns the shared pointer owning the node at `preorder_offset` within `spec`.
  [[nodiscard]] static std::shared_ptr<CodecSpec const> const& owning_node_at(
    std::shared_ptr<CodecSpec const> const& spec, unsigned int preorder_offset);

  Node node_;
  unsigned int preorder_offset_ = 0;
  unsigned int num_nodes_       = 1;
};

/// @brief Returns the shared spec for an unencoded sequence.
[[nodiscard]] std::shared_ptr<CodecSpec const> plain_spec();

/// @brief Returns the shared spec for a FOR-bitpacked sequence.
[[nodiscard]] std::shared_ptr<CodecSpec const> for_bitpack_spec();

/// @brief Returns the shared spec for an adjacent-delta bit-packed sequence.
[[nodiscard]] std::shared_ptr<CodecSpec const> delta_bitpack_spec();

/// @brief Returns the shared spec for a LINEAR sequence.
[[nodiscard]] std::shared_ptr<CodecSpec const> linear_spec();

/**
 * @brief Returns the spec for a run-length-encoded sequence with the given child encodings.
 *
 * @throw LogicError if either child is null.
 *
 * @param[in] run_values Encoding of the per-run values.
 * @param[in] run_ends   Encoding of the run boundaries.
 */
[[nodiscard]] std::shared_ptr<CodecSpec const> rle_spec(std::shared_ptr<CodecSpec const> run_values,
                                                        std::shared_ptr<CodecSpec const> run_ends);

/**
 * @brief Parses the canonical serialization of a codec tree, e.g. `rle(for_bitpack,plain)`.
 *
 * The accepted grammar is exactly what `CodecSpec::serialize()` produces: a lone leaf name, or an
 * interior codec name followed by its parenthesized, comma-separated children. Whitespace, unknown
 * names, a wrong number of children and trailing characters are all rejected, so parsing is the
 * inverse of serializing rather than a lenient reader of hand-written text.
 *
 * @throw LogicError if `text` is not a canonical serialization.
 *
 * @param[in] text Serialized codec tree.
 *
 * @return The parsed tree, numbered from zero.
 */
[[nodiscard]] std::shared_ptr<CodecSpec const> parse_codec_spec(std::string_view text);

}  // namespace dbcompiler
