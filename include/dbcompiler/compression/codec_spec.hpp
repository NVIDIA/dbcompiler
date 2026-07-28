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
#include <variant>

namespace dbcompiler {

class CodecSpec;

/// Dense, directly indexable elements. The identity encoding, and every tree's base case.
struct PlainSpec {};

/**
 * @brief Frame-of-reference bit packing; see `compression/for_bitpack.hpp`.
 *
 * The reference value and the bit width are data, not shape: they live in the node's
 * `EncodedSlot::metadata` and are read by generated code at runtime, so two columns packed to
 * different widths share this spec and the kernel compiled for it.
 */
struct ForBitpackSpec {};

/**
 * @brief Run-length encoding: a run-values stream and a run-ends stream, encoded independently.
 *
 * The children are named rather than positional because they have roles: `run_values` holds one
 * value per run, and `run_ends` holds the run boundaries a row lookup binary-searches. Either may
 * carry its own encoding, which is the point of the split -- delta-encoding the boundaries while
 * dictionary-encoding the values is a single spec here.
 *
 * The run count is data, not shape, and lives in the interior node's `EncodedSlot::metadata`.
 */
struct RleSpec {
  std::shared_ptr<CodecSpec const> run_values;  ///< One value per run.
  std::shared_ptr<CodecSpec const> run_ends;    ///< Run boundaries, binary-searched by row.
};

/// The codecs a `CodecSpec` node can hold, in the order of `CodecSpec::Node`'s alternatives.
enum class CodecKind {
  plain,
  for_bitpack,
  rle,
};

/**
 * @brief How cheaply an encoding serves the value at an arbitrary row.
 *
 * Ordered by increasing cost, so a composite node's class is the maximum over the parts that a
 * lookup has to touch. A kernel that needs a class its input cannot provide does not decode the
 * column: it replaces the smallest offending subtree with its decoded equivalent.
 */
enum class AccessClass {
  random,      ///< O(1), e.g. a plain or FOR-bitpacked leaf.
  searchable,  ///< O(log n), e.g. RLE resolved by binary search over its run ends.
  sequential,  ///< Neither; the row's value cannot be reached without reading what precedes it.
};

/**
 * @brief The shape of an encoding: which codecs nest how, and nothing else.
 *
 * A spec describes one logical sequence -- a column's values, or its position list. A column is a
 * bundle of parallel streams (values, validity, varlen heap, position list) and each carries its
 * own spec; nothing about validity or varlen ever appears inside a value tree.
 *
 * Specs hold exactly what code generation branches on. Data-dependent scalars (`min_val`,
 * `bit_width`, `num_runs`) are deliberately absent: they live in `EncodedSlot::metadata` and are
 * read at runtime, so one compiled kernel serves every column of the same shape. That is also why
 * a spec is immutable and shared by `shared_ptr`: the catalog names an encoding before any data
 * exists. `serialize()` names a shape and nothing else, so anything keyed on it -- file metadata,
 * or a cache that is not already keyed on generated source -- is keyed on exactly what matters.
 *
 * Every node knows its depth-first pre-order position in the tree it belongs to. This numbering is
 * the contract with the kernel boundary: a column's nodes occupy consecutive `ColumnLayout` slots
 * in pre-order, so a node's slot is `ColumnSlots::data + preorder_offset()` and nothing stores
 * per-node slot indices. A node reached through `node_at` is numbered within the whole tree; a
 * subtree taken out with `subtree` is renumbered from zero because it becomes a tree of its own.
 *
 * Build specs through the factory functions below rather than by hand; they finalize the numbering.
 */
class CodecSpec {
 public:
  /// One node's codec. Alternatives are ordered to match `CodecKind`.
  using Node = std::variant<PlainSpec, ForBitpackSpec, RleSpec>;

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
   * @brief Returns how cheaply this encoding serves the value at an arbitrary row.
   *
   * Computed recursively from the children a lookup has to touch: an RLE node is `searchable` only
   * if its run ends are `random` (otherwise the binary search has nothing to search), and is no
   * cheaper than reaching the run's value in `run_values`.
   */
  [[nodiscard]] AccessClass access_class() const;

  /**
   * @brief Returns the canonical serialization of this subtree, e.g. `rle(for_bitpack,plain)`.
   *
   * Two shapes serialize identically if and only if they are the same shape, which is what makes
   * this usable as a kernel cache key and as file-format metadata.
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
   * This is the shape half of replacing a subtree with a standalone sequence -- peeling an RLE
   * node's run values out to stand on their own, say. The result is renumbered from zero;
   * `spec` itself is returned unchanged when the offset names its root.
   *
   * @throw LogicError if `spec` is null or the offset is outside it.
   *
   * @param[in] spec            Root of the tree to take the subtree from.
   * @param[in] preorder_offset Pre-order position of the subtree's root within `spec`.
   *
   * @return The renumbered subtree.
   */
  [[nodiscard]] static std::shared_ptr<CodecSpec const> subtree(
    std::shared_ptr<CodecSpec const> const& spec, unsigned int preorder_offset);

 private:
  /// Constructs a node numbered from `preorder_offset`, rebasing its children onto it.
  CodecSpec(Node node, unsigned int preorder_offset);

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

}  // namespace dbcompiler
