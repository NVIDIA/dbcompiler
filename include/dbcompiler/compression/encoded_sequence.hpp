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

#include <dbcompiler/compression/codec_spec.hpp>
#include <dbcompiler/compression/compression.hpp>
#include <dbcompiler/table/buffer.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <memory>
#include <vector>

namespace dbcompiler {

/**
 * @brief One codec-tree node's share of an encoded sequence: its bytes and its parameters.
 *
 * A leaf carries a payload; an interior node carries an empty buffer and only the parameters its
 * codec needs, such as an RLE node's run count. The metadata is the data-dependent half of the
 * encoding, kept out of the `CodecSpec` so that columns of one shape share a compiled kernel and
 * read their own widths, minima and run counts at runtime.
 */
struct EncodedSlot {
  Buffer buffer;                   ///< Payload bytes; empty for an interior node.
  CompressionMetadata metadata{};  ///< This node's parameters, selected by its codec.
};

/**
 * @brief One sequence as it actually exists in device memory: a shape plus a slot per tree node.
 *
 * The slots are flat and ordered by the spec's depth-first pre-order numbering, deliberately not a
 * second tree: the shape already lives in the spec, a node's position is its pre-order offset, and
 * a mirrored tree would hold only redundant structure that can drift from it. Subtree operations
 * are therefore vector slices, and the whole vector maps onto consecutive `ColumnLayout` slots at
 * launch without a traversal.
 *
 * A sequence owns device memory and is move-only, like the `Buffer`s it holds; the spec is
 * immutable and shared. A default-constructed or moved-from sequence has no spec and no slots.
 *
 * A column is a bundle of parallel streams, and this type describes exactly one of them. Values,
 * position list, varlen heap and validity mask each get their own; the last two are degenerate
 * single-leaf plain streams today.
 */
class EncodedSequence {
 public:
  /// @brief Constructs an empty sequence: no spec, no slots.
  EncodedSequence() = default;

  /**
   * @brief Constructs an unencoded sequence from one buffer.
   *
   * Implicit so that the many sites holding plain device bytes can keep passing a `Buffer` where a
   * sequence is expected, the same way `Buffer` accepts a `device_buffer` implicitly.
   *
   * @param[in] buffer Payload bytes; may be empty.
   */
  EncodedSequence(Buffer buffer);  // NOLINT(google-explicit-constructor)

  /**
   * @brief Constructs an encoded sequence from a shape and its per-node slots.
   *
   * @throw LogicError if `spec` is null, is not the root of its tree, or does not have exactly one
   *        node per slot.
   *
   * @param[in] spec  Shape of the encoding.
   * @param[in] slots One slot per spec node, in depth-first pre-order.
   */
  EncodedSequence(std::shared_ptr<CodecSpec const> spec, std::vector<EncodedSlot> slots);

  /**
   * @brief Move operations. The moved-from sequence is reset to the empty state.
   *
   * Move assignment is spelled out because a moved-from vector is only required to be valid, not
   * empty; leaving slots behind would pair them with a null spec and break the one-slot-per-node
   * invariant every accessor relies on.
   */
  EncodedSequence(EncodedSequence&& other) noexcept = default;
  EncodedSequence& operator=(EncodedSequence&& other) noexcept;

  /// @brief Returns whether this holds no sequence at all, as opposed to empty payload bytes.
  [[nodiscard]] bool empty() const { return slots_.empty(); }

  /**
   * @brief Returns the shape of the encoding.
   *
   * @throw LogicError if the sequence is empty.
   */
  [[nodiscard]] CodecSpec const& spec() const;

  /// @brief Returns the shared shape pointer, or null for an empty sequence.
  [[nodiscard]] std::shared_ptr<CodecSpec const> const& spec_ptr() const { return spec_; }

  /// @brief Returns the number of slots, which equals the spec's node count.
  [[nodiscard]] unsigned int num_slots() const { return static_cast<unsigned int>(slots_.size()); }

  /**
   * @brief Returns the slot of the node at `preorder_offset`.
   *
   * @throw LogicError if the offset names no node of this sequence.
   */
  [[nodiscard]] EncodedSlot const& slot(unsigned int preorder_offset) const;

  /**
   * @brief Returns the slot of the node at `preorder_offset` for mutation in place.
   *
   * The shape is fixed, so a slot's buffer may be replaced -- relocated to another memory resource,
   * say -- but it stays the payload of the node the spec puts there, and its metadata has to keep
   * describing it. Rebuild the sequence for anything that changes the encoding itself.
   *
   * @throw LogicError if the offset names no node of this sequence.
   */
  [[nodiscard]] EncodedSlot& slot(unsigned int preorder_offset);

  /// @brief Returns all slots in depth-first pre-order, the order they occupy layout slots in.
  [[nodiscard]] std::vector<EncodedSlot> const& slots() const { return slots_; }

  /**
   * @brief Takes the subtree rooted at `preorder_offset` out as a sequence of its own.
   *
   * This is how a kernel's access requirement is met without decoding a column: the offending
   * subtree is replaced by an equivalent the kernel can read, and what stays encoded stays encoded.
   * Peeling an RLE node's run values out to sit behind a run-index position list is the case that
   * exists today.
   *
   * The move is zero-copy -- the subtree's buffers are moved, not copied -- and it consumes the
   * whole sequence: the slots outside the subtree are dropped, so `*this` is left empty. Call
   * `order_release_after` first if asynchronous work still reads the slots being dropped.
   *
   * @throw LogicError if the sequence is empty or the offset names no node of it.
   *
   * @param[in] preorder_offset Pre-order position of the subtree's root.
   *
   * @return The subtree as a standalone sequence, renumbered from zero.
   */
  [[nodiscard]] EncodedSequence release_subtree(unsigned int preorder_offset);

  /**
   * @brief Swaps the subtree rooted at `preorder_offset` for `replacement`, in place.
   *
   * `replacement` may be any shape and node count; the spec is renumbered around its slots, so the
   * offsets after it shift. Its buffers are moved in, and the slots outside the subtree are left
   * alone.
   *
   * The old subtree's payloads are released here; call `order_release_after` first if asynchronous
   * work still reads them.
   *
   * @throw LogicError if either sequence is empty or the offset names no node of this one.
   *
   * @param[in] preorder_offset Pre-order position of the subtree being replaced.
   * @param[in] replacement     Sequence to put there.
   */
  void replace_subtree(unsigned int preorder_offset, EncodedSequence replacement);

  /**
   * @brief Copies every slot's bytes into `mr`, sharing the shape and preserving the metadata.
   */
  [[nodiscard]] EncodedSequence copy(rmm::cuda_stream_view stream,
                                     rmm::device_async_resource_ref mr) const;

  /// Deep-copies through the selected transport. The caller retains sources through completion.
  [[nodiscard]] EncodedSequence copy(rmm::cuda_stream_view stream,
                                     rmm::device_async_resource_ref mr,
                                     BufferTransport const& transport,
                                     TransferContext const& context) const;

  /**
   * @brief Returns a non-owning sequence over these bytes, sharing the shape and the metadata.
   *
   * The caller must ensure this sequence outlives the view, exactly as for a borrowed `Buffer`.
   */
  [[nodiscard]] EncodedSequence view() const;

  /**
   * @brief Retargets the stream on which every slot's owning storage will be deallocated.
   *
   * Use this to order the release of the payloads after asynchronous work still reading them.
   */
  void set_stream(rmm::cuda_stream_view stream);

  /// Orders release of owned slots after reads, including on another GPU.
  void order_release_after(rmm::cuda_stream_view stream);

 private:
  std::shared_ptr<CodecSpec const> spec_;  ///< Immutable, shared; null only when empty.
  std::vector<EncodedSlot> slots_;         ///< One per spec node, in pre-order.
};

/**
 * @brief Builds a single-node sequence, the form every leaf codec produces.
 *
 * Spelling this as a function rather than a braced slot vector keeps callers from having to build
 * a vector of move-only slots by hand.
 *
 * @throw LogicError if `spec` is not a single node.
 *
 * @param[in] spec     Shape of the encoding; must be a leaf.
 * @param[in] buffer   Payload bytes.
 * @param[in] metadata The leaf's parameters.
 */
[[nodiscard]] EncodedSequence make_leaf_sequence(std::shared_ptr<CodecSpec const> spec,
                                                 Buffer buffer,
                                                 CompressionMetadata metadata = {});

}  // namespace dbcompiler
