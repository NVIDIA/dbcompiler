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

#include <dbcompiler/compression/encoded_sequence.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/runtime/cuda_transport.hpp>

#include <iterator>
#include <memory>
#include <utility>
#include <vector>

namespace dbcompiler {

EncodedSequence::EncodedSequence(Buffer buffer) : spec_(plain_spec())
{ slots_.push_back(EncodedSlot{std::move(buffer), CompressionMetadata{}}); }

EncodedSequence::EncodedSequence(std::shared_ptr<CodecSpec const> spec,
                                 std::vector<EncodedSlot> slots)
  : spec_(std::move(spec)), slots_(std::move(slots))
{
  DBCOMPILER_EXPECTS(spec_ != nullptr, "EncodedSequence: spec must not be null");
  DBCOMPILER_EXPECTS(spec_->preorder_offset() == 0,
                     "EncodedSequence: spec must be the root of its tree");
  // One slot per node is what makes a pre-order offset usable as a slot index, here and in the
  // `ColumnLayout` the slots are copied into.
  DBCOMPILER_EXPECTS(slots_.size() == spec_->num_nodes(),
                     "EncodedSequence: the slot count must equal the spec's node count");
}

EncodedSequence& EncodedSequence::operator=(EncodedSequence&& other) noexcept
{
  if (this != &other) {
    spec_  = std::move(other.spec_);
    slots_ = std::move(other.slots_);
    other.slots_.clear();
  }
  return *this;
}

CodecSpec const& EncodedSequence::spec() const
{
  DBCOMPILER_EXPECTS(spec_ != nullptr, "EncodedSequence::spec: the sequence is empty");
  return *spec_;
}

EncodedSlot const& EncodedSequence::slot(unsigned int preorder_offset) const
{
  DBCOMPILER_EXPECTS(preorder_offset < num_slots(),
                     "EncodedSequence::slot: pre-order offset is outside this sequence");
  return slots_[preorder_offset];
}

EncodedSlot& EncodedSequence::slot(unsigned int preorder_offset)
{
  DBCOMPILER_EXPECTS(preorder_offset < num_slots(),
                     "EncodedSequence::slot: pre-order offset is outside this sequence");
  return slots_[preorder_offset];
}

EncodedSequence EncodedSequence::release_subtree(unsigned int preorder_offset)
{
  DBCOMPILER_EXPECTS(!empty(), "EncodedSequence::release_subtree: the sequence is empty");
  // Validates the offset, and renumbers the subtree's shape from zero.
  std::shared_ptr<CodecSpec const> subtree_spec = CodecSpec::subtree(spec_, preorder_offset);

  std::vector<EncodedSlot> subtree_slots;
  subtree_slots.reserve(subtree_spec->num_nodes());
  for (unsigned int offset = 0; offset < subtree_spec->num_nodes(); ++offset) {
    subtree_slots.push_back(std::move(slots_[preorder_offset + offset]));
  }

  // The rest of the sequence goes away with the slot vector: what the subtree replaced has no
  // owner any more, and leaving the moved-from slots reachable would hand out empty buffers.
  slots_.clear();
  spec_.reset();
  return EncodedSequence{std::move(subtree_spec), std::move(subtree_slots)};
}

void EncodedSequence::replace_subtree(unsigned int preorder_offset, EncodedSequence replacement)
{
  DBCOMPILER_EXPECTS(!empty(), "EncodedSequence::replace_subtree: the sequence is empty");
  DBCOMPILER_EXPECTS(!replacement.empty(),
                     "EncodedSequence::replace_subtree: the replacement is empty");
  // Validates the offset, and renumbers the tree around the replacement.
  std::shared_ptr<CodecSpec const> spec =
    CodecSpec::replace_subtree(spec_, preorder_offset, replacement.spec_);

  std::vector<EncodedSlot>::iterator const first = slots_.begin() + preorder_offset;
  slots_.erase(first, first + spec_->node_at(preorder_offset).num_nodes());
  slots_.insert(slots_.begin() + preorder_offset,
                std::make_move_iterator(replacement.slots_.begin()),
                std::make_move_iterator(replacement.slots_.end()));
  spec_ = std::move(spec);
}

EncodedSequence EncodedSequence::copy(rmm::cuda_stream_view stream,
                                      rmm::device_async_resource_ref mr) const
{
  CUDATransport const transport;
  CUDATransferContext const context{stream};
  return copy(stream, mr, transport, context);
}

EncodedSequence EncodedSequence::copy(rmm::cuda_stream_view stream,
                                      rmm::device_async_resource_ref mr,
                                      BufferTransport const& transport,
                                      TransferContext const& context) const
{
  if (empty()) { return EncodedSequence{}; }
  std::vector<EncodedSlot> copies;
  copies.reserve(slots_.size());
  try {
    for (EncodedSlot const& slot : slots_) {
      copies.push_back(
        EncodedSlot{slot.buffer.copy(stream, mr, transport, context), slot.metadata});
    }
  } catch (...) {
    // A later allocation can fail after earlier slot transfers were submitted. Keep those
    // destinations alive until all work issued through the context has drained.
    try {
      context.synchronize();
    } catch (...) {
    }
    throw;
  }
  return EncodedSequence{spec_, std::move(copies)};
}

EncodedSequence EncodedSequence::view() const
{
  if (empty()) { return EncodedSequence{}; }
  std::vector<EncodedSlot> views;
  views.reserve(slots_.size());
  for (EncodedSlot const& slot : slots_) {
    views.push_back(EncodedSlot{slot.buffer.view(), slot.metadata});
  }
  return EncodedSequence{spec_, std::move(views)};
}

void EncodedSequence::order_release_after(rmm::cuda_stream_view stream)
{
  for (EncodedSlot& slot : slots_) {
    slot.buffer.order_release_after(stream);
  }
}

void EncodedSequence::set_stream(rmm::cuda_stream_view stream)
{
  for (EncodedSlot& slot : slots_) {
    slot.buffer.set_stream(stream);
  }
}

EncodedSequence make_leaf_sequence(std::shared_ptr<CodecSpec const> spec,
                                   Buffer buffer,
                                   CompressionMetadata metadata)
{
  DBCOMPILER_EXPECTS(spec != nullptr, "make_leaf_sequence: spec must not be null");
  DBCOMPILER_EXPECTS(spec->num_nodes() == 1, "make_leaf_sequence: spec must be a single node");
  std::vector<EncodedSlot> slots;
  slots.push_back(EncodedSlot{std::move(buffer), metadata});
  return EncodedSequence{std::move(spec), std::move(slots)};
}

}  // namespace dbcompiler
