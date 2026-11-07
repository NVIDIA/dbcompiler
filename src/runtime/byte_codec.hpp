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

#include <dbcompiler/error.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

namespace dbcompiler {

/**
 * @brief Appends fields to a binary message that one rank of a cluster sends to another.
 *
 * Ranks send such messages when they join a cluster and at every stage barrier, where the message
 * also announces the exchange chunks that one rank will read from another.
 *
 * A message is the plain concatenation of its fields, with no names, type tags, or alignment
 * padding between them. A ByteReader must therefore read the same types in the same order in
 * which they were written. Neither side can detect a layout mismatch by itself, so ranks compare
 * cluster_protocol_version when they join, and any change to a message layout must bump it.
 *
 * Each field keeps its in-memory representation, including the host's byte order. That is safe
 * because every process of one cluster shares a byte order, which NIXLBufferDescriptor assumes as
 * well.
 *
 * The writer appends to a vector that the caller owns. Bytes already in the vector are kept, and
 * the vector must outlive the writer.
 */
class ByteWriter {
 public:
  explicit ByteWriter(std::vector<std::byte>& output) : output_{output} {}

  /**
   * @brief Appends the bytes of `value` as they are laid out in memory.
   */
  template <typename T>
    requires std::is_trivially_copyable_v<T>
  void write(T const& value)
  {
    auto const bytes = std::as_bytes(std::span{&value, 1});
    output_.insert(output_.end(), bytes.begin(), bytes.end());
  }

  /**
   * @brief Appends `bytes` without recording how many there are.
   *
   * The reader must learn the count some other way, for example from an earlier field, or by
   * taking every byte that is left with ByteReader::remaining().
   */
  void write_bytes(std::span<std::byte const> bytes)
  { output_.insert(output_.end(), bytes.begin(), bytes.end()); }

  /**
   * @brief Appends the length of `text` as a `std::uint64_t`, followed by its characters.
   */
  void write_string(std::string const& text)
  {
    write(static_cast<std::uint64_t>(text.size()));
    write_bytes(std::as_bytes(std::span{text.data(), text.size()}));
  }

  /**
   * @brief The vector that this writer appends to.
   *
   * An encoder that appends to a vector directly, such as RemoteMemory::describe(), writes through
   * this reference, so its bytes land after the fields written so far.
   */
  [[nodiscard]] std::vector<std::byte>& output() { return output_; }

 private:
  std::vector<std::byte>& output_;
};

/**
 * @brief Reads the fields of a message that ByteWriter wrote, from front to back.
 *
 * Each read consumes its field from the front of the unread bytes. A read that needs more bytes
 * than are left throws LogicError instead of reading past the end, so a truncated message fails
 * with a clear error. The reader cannot tell whether the bytes hold the fields that the caller
 * expects. A message with a different layout can decode into wrong values when its length
 * happens to suffice. Leftover bytes are not an error either, so a decoder that expects to
 * consume the whole message should check empty() after its last field.
 *
 * The reader views bytes that the caller owns. Those bytes must outlive the reader and every span
 * that it returns.
 */
class ByteReader {
 public:
  explicit ByteReader(std::span<std::byte const> input) : input_{input} {}

  /**
   * @brief Consumes the next `sizeof(T)` bytes and returns them as a `T`.
   *
   * The bytes are copied, so they need not be aligned for `T`. They are not validated, so a field
   * whose type has invalid byte patterns, such as `bool` or an enumeration, should be read as an
   * integer and checked.
   *
   * @throw LogicError if fewer than `sizeof(T)` bytes are left.
   */
  template <typename T>
    requires std::is_trivially_copyable_v<T>
  [[nodiscard]] T read()
  {
    DBCOMPILER_EXPECTS(input_.size() >= sizeof(T), "Cluster message ends early");
    T value;
    std::memcpy(&value, input_.data(), sizeof(T));
    input_ = input_.subspan(sizeof(T));
    return value;
  }

  /**
   * @brief Consumes the next `count` bytes and returns a view of them without copying.
   *
   * @throw LogicError if fewer than `count` bytes are left.
   */
  [[nodiscard]] std::span<std::byte const> read_bytes(std::size_t count)
  {
    DBCOMPILER_EXPECTS(input_.size() >= count, "Cluster message ends early");
    std::span<std::byte const> const bytes = input_.first(count);
    input_                                 = input_.subspan(count);
    return bytes;
  }

  /**
   * @brief Consumes a string that ByteWriter::write_string() wrote and returns a copy of it.
   *
   * @throw LogicError if the message ends before the string's length or characters do.
   */
  [[nodiscard]] std::string read_string()
  {
    auto const size                        = read<std::uint64_t>();
    std::span<std::byte const> const bytes = read_bytes(size);
    return std::string{reinterpret_cast<char const*>(bytes.data()), bytes.size()};
  }

  /**
   * @brief The unread bytes, returned by reference.
   *
   * A decoder that advances a span past what it decodes, such as RemoteMemory::decode(), can
   * consume its field from this reader through the reference. Later reads continue after that
   * field.
   */
  [[nodiscard]] std::span<std::byte const>& remaining() { return input_; }

  /**
   * @brief Whether every byte of the message has been read.
   */
  [[nodiscard]] bool empty() const { return input_.empty(); }

 private:
  std::span<std::byte const> input_;
};

}  // namespace dbcompiler
