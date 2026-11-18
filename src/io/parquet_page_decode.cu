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

#include <dbcompiler/compression/for_bitpack_decode.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/io/parquet_page_decode.hpp>
#include <dbcompiler/io/parquet_page_encode.hpp>
#include <dbcompiler/table/string_conversion.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <rmm/device_uvector.hpp>

#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>

namespace dbcompiler::io {

namespace {

constexpr int warp_size                  = 32;
constexpr unsigned int full_warp_mask    = 0xFFFFFFFFu;
constexpr int delta_block_threads        = 256;
constexpr int delta_items_per_thread     = 4;
constexpr int delta_round_values         = delta_block_threads * delta_items_per_thread;
constexpr int delta_miniblocks_per_round = delta_round_values / delta_values_per_miniblock;
constexpr int delta_miniblocks_per_lane  = divide_round_up(delta_miniblocks_per_round, warp_size);
constexpr int delta_miniblock_bytes_per_bit = delta_values_per_miniblock / 8;
static_assert(delta_miniblock_bytes_per_bit == sizeof(std::uint32_t),
              "a mini-block payload at `w` bits must be exactly `w` staged words");
static_assert(delta_values_per_miniblock % delta_items_per_thread == 0,
              "each thread's differences must lie in one mini-block");
constexpr int codes_block_threads        = 256;
constexpr int codes_tile_values          = 2048;
constexpr int byte_array_warps_per_block = 4;
constexpr int byte_array_window_bytes    = 4096;
constexpr int byte_array_copy_threads    = 256;
constexpr SizeType max_copy_blocks       = 4096;

// A dbcompiler string keeps its length in 16 bits of the StringView word.
constexpr std::uint32_t max_string_length = std::numeric_limits<unsigned short>::max();

__device__ void record_error(std::uint32_t* error_flags, ParquetDecodeError error)
{ atomicOr(error_flags, static_cast<std::uint32_t>(error)); }

// Reads the ULEB128 varint at `position` and advances past it. Fails if the varint runs past the
// body or does not fit in 64 bits.
__device__ bool read_uleb128(std::uint8_t const* body,
                             std::int64_t body_bytes,
                             std::int64_t& position,
                             std::uint64_t& value)
{
  value = 0;
  for (int shift = 0; shift < 64; shift += 7) {
    if (position >= body_bytes) { return false; }
    std::uint8_t const byte = body[position++];
    // The tenth byte holds only bit 63, so any higher bit there would be shifted out unseen.
    if (shift == 63 && byte > 1) { return false; }
    value |= static_cast<std::uint64_t>(byte & 0x7f) << shift;
    if ((byte & 0x80) == 0) { return true; }
  }
  return false;
}

__device__ std::uint64_t decode_zigzag(std::uint64_t value)
{ return (value >> 1) ^ (0 - (value & 1)); }

__device__ std::uint32_t load_le_u32(std::uint8_t const* bytes)
{
  return static_cast<std::uint32_t>(bytes[0]) | (static_cast<std::uint32_t>(bytes[1]) << 8) |
         (static_cast<std::uint32_t>(bytes[2]) << 16) |
         (static_cast<std::uint32_t>(bytes[3]) << 24);
}

// Copies `num_bytes` bytes from `source` to `destination`, both at any alignment and not
// overlapping, with the `num_threads` threads of a block or a warp, `thread_rank` being this
// thread's index among them. The destination is written in aligned 4-byte words, each loaded as one
// or two aligned source words joined by a funnel shift. Only the words at either end, where an
// aligned source word would reach outside `[source, source + num_bytes)`, are copied byte by byte.
__device__ void copy_bytes(std::uint8_t const* __restrict__ source,
                           char* __restrict__ destination,
                           std::int64_t num_bytes,
                           unsigned int thread_rank,
                           unsigned int num_threads)
{
  auto const destination_address = reinterpret_cast<std::uintptr_t>(destination);
  std::int64_t const head_bytes =
    std::min<std::int64_t>(num_bytes, static_cast<std::int64_t>((4 - destination_address % 4) % 4));
  std::int64_t const num_words  = (num_bytes - head_bytes) / 4;
  std::int64_t const tail_begin = head_bytes + 4 * num_words;
  for (std::int64_t byte_idx = thread_rank; byte_idx < head_bytes; byte_idx += num_threads) {
    destination[byte_idx] = static_cast<char>(source[byte_idx]);
  }
  for (std::int64_t byte_idx = tail_begin + thread_rank; byte_idx < num_bytes;
       byte_idx += num_threads) {
    destination[byte_idx] = static_cast<char>(source[byte_idx]);
  }

  std::uint8_t const* word_source = source + head_bytes;
  auto* destination_words         = reinterpret_cast<std::uint32_t*>(destination + head_bytes);
  auto const misalignment =
    static_cast<unsigned int>(reinterpret_cast<std::uintptr_t>(word_source) % 4);
  auto const* source_words = reinterpret_cast<std::uint32_t const*>(word_source - misalignment);
  std::uint8_t const* const source_end = source + num_bytes;
  for (std::int64_t word_idx = thread_rank; word_idx < num_words; word_idx += num_threads) {
    std::uint8_t const* const word_begin = word_source - misalignment + 4 * word_idx;
    std::uint32_t word                   = 0;
    if (misalignment == 0) {
      word = source_words[word_idx];
    } else if (word_begin >= source && word_begin + 8 <= source_end) {
      word = __funnelshift_r(source_words[word_idx], source_words[word_idx + 1], 8 * misalignment);
    } else {
      word = load_le_u32(word_source + 4 * word_idx);
    }
    destination_words[word_idx] = word;
  }
}

// Copies `num_bytes` bytes from `source`, at any alignment, to the start of the shared `staged`
// words, then zeroes the rest of the last word and one more word. The bit unpack helpers load whole
// words and may read one word past the value they extract, so the copy turns a body at any byte
// offset into an aligned array they can read safely. `staged` must hold
// `align_up(num_bytes, 4) + 4` bytes.
__device__ void stage_bytes(std::uint8_t const* source,
                            std::int64_t num_bytes,
                            std::uint32_t* staged)
{
  copy_bytes(source, reinterpret_cast<char*>(staged), num_bytes, threadIdx.x, blockDim.x);
  auto* staged_bytes              = reinterpret_cast<std::uint8_t*>(staged);
  std::int64_t const padded_bytes = align_up(num_bytes, 4) + 4;
  for (std::int64_t byte_idx = num_bytes + threadIdx.x; byte_idx < padded_bytes;
       byte_idx += blockDim.x) {
    staged_bytes[byte_idx] = 0;
  }
}

template <typename Unsigned>
__device__ Unsigned unpack_residual(std::uint32_t const* packed,
                                    unsigned int bit_width,
                                    unsigned int value_idx)
{
  if constexpr (sizeof(Unsigned) == 4) {
    return unpack_bitpacked_residual_i32(packed, bit_width, value_idx);
  } else {
    return unpack_bitpacked_residual_i64(packed, bit_width, value_idx);
  }
}

// Block scan prefix callback that carries a running total from one round of a page to the next.
template <typename T>
struct RunningPrefix {
  T running_total;

  __device__ T operator()(T round_total)
  {
    T const prefix = running_total;
    running_total += round_total;
    return prefix;
  }
};

// Returns whether a string page lies inside the output, starts where the previous one ends, and
// ends where the next one starts, so that the pages together write every offset of the output
// exactly once.
__device__ bool string_page_in_sequence(ParquetPageDescriptor const* pages,
                                        std::int32_t num_pages,
                                        std::int32_t page_idx,
                                        std::int64_t num_rows,
                                        std::int64_t num_chars)
{
  ParquetPageDescriptor const& page  = pages[page_idx];
  bool const is_last_page            = page_idx == num_pages - 1;
  std::int64_t const next_first_row  = is_last_page ? num_rows : pages[page_idx + 1].first_row;
  std::int64_t const next_first_char = is_last_page ? num_chars : pages[page_idx + 1].first_char;
  bool const starts_in_sequence = page_idx > 0 || (page.first_row == 0 && page.first_char == 0);
  // Written as subtractions, so that a huge first row or first character cannot overflow.
  bool const is_inside_output =
    page.num_values >= 0 && page.num_chars >= 0 && page.first_row >= 0 && page.first_char >= 0 &&
    page.first_row <= num_rows - page.num_values && page.first_char <= num_chars - page.num_chars;
  return starts_in_sequence && is_inside_output &&
         page.first_row + page.num_values == next_first_row &&
         page.first_char + page.num_chars == next_first_char;
}

// --- DELTA_BINARY_PACKED ------------------------------------------------------------------------
//
// A page holds a header (block size, mini-blocks per block, value count, zigzag first value) and,
// when it has more than one value, a single block: a zigzag minimum difference, one width byte per
// mini-block, and the mini-block payloads back to back. One thread block decodes one page in rounds
// of `delta_round_values` differences, which are whole mini-blocks. Warp 0 turns the round's width
// bytes into payload offsets, all threads stage the round's payload in shared memory, each thread
// unpacks `delta_items_per_thread` neighbouring differences of one mini-block, and a block scan
// whose carry starts at the first value turns differences into values.

template <typename Unsigned>
struct DeltaPageState {
  Unsigned first_value;
  Unsigned min_delta;
  std::int64_t widths_offset;     ///< Body offset of the mini-block width bytes.
  std::int64_t payload_offset;    ///< Body offset of the first mini-block payload.
  std::int64_t payload_end;       ///< Body offset just past the last payload, once decoded.
  std::int64_t round_begin_byte;  ///< Body offset of the current round's first payload.
  std::uint32_t round_bytes;      ///< Payload bytes of the current round.
  /// Word offset of each of the round's mini-blocks within the staged payload. A mini-block of 32
  /// values at `w` bits is `4 * w` bytes, so every payload starts on a whole word.
  std::uint32_t miniblock_word_offsets[delta_miniblocks_per_round];
  std::uint8_t miniblock_widths[delta_miniblocks_per_round];
  // The header and the rounds use separate flags, so the first round can set its flag while other
  // threads still read the header's.
  bool is_header_failed;
  bool is_round_failed;
};

template <typename Unsigned>
struct DeltaStorage {
  using BlockScan = cub::BlockScan<Unsigned, delta_block_threads, cub::BLOCK_SCAN_WARP_SCANS>;
  // A round's payload at the type's full width, plus the word of zero slack `stage_bytes` adds.
  static constexpr int staged_words =
    delta_round_values * static_cast<int>(sizeof(Unsigned)) * 8 / 32 + 1;

  DeltaPageState<Unsigned> state;
  std::uint32_t staged[staged_words];
  typename BlockScan::TempStorage scan;
};

// Parses the stream header and the block header into `state`. Returns false, in every thread, if
// the page is malformed or outside the profile.
//
// A DELTA_BINARY_PACKED page body is laid out like this:
// stream header:  <block size> <mini-blocks per block> <total value count> <first value (zigzag)>
// block 0:        <min delta (zigzag)> <one bit-width byte per mini-block> <mini-block payloads...>
// block 1:        ...
//
// The supported profile allows only one block per page. This function rejects any page that would
// need more than one block with `unsupported_layout`.
template <typename Unsigned>
__device__ bool parse_delta_header(std::uint8_t const* body,
                                   std::int64_t body_bytes,
                                   std::int32_t num_values,
                                   std::uint32_t* error_flags,
                                   DeltaPageState<Unsigned>& state)
{
  if (threadIdx.x == 0) {
    std::int64_t position         = 0;
    std::uint64_t block_size      = 0;
    std::uint64_t num_miniblocks  = 0;
    std::uint64_t total_count     = 0;
    std::uint64_t first_value     = 0;
    std::uint64_t min_delta       = 0;
    std::uint32_t error           = 0;
    std::int64_t const num_deltas = std::int64_t{num_values} - 1;
    if (!(read_uleb128(body, body_bytes, position, block_size) &&
          read_uleb128(body, body_bytes, position, num_miniblocks) &&
          read_uleb128(body, body_bytes, position, total_count) &&
          read_uleb128(body, body_bytes, position, first_value))) {
      error = static_cast<std::uint32_t>(ParquetDecodeError::malformed_header);
    } else if (static_cast<Unsigned>(first_value) != first_value) {
      // The zigzag code of any value of the type fits in the type's width. A wider code means a
      // malformed page, and narrowing it would turn it into an unrelated value.
      error = static_cast<std::uint32_t>(ParquetDecodeError::malformed_header);
    } else if (total_count != static_cast<std::uint64_t>(num_values)) {
      error = static_cast<std::uint32_t>(ParquetDecodeError::value_count_mismatch);
    } else if (num_deltas > 0) {
      // The profile writes one block per page with 32-value mini-blocks. Several blocks would need
      // a sequential walk over the block headers.
      if (num_miniblocks > static_cast<std::uint64_t>(body_bytes)) {
        error = static_cast<std::uint32_t>(ParquetDecodeError::body_size_mismatch);
      } else if (num_miniblocks == 0 || block_size != num_miniblocks * delta_values_per_miniblock ||
                 static_cast<std::uint64_t>(num_deltas) > block_size) {
        error = static_cast<std::uint32_t>(ParquetDecodeError::unsupported_layout);
      } else if (!read_uleb128(body, body_bytes, position, min_delta)) {
        error = static_cast<std::uint32_t>(ParquetDecodeError::malformed_header);
      } else if (position + static_cast<std::int64_t>(num_miniblocks) > body_bytes) {
        error = static_cast<std::uint32_t>(ParquetDecodeError::body_size_mismatch);
      }
    }
    state.first_value = static_cast<Unsigned>(decode_zigzag(first_value));
    // Unlike the first value, a minimum difference wider than the type is accepted. Differences
    // wrap around in the value type, so narrowing it yields the same values.
    state.min_delta     = static_cast<Unsigned>(decode_zigzag(min_delta));
    state.widths_offset = position;
    state.payload_offset =
      num_deltas > 0 ? position + static_cast<std::int64_t>(num_miniblocks) : position;
    state.payload_end      = state.payload_offset;
    state.is_header_failed = error != 0;
    if (error != 0) { atomicOr(error_flags, error); }
  }
  __syncthreads();
  return !state.is_header_failed;
}

// Decodes every value after the first of a page whose header `parse_delta_header` accepted. The
// first value is `state.first_value`, which the caller handles itself. Each round unpacks a batch
// of differences and adds them to a running sum that starts at the first value and carries across
// rounds, so `consume` receives values rather than differences. In every round each thread calls
// `consume(first_value_idx, values)` once, where `values[item_idx]` is the page's value at index
// `first_value_idx + item_idx`. Entries whose index is at or past `num_values` are padding and must
// be ignored. `consume` runs in all threads, so it may use block-wide primitives. Returns false, in
// every thread, if a problem stopped the decode. On success `state.payload_end` is set.
template <typename Unsigned, typename Consumer>
__device__ bool decode_delta_rounds(std::uint8_t const* body,
                                    std::int64_t body_bytes,
                                    std::int32_t num_values,
                                    std::uint32_t* error_flags,
                                    DeltaStorage<Unsigned>& storage,
                                    Consumer&& consume)
{
  DeltaPageState<Unsigned>& state = storage.state;
  std::int64_t const num_deltas   = std::int64_t{num_values} - 1;
  unsigned int const lane_idx     = threadIdx.x % warp_size;

  // The thread's differences, counted from the start of the round.
  unsigned int const round_delta_idx     = threadIdx.x * delta_items_per_thread;
  unsigned int const round_miniblock_idx = round_delta_idx / delta_values_per_miniblock;
  unsigned int const miniblock_lane_idx  = round_delta_idx % delta_values_per_miniblock;
  std::int64_t payload_bytes             = 0;  // only warp 0 keeps this up to date
  RunningPrefix<Unsigned> prefix{state.first_value};

  for (std::int64_t round_begin = 0; round_begin < num_deltas; round_begin += delta_round_values) {
    if (threadIdx.x < warp_size) {
      // Each lane reads the width bytes of `delta_miniblocks_per_lane` neighbouring mini-blocks.
      // Width bytes of mini-blocks past the last difference may hold anything and have no payload.
      unsigned int widths[delta_miniblocks_per_lane];
      unsigned int lane_bytes = 0;
      bool is_too_wide        = false;
      for (int lane_miniblock = 0; lane_miniblock < delta_miniblocks_per_lane; ++lane_miniblock) {
        unsigned int const miniblock_in_round =
          lane_idx * delta_miniblocks_per_lane + lane_miniblock;
        std::int64_t const miniblock_idx =
          round_begin / delta_values_per_miniblock + miniblock_in_round;
        bool const is_used = miniblock_in_round < delta_miniblocks_per_round &&
                             miniblock_idx * delta_values_per_miniblock < num_deltas;
        unsigned int width = is_used ? body[state.widths_offset + miniblock_idx] : 0u;
        if (width > 8 * sizeof(Unsigned)) {
          is_too_wide = true;
          width       = 0;
        }
        widths[lane_miniblock] = width;
        lane_bytes += delta_miniblock_bytes_per_bit * width;
      }
      // Calculate the scan of `lane_bytes` across the warp.
      unsigned int inclusive_bytes = lane_bytes;
      for (int distance = 1; distance < warp_size; distance <<= 1) {
        unsigned int const earlier = __shfl_up_sync(full_warp_mask, inclusive_bytes, distance);
        if (lane_idx >= static_cast<unsigned int>(distance)) { inclusive_bytes += earlier; }
      }
      // Lane 31's inclusive sum is the total for the whole round. __shfl_sync copies it to every
      // lane.
      unsigned int const round_bytes = __shfl_sync(full_warp_mask, inclusive_bytes, warp_size - 1);
      bool const any_too_wide        = __any_sync(full_warp_mask, is_too_wide);
      unsigned int word_offset       = (inclusive_bytes - lane_bytes) / sizeof(std::uint32_t);
      for (int lane_miniblock = 0; lane_miniblock < delta_miniblocks_per_lane; ++lane_miniblock) {
        unsigned int const miniblock_in_round =
          lane_idx * delta_miniblocks_per_lane + lane_miniblock;
        if (miniblock_in_round < delta_miniblocks_per_round) {
          state.miniblock_word_offsets[miniblock_in_round] = word_offset;
          state.miniblock_widths[miniblock_in_round] =
            static_cast<std::uint8_t>(widths[lane_miniblock]);
        }
        word_offset += widths[lane_miniblock];
      }
      if (lane_idx == 0) {
        std::int64_t const round_begin_byte = state.payload_offset + payload_bytes;
        bool const is_overrun               = round_begin_byte + round_bytes > body_bytes;
        if (any_too_wide) { record_error(error_flags, ParquetDecodeError::bit_width_too_wide); }
        if (is_overrun) { record_error(error_flags, ParquetDecodeError::body_size_mismatch); }
        state.is_round_failed  = any_too_wide || is_overrun;
        state.round_begin_byte = round_begin_byte;
        state.round_bytes      = round_bytes;
      }
      payload_bytes += round_bytes;
    }
    __syncthreads();
    if (state.is_round_failed) { return false; }
    stage_bytes(body + state.round_begin_byte, state.round_bytes, storage.staged);
    __syncthreads();

    std::int64_t const first_delta_idx = round_begin + round_delta_idx;
    std::uint32_t const* miniblock =
      storage.staged + state.miniblock_word_offsets[round_miniblock_idx];
    unsigned int const width = state.miniblock_widths[round_miniblock_idx];
    Unsigned deltas[delta_items_per_thread];
    for (int item_idx = 0; item_idx < delta_items_per_thread; ++item_idx) {
      // Differences wrap around in the value type, as the specification requires.
      deltas[item_idx] = first_delta_idx + item_idx < num_deltas
                           ? static_cast<Unsigned>(
                               state.min_delta + unpack_residual<Unsigned>(
                                                   miniblock, width, miniblock_lane_idx + item_idx))
                           : Unsigned{0};
    }
    Unsigned values[delta_items_per_thread];
    typename DeltaStorage<Unsigned>::BlockScan(storage.scan).InclusiveSum(deltas, values, prefix);
    consume(first_delta_idx + 1, values);
    // The next round overwrites the staged payload, the mini-block table and the scan storage.
    __syncthreads();
  }

  if (threadIdx.x == 0) { state.payload_end = state.payload_offset + payload_bytes; }
  __syncthreads();
  return true;
}

template <typename Value>
__global__ void __launch_bounds__(delta_block_threads)
  delta_binary_packed_kernel(ParquetPageDescriptor const* pages,
                             Value* output,
                             std::uint32_t* error_flags)
{
  using Unsigned = std::make_unsigned_t<Value>;
  __shared__ DeltaStorage<Unsigned> storage;

  ParquetPageDescriptor const page = pages[blockIdx.x];
  if (!parse_delta_header(
        page.body, page.body_bytes, page.num_values, error_flags, storage.state)) {
    return;
  }
  Value* page_output = output + page.first_row;
  if (threadIdx.x == 0 && page.num_values > 0) {
    page_output[0] = static_cast<Value>(storage.state.first_value);
  }
  bool const is_decoded = decode_delta_rounds(
    page.body,
    page.body_bytes,
    page.num_values,
    error_flags,
    storage,
    [&](std::int64_t first_value_idx, Unsigned const(&values)[delta_items_per_thread]) {
      for (int item_idx = 0; item_idx < delta_items_per_thread; ++item_idx) {
        std::int64_t const value_idx = first_value_idx + item_idx;
        if (value_idx < page.num_values) {
          page_output[value_idx] = static_cast<Value>(values[item_idx]);
        }
      }
    });
  if (is_decoded && threadIdx.x == 0 && storage.state.payload_end != page.body_bytes) {
    record_error(error_flags, ParquetDecodeError::body_size_mismatch);
  }
}

// --- DELTA_LENGTH_BYTE_ARRAY --------------------------------------------------------------------
//
// The body is a DELTA_BINARY_PACKED stream of lengths followed by all characters. The kernel
// decodes the lengths as above, scans them a second time into offsets that start at the page's
// first character, and then copies the page's characters into place.

template <typename OffsetType>
__global__ void __launch_bounds__(delta_block_threads)
  delta_length_byte_array_kernel(ParquetPageDescriptor const* pages,
                                 std::int32_t num_pages,
                                 std::int64_t num_rows,
                                 std::int64_t num_chars,
                                 OffsetType* offsets,
                                 char* chars,
                                 std::uint32_t* error_flags)
{
  using OffsetScan = cub::BlockScan<std::int64_t, delta_block_threads, cub::BLOCK_SCAN_WARP_SCANS>;
  __shared__ DeltaStorage<std::uint32_t> storage;
  __shared__ typename OffsetScan::TempStorage offset_scan;
  __shared__ bool is_page_valid;

  std::int32_t const page_idx      = static_cast<std::int32_t>(blockIdx.x);
  ParquetPageDescriptor const page = pages[page_idx];
  bool const is_last_page          = page_idx == num_pages - 1;
  if (!string_page_in_sequence(pages, num_pages, page_idx, num_rows, num_chars)) {
    if (threadIdx.x == 0) { record_error(error_flags, ParquetDecodeError::page_layout_mismatch); }
    return;
  }
  if (!parse_delta_header(
        page.body, page.body_bytes, page.num_values, error_flags, storage.state)) {
    return;
  }

  // Each page writes the offsets of its own strings. The offset that ends the column belongs to no
  // page's strings, so the last page writes it with the end of its last string.
  OffsetType* page_offsets = offsets + page.first_row;
  auto checked_length      = [&](std::uint32_t length) -> std::int64_t {
    // A negative int32 length shows up as a huge unsigned one.
    if (length > max_string_length) {
      record_error(error_flags, ParquetDecodeError::invalid_string_length);
      return 0;
    }
    return length;
  };
  std::uint32_t const raw_first_length = page.num_values > 0 ? storage.state.first_value : 0u;
  std::int64_t const first_length = raw_first_length <= max_string_length ? raw_first_length : 0;
  if (threadIdx.x == 0 && page.num_values > 0) {
    if (raw_first_length > max_string_length) {
      record_error(error_flags, ParquetDecodeError::invalid_string_length);
    }
    page_offsets[0] = static_cast<OffsetType>(page.first_char);
    if (page.num_values > 1 || is_last_page) {
      page_offsets[1] = static_cast<OffsetType>(page.first_char + first_length);
    }
  }
  // An empty last page has no string to end, but must still write the column's end offset.
  if (threadIdx.x == 0 && page.num_values == 0 && is_last_page) {
    page_offsets[0] = static_cast<OffsetType>(page.first_char);
  }

  RunningPrefix<std::int64_t> char_prefix{page.first_char + first_length};
  bool const is_decoded = decode_delta_rounds(
    page.body,
    page.body_bytes,
    page.num_values,
    error_flags,
    storage,
    [&](std::int64_t first_string_idx, std::uint32_t const(&lengths)[delta_items_per_thread]) {
      std::int64_t string_bytes[delta_items_per_thread];
      for (int item_idx = 0; item_idx < delta_items_per_thread; ++item_idx) {
        string_bytes[item_idx] =
          first_string_idx + item_idx < page.num_values ? checked_length(lengths[item_idx]) : 0;
      }
      std::int64_t string_ends[delta_items_per_thread];
      OffsetScan(offset_scan).InclusiveSum(string_bytes, string_ends, char_prefix);
      for (int item_idx = 0; item_idx < delta_items_per_thread; ++item_idx) {
        std::int64_t const string_idx     = first_string_idx + item_idx;
        std::int64_t const end_offset_idx = string_idx + 1;
        if (string_idx < page.num_values && (end_offset_idx < page.num_values || is_last_page)) {
          page_offsets[end_offset_idx] = static_cast<OffsetType>(string_ends[item_idx]);
        }
      }
    });
  if (!is_decoded) { return; }

  std::int64_t const chars_begin = storage.state.payload_end;
  if (threadIdx.x == 0) {
    // Only warp 0 runs the prefix callback, so thread 0 holds the page's last string end.
    std::int64_t const page_chars = char_prefix.running_total - page.first_char;
    is_page_valid                 = true;
    if (page_chars != page.num_chars) {
      record_error(error_flags, ParquetDecodeError::char_count_mismatch);
      is_page_valid = false;
    } else if (chars_begin + page_chars != page.body_bytes) {
      record_error(error_flags, ParquetDecodeError::body_size_mismatch);
      is_page_valid = false;
    }
  }
  __syncthreads();
  if (!is_page_valid) { return; }
  copy_bytes(
    page.body + chars_begin, chars + page.first_char, page.num_chars, threadIdx.x, blockDim.x);
}

// --- PLAIN byte arrays --------------------------------------------------------------------------
//
// Each string is a 4-byte length followed by its bytes, so finding a string means walking past all
// earlier ones. One warp walks one page. The warp stages the page through a shared-memory window
// and every lane walks the lengths there in step, which costs no more than one lane walking them.
// Each lane keeps every 32nd offset, so that the warp writes 32 offsets with one coalesced store.
// A string longer than the window is skipped by restaging the window at the next length. A second
// kernel then copies every string's bytes with one thread per string.

template <typename OffsetType>
__global__ void __launch_bounds__(byte_array_warps_per_block* warp_size)
  plain_byte_array_walk_kernel(ParquetPageDescriptor const* pages,
                               std::int32_t num_pages,
                               std::int64_t num_rows,
                               std::int64_t num_chars,
                               OffsetType* offsets,
                               std::uint32_t* error_flags)
{
  // Words, so that each window is aligned for the word stores of `copy_bytes` and a length reads as
  // two word loads. The extra word keeps the second load inside the array.
  __shared__ std::uint32_t windows[byte_array_warps_per_block][byte_array_window_bytes / 4 + 1];

  unsigned int const warp_idx = threadIdx.x / warp_size;
  unsigned int const lane_idx = threadIdx.x % warp_size;
  std::int32_t const page_idx =
    static_cast<std::int32_t>(blockIdx.x * byte_array_warps_per_block + warp_idx);
  if (page_idx >= num_pages) { return; }
  ParquetPageDescriptor const page = pages[page_idx];
  OffsetType* page_offsets         = offsets + page.first_row;
  std::uint32_t* window            = windows[warp_idx];

  std::uint32_t error = 0;
  if (!string_page_in_sequence(pages, num_pages, page_idx, num_rows, num_chars)) {
    error = static_cast<std::uint32_t>(ParquetDecodeError::page_layout_mismatch);
  } else {
    std::int64_t window_begin  = 0;  // body offset of the staged window
    unsigned int window_offset = 0;  // walk position within the window
    std::int64_t char_end      = page.first_char;
    // Lane `i` holds the offset of string `i` of the current group of 32, so that each group is
    // written with one coalesced store instead of one store per string.
    std::int64_t lane_offset = 0;
    std::int32_t value_idx   = 0;
    while (value_idx < page.num_values && error == 0) {
      window_begin += window_offset;
      window_offset = 0;
      if (window_begin + 4 > page.body_bytes) {
        error = static_cast<std::uint32_t>(ParquetDecodeError::body_size_mismatch);
        break;
      }
      auto const window_bytes = static_cast<unsigned int>(
        std::min<std::int64_t>(byte_array_window_bytes, page.body_bytes - window_begin));
      __syncwarp();
      copy_bytes(page.body + window_begin,
                 reinterpret_cast<char*>(window),
                 window_bytes,
                 lane_idx,
                 warp_size);
      __syncwarp();
      // Walk every length that lies wholly inside the window. The walk position is a 32-bit window
      // offset, which keeps the loop-carried chain short: two shared loads, a funnel shift, an add.
      for (; value_idx < page.num_values && window_offset + 4 <= window_bytes; ++value_idx) {
        std::uint32_t const length = __funnelshift_r(
          window[window_offset / 4], window[window_offset / 4 + 1], 8 * (window_offset % 4));
        if (length > max_string_length) {
          error = static_cast<std::uint32_t>(ParquetDecodeError::invalid_string_length);
          break;
        }
        if (static_cast<unsigned int>(value_idx) % warp_size == lane_idx) {
          lane_offset = char_end;
        }
        if (value_idx % warp_size == warp_size - 1) {
          page_offsets[value_idx - (warp_size - 1) + lane_idx] =
            static_cast<OffsetType>(lane_offset);
        }
        char_end += length;
        window_offset += 4 + length;
      }
    }
    // A string that runs past the body moves the position past it too.
    std::int64_t const position = window_begin + window_offset;
    // The last, partial group. A failed page leaves its offsets undefined anyway.
    std::int32_t const group_begin = page.num_values - page.num_values % warp_size;
    if (error == 0 && group_begin + static_cast<std::int32_t>(lane_idx) < page.num_values) {
      page_offsets[group_begin + lane_idx] = static_cast<OffsetType>(lane_offset);
    }
    if (error == 0 && position != page.body_bytes) {
      error = static_cast<std::uint32_t>(ParquetDecodeError::body_size_mismatch);
    } else if (error == 0 && char_end - page.first_char != page.num_chars) {
      error = static_cast<std::uint32_t>(ParquetDecodeError::char_count_mismatch);
    }
    if (error == 0 && lane_idx == 0 && page_idx == num_pages - 1) {
      page_offsets[page.num_values] = static_cast<OffsetType>(char_end);
    }
  }
  // Every lane walked the same bytes, so every lane holds the same error.
  if (error != 0 && lane_idx == 0) { atomicOr(error_flags, error); }
}

// Copies the bytes of every string of the pages `plain_byte_array_walk_kernel` walked, one thread
// per string. It does nothing if any page failed, since the offsets are then undefined.
template <typename OffsetType>
__global__ void plain_byte_array_copy_kernel(ParquetPageDescriptor const* pages,
                                             std::int32_t num_pages,
                                             std::int64_t num_rows,
                                             OffsetType const* offsets,
                                             char* __restrict__ chars,
                                             std::uint32_t const* error_flags)
{
  if (*error_flags != 0) { return; }
  for (std::int64_t row_idx = std::int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
       row_idx < num_rows;
       row_idx += std::int64_t{gridDim.x} * blockDim.x) {
    // Use binary search to find the page that holds the row.
    std::int32_t low_page  = 0;
    std::int32_t high_page = num_pages - 1;
    while (low_page < high_page) {
      std::int32_t const middle_page = (low_page + high_page + 1) / 2;
      if (pages[middle_page].first_row <= row_idx) {
        low_page = middle_page;
      } else {
        high_page = middle_page - 1;
      }
    }
    ParquetPageDescriptor const& page = pages[low_page];
    std::int64_t const page_row_idx   = row_idx - page.first_row;
    std::int64_t const char_begin     = offsets[row_idx];
    std::int64_t const char_end       = offsets[row_idx + 1];
    // A string follows its own and all earlier length prefixes and all earlier strings' bytes.
    std::uint8_t const* __restrict__ source =
      page.body + 4 * (page_row_idx + 1) + (char_begin - page.first_char);
    for (std::int64_t char_idx = 0; char_idx < char_end - char_begin; ++char_idx) {
      chars[char_begin + char_idx] = static_cast<char>(source[char_idx]);
    }
  }
}

// --- RLE_DICTIONARY codes -----------------------------------------------------------------------
//
// The body is one bit width byte, a bit-packed run header, and the codes packed LSB-first. Each
// thread block decodes one tile of `codes_tile_values` codes of one page. A tile starts on a
// multiple of 8 codes, so its packed bits start on a whole byte.

__global__ void __launch_bounds__(codes_block_threads)
  dictionary_codes_kernel(ParquetPageDescriptor const* pages,
                          std::int32_t tiles_per_page,
                          std::int32_t rows_per_page,
                          std::int32_t dictionary_size,
                          SizeType* codes,
                          std::uint32_t* error_flags)
{
  // A tile of 32-bit codes, plus the word of zero slack `stage_bytes` adds.
  __shared__ std::uint32_t staged[codes_tile_values + 1];
  __shared__ std::int64_t payload_offset;
  __shared__ unsigned int bit_width;
  __shared__ bool is_page_valid;

  std::int32_t const page_idx      = static_cast<std::int32_t>(blockIdx.x) / tiles_per_page;
  std::int32_t const tile_idx      = static_cast<std::int32_t>(blockIdx.x) % tiles_per_page;
  ParquetPageDescriptor const page = pages[page_idx];
  std::int64_t const tile_begin    = std::int64_t{tile_idx} * codes_tile_values;
  // Tile 0 of every page runs even for an empty page, so that each page is checked once.
  if (tile_idx > 0 && tile_begin >= page.num_values) { return; }

  if (threadIdx.x == 0) {
    std::uint32_t error           = 0;
    std::int64_t position         = 1;
    std::uint64_t run_header      = 0;
    unsigned int width            = 0;
    std::int64_t const num_groups = divide_round_up(std::int64_t{page.num_values}, 8);
    if (page.num_values > rows_per_page) {
      error = static_cast<std::uint32_t>(ParquetDecodeError::value_count_mismatch);
    } else if (page.body_bytes < 1) {
      error = static_cast<std::uint32_t>(ParquetDecodeError::malformed_header);
    } else {
      width = page.body[0];
      if (width > 32) {
        error = static_cast<std::uint32_t>(ParquetDecodeError::bit_width_too_wide);
      } else if (!read_uleb128(page.body, page.body_bytes, position, run_header)) {
        error = static_cast<std::uint32_t>(ParquetDecodeError::malformed_header);
      } else if ((run_header & 1) == 0 ||
                 (run_header >> 1) != static_cast<std::uint64_t>(num_groups)) {
        // A run-length run, or a bit-packed run that does not cover the whole page.
        error = static_cast<std::uint32_t>(ParquetDecodeError::unsupported_layout);
      } else if (position + num_groups * width != page.body_bytes) {
        // Each group of 8 codes takes `width` bytes.
        error = static_cast<std::uint32_t>(ParquetDecodeError::body_size_mismatch);
      }
    }
    if (error != 0 && tile_idx == 0) { atomicOr(error_flags, error); }
    is_page_valid  = error == 0;
    bit_width      = width;
    payload_offset = position;
  }
  __syncthreads();
  if (!is_page_valid || tile_begin >= page.num_values) { return; }

  std::int64_t const tile_values =
    std::min<std::int64_t>(codes_tile_values, page.num_values - tile_begin);
  stage_bytes(page.body + payload_offset + tile_begin * bit_width / 8,
              divide_round_up(tile_values * bit_width, 8),
              staged);
  __syncthreads();
  SizeType* tile_codes = codes + page.first_row + tile_begin;
  for (std::int64_t value_idx = threadIdx.x; value_idx < tile_values; value_idx += blockDim.x) {
    std::uint32_t code =
      unpack_bitpacked_residual_i32(staged, bit_width, static_cast<unsigned int>(value_idx));
    if (code >= static_cast<std::uint32_t>(dictionary_size)) {
      record_error(error_flags, ParquetDecodeError::code_out_of_range);
      code = 0;
    }
    tile_codes[value_idx] = static_cast<SizeType>(code);
  }
}

enum class StringPageEncoding { delta_length, plain };

template <typename OffsetType>
ColumnContents decode_string_pages(StringPageEncoding encoding,
                                   ParquetPageDescriptor const* pages,
                                   std::int32_t num_pages,
                                   SizeType num_rows,
                                   std::int64_t num_chars,
                                   ParquetDecodeStatus& status,
                                   cuda::stream_ref stream,
                                   rmm::device_async_resource_ref mr)
{
  rmm::device_uvector<OffsetType> offsets(static_cast<std::size_t>(num_rows) + 1, stream, mr);
  rmm::device_uvector<char> chars(static_cast<std::size_t>(num_chars), stream, mr);
  if (num_pages > 0) {
    if (encoding == StringPageEncoding::delta_length) {
      delta_length_byte_array_kernel<OffsetType>
        <<<num_pages, delta_block_threads, 0, stream.get()>>>(
          pages, num_pages, num_rows, num_chars, offsets.data(), chars.data(), status.data());
    } else {
      plain_byte_array_walk_kernel<OffsetType>
        <<<divide_round_up(num_pages, byte_array_warps_per_block),
           byte_array_warps_per_block * warp_size,
           0,
           stream.get()>>>(pages, num_pages, num_rows, num_chars, offsets.data(), status.data());
      DBCOMPILER_CUDA_TRY(cudaGetLastError());
      if (num_rows > 0) {
        int const copy_blocks = static_cast<int>(
          std::min<SizeType>(divide_round_up(num_rows, byte_array_copy_threads), max_copy_blocks));
        plain_byte_array_copy_kernel<OffsetType>
          <<<copy_blocks, byte_array_copy_threads, 0, stream.get()>>>(
            pages, num_pages, num_rows, offsets.data(), chars.data(), status.data());
      }
    }
    DBCOMPILER_CUDA_TRY(cudaGetLastError());
  }
  // Offsets from a failed page are undefined, and the conversion would follow them.
  status.throw_if_failed(stream);
  return convert_offsets_to_string_column<OffsetType>(
    offsets.data(), chars.data(), num_rows, stream, mr);
}

ColumnContents decode_string_column(StringPageEncoding encoding,
                                    ParquetPageDescriptor const* pages,
                                    std::int32_t num_pages,
                                    SizeType num_rows,
                                    std::int64_t num_chars,
                                    ParquetDecodeStatus& status,
                                    cuda::stream_ref stream,
                                    rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(num_chars >= 0, "string page character count must not be negative");
  DBCOMPILER_EXPECTS(num_pages > 0 || (num_rows == 0 && num_chars == 0),
                     "string rows or characters without pages");
  if (num_chars <= std::numeric_limits<std::int32_t>::max()) {
    return decode_string_pages<std::int32_t>(
      encoding, pages, num_pages, num_rows, num_chars, status, stream, mr);
  }
  return decode_string_pages<std::int64_t>(
    encoding, pages, num_pages, num_rows, num_chars, status, stream, mr);
}

}  // namespace

ParquetDecodeStatus::ParquetDecodeStatus(cuda::stream_ref stream, rmm::device_async_resource_ref mr)
  : flags_(stream, mr)
{ flags_.set_value_to_zero_async(stream); }

void ParquetDecodeStatus::throw_if_failed(cuda::stream_ref stream) const
{
  std::uint32_t const flags = flags_.value(stream);
  if (flags == 0) { return; }
  static constexpr std::pair<ParquetDecodeError, char const*> error_names[] = {
    {ParquetDecodeError::malformed_header, "malformed header"},
    {ParquetDecodeError::value_count_mismatch, "value count mismatch"},
    {ParquetDecodeError::unsupported_layout, "layout outside the vanilla Parquet profile"},
    {ParquetDecodeError::body_size_mismatch, "body size mismatch"},
    {ParquetDecodeError::bit_width_too_wide, "bit width too wide"},
    {ParquetDecodeError::invalid_string_length, "invalid string length"},
    {ParquetDecodeError::char_count_mismatch, "character count mismatch"},
    {ParquetDecodeError::code_out_of_range, "dictionary code out of range"},
    {ParquetDecodeError::page_layout_mismatch, "pages do not cover the output in sequence"},
  };
  std::string message = "Parquet page decode failed:";
  for (auto const& [error, name] : error_names) {
    if ((flags & static_cast<std::uint32_t>(error)) != 0) {
      message += std::string{" ["} + name + "]";
    }
  }
  if (flags == static_cast<std::uint32_t>(ParquetDecodeError::unsupported_layout)) {
    throw NotImplementedError{message};
  }
  throw LogicError{message};
}

template <typename Value>
void decode_delta_binary_packed_pages(ParquetPageDescriptor const* pages,
                                      std::int32_t num_pages,
                                      Value* output,
                                      ParquetDecodeStatus& status,
                                      cuda::stream_ref stream)
{
  static_assert(std::is_same_v<Value, std::int32_t> || std::is_same_v<Value, std::int64_t>);
  if (num_pages == 0) { return; }
  delta_binary_packed_kernel<Value>
    <<<num_pages, delta_block_threads, 0, stream.get()>>>(pages, output, status.data());
  DBCOMPILER_CUDA_TRY(cudaGetLastError());
}

template void decode_delta_binary_packed_pages<std::int32_t>(ParquetPageDescriptor const*,
                                                             std::int32_t,
                                                             std::int32_t*,
                                                             ParquetDecodeStatus&,
                                                             cuda::stream_ref);
template void decode_delta_binary_packed_pages<std::int64_t>(ParquetPageDescriptor const*,
                                                             std::int32_t,
                                                             std::int64_t*,
                                                             ParquetDecodeStatus&,
                                                             cuda::stream_ref);

void decode_dictionary_code_pages(ParquetPageDescriptor const* pages,
                                  std::int32_t num_pages,
                                  std::int32_t rows_per_page,
                                  std::int32_t dictionary_size,
                                  SizeType* codes,
                                  ParquetDecodeStatus& status,
                                  cuda::stream_ref stream)
{
  DBCOMPILER_EXPECTS(rows_per_page > 0, "rows per page must be positive");
  if (num_pages == 0) { return; }
  std::int32_t const tiles_per_page = divide_round_up(rows_per_page, codes_tile_values);
  std::int64_t const num_blocks     = std::int64_t{num_pages} * tiles_per_page;
  DBCOMPILER_EXPECTS(num_blocks <= std::numeric_limits<std::int32_t>::max(),
                     "too many dictionary code tiles for one launch");
  dictionary_codes_kernel<<<static_cast<unsigned int>(num_blocks),
                            codes_block_threads,
                            0,
                            stream.get()>>>(
    pages, tiles_per_page, rows_per_page, dictionary_size, codes, status.data());
  DBCOMPILER_CUDA_TRY(cudaGetLastError());
}

ColumnContents decode_delta_length_byte_array_column(ParquetPageDescriptor const* pages,
                                                     std::int32_t num_pages,
                                                     SizeType num_rows,
                                                     std::int64_t num_chars,
                                                     ParquetDecodeStatus& status,
                                                     cuda::stream_ref stream,
                                                     rmm::device_async_resource_ref mr)
{
  return decode_string_column(
    StringPageEncoding::delta_length, pages, num_pages, num_rows, num_chars, status, stream, mr);
}

ColumnContents decode_plain_byte_array_column(ParquetPageDescriptor const* pages,
                                              std::int32_t num_pages,
                                              SizeType num_rows,
                                              std::int64_t num_chars,
                                              ParquetDecodeStatus& status,
                                              cuda::stream_ref stream,
                                              rmm::device_async_resource_ref mr)
{
  return decode_string_column(
    StringPageEncoding::plain, pages, num_pages, num_rows, num_chars, status, stream, mr);
}

}  // namespace dbcompiler::io
