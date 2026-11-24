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

#include <dbcompiler/compression/dictionary.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/nvrtc/row_comparator.cuh>
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/pos_list.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/helper.hpp>
#include <dbcompiler/utilities/memory.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda.h>
#include <cuda/atomic>

#include <cstdint>
#include <memory>
#include <utility>

namespace dbcompiler {

// We maintain a hash table (of size cardinality_upper_bound * (1/load_factor)), and a counter,
// in additional state.
//
// On insert, a key is hashed into the table, and we follow the standard hash table process.
// Once we find the correct slot (e.g., either key already exists or we hit an empty_sentinel
// value). If the key already exists, the index position should be recorded there- just read it.
// Else, we CAS the slot to reserved_sentinel value, and then fetchAndAdd() the counter to get
// the next dictionary index. We then proceed to write our key into the fixed/varlen buffers as
// appropriate. Finally, we write the index, however we obtained it, into the pos list buffer.

struct build_dict_args_t {
  unsigned n_rows;
  const void* __restrict data;
  const char* __restrict varlen_data;
  uint32_t* __restrict hash_table;
  unsigned long long n_slots;
  uint32_t* __restrict dict_ctr;
  unsigned long long* __restrict dict_varlen_ctr;
  void* __restrict dict_data;
  char* __restrict dict_varlen_data;
  uint32_t* __restrict new_pos_list;
  uint32_t cardinality_upper_bound;
  unsigned long long chars_upper_bound;
};

static constexpr uint32_t empty_sentinel    = UINT32_MAX;
static constexpr uint32_t reserved_sentinel = UINT32_MAX - 1;

template <typename fixed_width_t, bool is_string>
__global__ void build_dict_kernel(build_dict_args_t args)
{
  int lin_tidx = blockIdx.x * blockDim.x + threadIdx.x;
  if (lin_tidx >= args.n_rows) { return; }

  using slot_ref       = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>;
  using byte_count_ref = cuda::atomic_ref<unsigned long long, cuda::thread_scope_device>;

  const fixed_width_t* data = static_cast<const fixed_width_t*>(args.data);
  fixed_width_t* dict_data  = static_cast<fixed_width_t*>(args.dict_data);

  fixed_width_t read_val = data[lin_tidx];
  unsigned hash;
  if constexpr (is_string) {
    hash = xxhash32_string(static_cast<unsigned long long>(read_val), args.varlen_data, 0u);
  } else {
    hash = xxhash32(static_cast<unsigned long long>(read_val), 0u);
  }

  size_t p = hash % args.n_slots;
  uint32_t match_idx;
  while (true) {
    // acquire semantics ensure, that subsequent writes cannot be ordered before this.
    // e.g., we don't see things from the future.
    uint32_t cand_idx = slot_ref{args.hash_table[p]}.load(cuda::memory_order_acquire);

    bool is_reserved = cand_idx == reserved_sentinel;
    bool is_empty    = cand_idx == empty_sentinel;
    if (!is_empty && !is_reserved) {
      // check the value here.
      // note this is always safe, since this table is insert-only.

      // Need a general comparison here.
      bool matched;
      if (is_string) {
        // Both sides are already resolved pointers here, so compare the StringView words directly
        // rather than routing through a column-indexed wrapper.
        matched = string_view_equal(static_cast<unsigned long long>(dict_data[cand_idx]),
                                    args.dict_varlen_data,
                                    static_cast<unsigned long long>(read_val),
                                    args.varlen_data);
      } else {
        matched = dict_data[cand_idx] == read_val;
      }

      if (matched) {
        // our value already exists.
        match_idx = cand_idx;
        break;
      } else {
        p = (p + 1) % args.n_slots;
      }
    } else if (is_reserved) {
      // spin until the writer commits, since it could be our value.
      continue;
    } else {
      // we now need to claim this slot.
      uint32_t expected = empty_sentinel;
      if (!slot_ref{args.hash_table[p]}.compare_exchange_strong(
            expected, reserved_sentinel, cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
        continue;
      }

      // now it is in reserved state, we can safely write it.
      match_idx = slot_ref{*args.dict_ctr}.fetch_add(1u, cuda::memory_order_relaxed);
      assert(match_idx < args.cardinality_upper_bound);

      unsigned slen;
      if (is_string && (slen = string_length(read_val)) > short_string_inline_max_len) {
        // varlen data to write.
        unsigned long long const padded_sz = align_varlen_size(slen);
        unsigned long long const new_offs =
          byte_count_ref{*args.dict_varlen_ctr}.fetch_add(padded_sz, cuda::memory_order_relaxed);
        assert(new_offs + padded_sz <= args.chars_upper_bound);

        fixed_width_t new_offs_f = new_offs;
        dict_data[match_idx]     = make_string_view(slen, new_offs_f);
        fixed_width_t old_offs   = string_offset(read_val);

        for (unsigned j = 0; j < padded_sz; ++j) {
          args.dict_varlen_data[new_offs + j] = args.varlen_data[old_offs + j];
        }
      } else {
        dict_data[match_idx] = read_val;
      }

      // the write to slots is like a lock-release, we are publishing these changes.
      slot_ref{args.hash_table[p]}.store(match_idx, cuda::memory_order_release);
      break;
    }
  }

  // now we know the encoding.
  args.new_pos_list[lin_tidx] = match_idx;
}

DictionaryEncoding encode_dictionary(Column const& column,
                                     cuda::stream_ref stream,
                                     rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(column.pos_list() == nullptr,
                     "encode_dictionary: position lists are not supported");
  DBCOMPILER_EXPECTS(column.validity() == nullptr,
                     "encode_dictionary: validity masks are not supported");
  DBCOMPILER_EXPECTS(column.data_spec().is_plain(),
                     "encode_dictionary: the value stream must be plain");
  DBCOMPILER_EXPECTS(
    column.varlen_size() <= (1ULL << 48),
    "encode_dictionary: string varlen storage exceeds the 48-bit StringView offset range",
    NotImplementedError);

  SizeType const cardinality_upper_bound = column.num_rows();
  // StringView offsets are 48-bit, so byte counts must not truncate at 4 GiB.
  unsigned long long const chars_upper_bound = column.varlen_size();
  unsigned int const element_width           = fixed_element_size(column.type().type_id());
  bool const is_string                       = column.type().type_id() == DataType::STRING;

  DBCOMPILER_EXPECTS(element_width == 4 || element_width == 8,
                     "encode_dictionary: only 4-byte and 8-byte values are supported",
                     NotImplementedError);

  if (column.num_rows() == 0) {
    auto dictionary_values = std::make_unique<rmm::device_buffer>(0, stream, mr);
    auto dictionary_varlen = std::make_unique<rmm::device_buffer>(0, stream, mr);
    rmm::device_uvector<SizeType> codes(0, stream, mr);
    return {std::move(dictionary_values), std::move(dictionary_varlen), std::move(codes), 0};
  }

  auto dictionary_values = std::make_unique<rmm::device_buffer>(
    static_cast<std::size_t>(cardinality_upper_bound) * element_width, stream, mr);
  auto dictionary_varlen = std::make_unique<rmm::device_buffer>(chars_upper_bound, stream, mr);
  rmm::device_uvector<SizeType> codes(column.num_rows(), stream, mr);

  // Load factor at most 0.5. Linear probing slows down sharply as the table fills, and a column
  // whose values are all distinct reaches the upper bound.
  unsigned long long const n_slots = 2ULL * cardinality_upper_bound;
  rmm::device_uvector<uint32_t> hash_table(n_slots, stream, mr);
  DBCOMPILER_CU_TRY(cuMemsetD32Async(
    reinterpret_cast<CUdeviceptr>(hash_table.data()), empty_sentinel, n_slots, stream.get()));

  rmm::device_scalar<uint32_t> dict_ctr = zeroed_device_scalar<uint32_t>(stream, mr);
  rmm::device_scalar<unsigned long long> dict_varlen_ctr =
    zeroed_device_scalar<unsigned long long>(stream, mr);

  build_dict_args_t args = {
    column.num_rows(),
    column.data(),
    static_cast<char const*>(column.varlen()),
    hash_table.data(),
    n_slots,
    dict_ctr.data(),
    dict_varlen_ctr.data(),
    dictionary_values->data(),
    static_cast<char*>(dictionary_varlen->data()),
    codes.data(),
    cardinality_upper_bound,
    chars_upper_bound,
  };

  constexpr int block_size = 128;
  int const num_blocks     = divide_round_up(column.num_rows(), block_size);

  if (element_width == 4) {
    build_dict_kernel<uint32_t, false><<<num_blocks, block_size, 0, stream.get()>>>(args);
  } else if (is_string) {
    build_dict_kernel<uint64_t, true><<<num_blocks, block_size, 0, stream.get()>>>(args);
  } else {
    build_dict_kernel<uint64_t, false><<<num_blocks, block_size, 0, stream.get()>>>(args);
  }

  SizeType const cardinality = dict_ctr.value(stream);
  dictionary_values->resize(static_cast<std::size_t>(cardinality) * element_width, stream);
  dictionary_values->shrink_to_fit(stream);

  unsigned long long const dictionary_varlen_bytes = dict_varlen_ctr.value(stream);
  dictionary_varlen->resize(dictionary_varlen_bytes, stream);
  dictionary_varlen->shrink_to_fit(stream);

  return {
    std::move(dictionary_values), std::move(dictionary_varlen), std::move(codes), cardinality};
}

void build_dict(Column* col, cuda::stream_ref stream, rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(col != nullptr, "build_dict: column must not be null");
  DictionaryEncoding encoding = encode_dictionary(*col, stream, mr);

  ColumnContents contents = col->release();
  *col                    = Column(contents.type,
                                   contents.num_rows,
                                   Buffer{std::move(encoding.dictionary_values)},
                                   Buffer{},
                                   Buffer{std::move(encoding.dictionary_varlen)},
                                   PositionList::from_device_uvector(std::move(encoding.codes)));
}

}  // namespace dbcompiler
