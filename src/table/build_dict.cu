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

#include <dbcompiler/error.hpp>
#include <dbcompiler/nvrtc/row_comparator.cuh>
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/encode.hpp>
#include <dbcompiler/table/pos_list.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda.h>
#include <cuda/atomic>

#include <cstdint>
#include <memory>
#include <type_traits>
#include <utility>

namespace dbcompiler {

// Follow the design in compressed-processing/include/compproc/dictionary.cuh
// We maintain a hash table (of size cardinality_upper_bound * (1/load_factor)), and a counter,
// in additional state.
//
// On insert, a key is hashed into the table, and we follow the standard hash table process.
// Once we find the correct slot (e.g., either key already exists or we hit an empty_sentinel
// value). If the key already exists, the index position should be recorded there- just read it.
// Else, we CAS the slot to reserved_sentinel value, and then fetchAndAdd() the counter to get
// the next dictionary index. We then proceed to write our key into the fixed/varlen buffers as
// appropriate. Finally, we write the index, however we obtained it, into the pos list buffer.
//
// Since dict encoding is usually used for low-cardinality columns, we should assume that the
// actual hash table update is rare, and mostly we just need to lookup / write the pos list.
// If table build-time probing is done pre-thread, its loads are bound to be uncoalesced I think
// (this could maybe be optimized, depending on the expected probe length, but not worth it
// maybe...)
//
// This function is called at table load, so there shouldn't be an incoming position list
// (for now)?
//
struct build_dict_args_t {
  unsigned n_rows;
  const void* __restrict data;
  const char* __restrict varlen_data;
  uint32_t* __restrict hash_table;
  unsigned n_slots;
  uint32_t* __restrict dict_ctr;
  uint32_t* __restrict dict_varlen_ctr;
  void* __restrict dict_data;
  char* __restrict dict_varlen_data;
  uint32_t* __restrict new_pos_list;
  uint32_t cardinality_upper_bound;
  uint32_t chars_upper_bound;
};

static constexpr uint32_t empty_sentinel    = UINT32_MAX;
static constexpr uint32_t reserved_sentinel = UINT32_MAX - 1;

template <typename fixed_width_t, bool is_string>
__global__ void build_dict_kernel(build_dict_args_t args)
{
  int lin_tidx = blockIdx.x * blockDim.x + threadIdx.x;
  if (lin_tidx >= args.n_rows) { return; }

  using slot_ref = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>;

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
        // build the form nvrtc row comparator expects.
        // ok for now, but repeatedly reads our item to insert.
        void const* lhs_args[] = {dict_data, args.dict_varlen_data};
        void const* rhs_args[] = {data, args.varlen_data};
        matched = string_column_equal(&lhs_args[0], 0, cand_idx, &rhs_args[0], 0, lin_tidx);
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
        unsigned padded_sz = align_varlen_size(slen);
        unsigned new_offs =
          slot_ref{*args.dict_varlen_ctr}.fetch_add(padded_sz, cuda::memory_order_relaxed);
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

void build_dict(Column* col, rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(col->pos_list() == nullptr, "No late materialization supported");
  DBCOMPILER_EXPECTS(col->validity() == nullptr, "No valid mask supported");

  unsigned cardinality_upper_bound = col->num_rows();
  unsigned chars_upper_bound       = col->varlen_size();

  // Load factor 1.0, since the cardinality upper bound is already pessimistic
  unsigned const n_slots = cardinality_upper_bound;
  rmm::device_uvector<uint32_t> hash_table(n_slots, stream, mr);
  DBCOMPILER_CU_TRY(cuMemsetD32Async(
    reinterpret_cast<CUdeviceptr>(hash_table.data()), empty_sentinel, n_slots, stream.value()));

  rmm::device_scalar<uint32_t> dict_ctr(0, stream, mr);
  rmm::device_scalar<uint32_t> dict_varlen_ctr(0, stream, mr);

  unsigned el_size = fixed_element_size(col->type().type_id());
  bool is_string   = col->type().type_id() == DataType::STRING;

  auto new_dict_data =
    std::make_unique<rmm::device_buffer>(cardinality_upper_bound * el_size, stream, mr);
  auto new_varlen   = std::make_unique<rmm::device_buffer>(chars_upper_bound, stream, mr);
  auto new_pos_list = std::make_shared<rmm::device_uvector<uint32_t>>(col->num_rows(), stream, mr);

  build_dict_args_t args = {
    col->num_rows(),
    col->data(),
    static_cast<const char*>(col->varlen()),
    hash_table.data(),
    n_slots,
    dict_ctr.data(),
    dict_varlen_ctr.data(),
    new_dict_data->data(),
    static_cast<char*>(new_varlen->data()),
    new_pos_list->data(),
    cardinality_upper_bound,
    chars_upper_bound,
  };

  constexpr int n_threads = 128;
  int n_ctas              = divide_round_up(col->num_rows(), n_threads);

  if (el_size == 4) {
    build_dict_kernel<uint32_t, false><<<n_ctas, n_threads, 0, stream.value()>>>(args);
  } else if (el_size == 8 && is_string) {
    build_dict_kernel<uint64_t, true><<<n_ctas, n_threads, 0, stream.value()>>>(args);
  } else if (el_size == 8) {
    build_dict_kernel<uint64_t, false><<<n_ctas, n_threads, 0, stream.value()>>>(args);
  } else {
    DBCOMPILER_EXPECTS(false, "Currently only support common types");
  }

  unsigned real_cardinality = dict_ctr.value(stream);
  new_dict_data->resize(real_cardinality * el_size, stream);
  new_dict_data->shrink_to_fit(stream);

  unsigned real_chars = dict_varlen_ctr.value(stream);
  new_varlen->resize(real_chars, stream);
  new_varlen->shrink_to_fit(stream);

  ColumnContents contents = col->release();
  *col                    = Column(contents.type,
                contents.num_rows,
                Buffer{std::move(new_dict_data)},
                Buffer{},
                Buffer{std::move(new_varlen)},
                new_pos_list);
}

}  // namespace dbcompiler
