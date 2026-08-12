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

#include <dbcompiler/table/column.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <memory>

namespace dbcompiler {

/**
 * @brief Standalone buffers produced by dictionary encoding a dense column.
 *
 * `dictionary_values` and `dictionary_varlen` hold the distinct values in dbcompiler's ordinary
 * column representation. `codes` contains one dictionary index per source row. The source column
 * remains unchanged and owns none of these buffers.
 */
struct DictionaryEncoding {
  std::unique_ptr<rmm::device_buffer> dictionary_values;
  std::unique_ptr<rmm::device_buffer> dictionary_varlen;
  rmm::device_uvector<SizeType> codes;
  SizeType cardinality = 0;
};

/**
 * @brief Dictionary-encode a dense column without modifying it.
 *
 * Equal STRING values are compared by content, not by their StringView offsets. The returned codes
 * have one entry per logical source row and index the returned dictionary buffers.
 *
 * @param[in] column Dense, non-null column to encode.
 * @param[in] stream CUDA stream the encoding kernel and allocations use.
 * @param[in] mr     Device memory resource for the returned buffers and scratch storage.
 *
 * @return Independently owned dictionary values, optional varlen storage, codes, and cardinality.
 *
 * @throw LogicError if `column` has a position list, validity mask, or encoded value stream.
 * @throw NotImplementedError if the column's fixed-width representation is not 4 or 8 bytes.
 */
[[nodiscard]] DictionaryEncoding encode_dictionary(Column const& column,
                                                   rmm::cuda_stream_view stream,
                                                   rmm::device_async_resource_ref mr);

/**
 * @brief Replace a column's buffers in place with a dictionary-encoded representation.
 *
 * This works by effectively de-duplicating the values in the old column (across
 * fix-len/var-len buffers), and writing the de-dup'ed values, the dictionary, into the new
 * fix-len/var-len buffers. We then create a new pos_list, which for each old row in the column,
 * instead stores an index into the dictionary.
 *
 * @param[in,out] col    Column to encode in place.
 * @param[in] stream     CUDA stream the gather kernel + allocations run on.
 * @param[in] mr         Device memory resource for the new buffers.
 */
void build_dict(Column* col, rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr);

}  // namespace dbcompiler
