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

#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime.h>

#include <memory>

namespace dbcompiler::groupby {

/**
 * @brief Compacts the variable-length bytes referenced by a column of StringView words into a
 * freshly allocated buffer and rewrites long-string offsets in place.
 *
 * A groupby extract fragment copies StringView words into an output key column, but the words for
 * long strings still point into the source column's (often much larger) varlen buffer. This pass
 * copies only the bytes still reachable from `string_views` into a new buffer and rewrites each
 * long-string offset to index it, so the result no longer borrows the source storage.
 *
 * Each StringView word packs the byte length in bits [15:0] and a payload in bits [63:16]. Strings
 * of at most six bytes keep their characters inline in the payload and are left untouched; longer
 * strings hold a 4-byte-aligned offset into the varlen buffer, and only that offset is rewritten.
 *
 * @param[in,out] string_views   Device array of `num_rows` packed StringView words. Long-string
 *                               offsets must reference `source_varlen` on entry and are rewritten
 *                               to index the returned buffer on exit; inline short strings are
 *                               left unchanged.
 * @param[in]     num_rows       Number of StringView words in `string_views`.
 * @param[in]     source_varlen  Device pointer to the varlen byte buffer that the input
 *                               long-string offsets reference. A null pointer means there is
 *                               nothing to compact.
 * @param[in]     stream         CUDA stream used for all kernels and allocations.
 * @param[in]     mr             Device memory resource for the result and scratch.
 *
 * @return Newly allocated buffer with the compacted varlen bytes, or nullptr when `num_rows` is
 *         zero, `source_varlen` is null, or no row references out-of-line bytes.
 */
[[nodiscard]] std::unique_ptr<rmm::device_buffer> compact_varlen(void* string_views,
                                                                 SizeType num_rows,
                                                                 void const* source_varlen,
                                                                 cudaStream_t stream,
                                                                 rmm::device_async_resource_ref mr);

/**
 * @brief Resolves the compact (chunk, row) references left by a global-groupby extract into
 * finalized StringViews and gathers their out-of-line bytes into one self-contained buffer.
 *
 * A group's representative row may come from any stored chunk, and each chunk keeps its own
 * varlen buffer. A single StringView offset cannot say which chunk's buffer it refers to,
 * and the merged output buffer does not exist yet, so the extract fragment cannot emit a
 * finalized StringView. It instead records a compact (chunk, row) source reference in each
 * output view. This pass dereferences those references through the stored chunks, finalizes
 * short strings in place, copies long-string bytes into a freshly allocated buffer, and
 * rewrites the views into ordinary StringView words that index it.
 *
 * @param[in]     chunk_layouts        Device array of `ColumnLayout` indexed by chunk index.
 * @param[in]     data_slot            Slot holding the string column's StringView words. Every
 *                                     chunk shares it, because the chunks share a schema.
 * @param[in]     varlen_slot          Slot holding the string column's varlen byte heap.
 * @param[in,out] output_views         Device array of `num_rows` words. On entry each word
 *                                     is a compact reference with the chunk index in bits
 *                                     [15:0] and the source row in bits [63:16]; on exit
 *                                     each word is a finalized StringView whose long-string
 *                                     offset indexes the returned buffer.
 * @param[in]     num_rows             Number of output rows (distinct groups).
 * @param[in]     stream               CUDA stream used for all kernels and allocations.
 * @param[in]     mr                   Device memory resource for the result and scratch.
 *
 * @return Newly allocated buffer with the gathered varlen bytes, or nullptr when `num_rows` is
 *         zero or every resolved string is short enough to be stored inline.
 */
[[nodiscard]] std::unique_ptr<rmm::device_buffer> gather_varlen(ColumnLayout const* chunk_layouts,
                                                                unsigned int data_slot,
                                                                unsigned int varlen_slot,
                                                                void* output_views,
                                                                SizeType num_rows,
                                                                cudaStream_t stream,
                                                                rmm::device_async_resource_ref mr);

}  // namespace dbcompiler::groupby
