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

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <memory>

namespace dbcompiler {

/**
 * @brief Replace `col`'s buffers in place with a dictionary-encoded representation.
 *
 * This works by effectively de-duplicating the values in the old column (across
 * fix-len/var-len buffers), and writing the de-dup'ed values, e.g. the dictionary,
 * into the new fix-len/var-len buffers. We then create a new pos_list, which for each
 * old row in the column, instead stores an index into the dictionary.
 * (E.g., this is a form of late materialization).
 *
 * @param[in,out] col    Column to encode in place.
 * @param[in] stream     CUDA stream the gather kernel + allocations run on.
 * @param[in] mr         Device memory resource for the new buffers.
 */
void build_dict(Column* col, rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr);

/**
 * @brief A driver method to execute all the encodings we want, on the table after load,
 * but prior to query execution.
 *
 * Currently, this just does dictionary encoding as per what the schema mandated.
 *
 * @param[in] schema     The table schema.
 * @param[in] table      The input table.
 * @param[in] stream     CUDA stream the gather kernel + allocations run on.
 * @param[in] mr         Device memory resource for the new buffers.
 */
std::unique_ptr<Table> apply_encoding(std::vector<CatalogColumnSchema> const& schema,
                                      std::unique_ptr<Table> table,
                                      rmm::cuda_stream_view stream,
                                      rmm::device_async_resource_ref mr);

}  // namespace dbcompiler
