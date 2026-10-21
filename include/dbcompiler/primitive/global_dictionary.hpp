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

#include <string>
#include <vector>
namespace dbcompiler {
/// Reads only the physical dictionary entries, not the logical row stream.
std::vector<std::string> read_string_dictionary(Column const& column,
                                                rmm::cuda_stream_view stream,
                                                rmm::device_async_resource_ref mr);
/// Builds a dense string column in exactly the supplied entry order.
std::unique_ptr<Column> make_string_dictionary(std::vector<std::string> const& values,
                                               rmm::cuda_stream_view stream,
                                               rmm::device_async_resource_ref mr);
/// Copies a prepared dense dictionary and remaps local codes, retaining the input code codec.
/// The dictionary must be ready to read before this call, including across GPUs.
std::unique_ptr<Column> remap_string_dictionary(Column const& source,
                                                Column const& global_dictionary,
                                                std::vector<SizeType> const& mapping,
                                                rmm::cuda_stream_view stream,
                                                rmm::device_async_resource_ref mr);
/// Extracts dictionary indices as owning dense INT32 values without reading strings.
std::unique_ptr<Column> string_to_ids(Column const& source,
                                      rmm::cuda_stream_view stream,
                                      rmm::device_async_resource_ref mr);
/// Restores an owning dictionary string column with plain positions, rejecting invalid IDs.
std::unique_ptr<Column> ids_to_strings(Column& indices,
                                       Column const& dictionary,
                                       rmm::cuda_stream_view stream,
                                       rmm::device_async_resource_ref mr);
}  // namespace dbcompiler
