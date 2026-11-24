/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <dbcompiler/table/column.hpp>

#include <string>
#include <vector>
namespace dbcompiler {
/// Reads only the physical dictionary entries, not the logical row stream.
std::vector<std::string> read_string_dictionary(Column const& column,
                                                cuda::stream_ref stream,
                                                rmm::device_async_resource_ref mr);
/// Builds a dense string column in exactly the supplied entry order.
std::unique_ptr<Column> make_string_dictionary(std::vector<std::string> const& values,
                                               cuda::stream_ref stream,
                                               rmm::device_async_resource_ref mr);
/// Copies a prepared dense dictionary and remaps local codes, retaining the input code codec.
/// The dictionary must be ready to read before this call, including across GPUs.
std::unique_ptr<Column> remap_string_dictionary(Column const& source,
                                                Column const& global_dictionary,
                                                std::vector<SizeType> const& mapping,
                                                cuda::stream_ref stream,
                                                rmm::device_async_resource_ref mr);
/// Extracts dictionary indices as owning dense INT32 values without reading strings.
std::unique_ptr<Column> string_to_ids(Column const& source,
                                      cuda::stream_ref stream,
                                      rmm::device_async_resource_ref mr);
/// Restores an owning dictionary string column with plain positions, rejecting invalid IDs.
std::unique_ptr<Column> ids_to_strings(Column& indices,
                                       Column const& dictionary,
                                       cuda::stream_ref stream,
                                       rmm::device_async_resource_ref mr);
}  // namespace dbcompiler
