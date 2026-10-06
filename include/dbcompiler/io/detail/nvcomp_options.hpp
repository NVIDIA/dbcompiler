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

#include <nvcomp/cascaded.h>

namespace dbcompiler::io::detail {

// Keep the writer and the reader's decompression options in agreement.
inline nvcompBatchedCascadedCompressOpts_t cascaded_compress_opts(nvcompType_t data_type)
{
  nvcompBatchedCascadedCompressOpts_t options = nvcompBatchedCascadedCompressDefaultOpts;
  options.common_opts.data_type               = data_type;
  options.common_opts.mode                    = NVCOMP_CASCADED_MODE_ASYMMETRIC;
  // Favor compression ratio for files that are written once and scanned repeatedly.
  options.compression_level = 7;
  return options;
}

inline nvcompBatchedCascadedDecompressOpts_t cascaded_decompress_opts(nvcompType_t data_type)
{
  nvcompBatchedCascadedDecompressOpts_t options = nvcompBatchedCascadedDecompressDefaultOpts;
  options.common_opts                           = cascaded_compress_opts(data_type).common_opts;
  return options;
}

}  // namespace dbcompiler::io::detail
