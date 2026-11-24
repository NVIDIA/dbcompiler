/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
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
