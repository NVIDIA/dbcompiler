# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

add_executable(rle_decode_benchmark rle_decode_benchmark.cu)
target_link_libraries(rle_decode_benchmark PRIVATE dbcompiler)


add_executable(hash_partition_benchmark hash_partition_benchmark.cu)
target_link_libraries(hash_partition_benchmark PRIVATE dbcompiler)
target_compile_definitions(hash_partition_benchmark PRIVATE
  DBCOMPILER_BENCHMARK_BUILD_TYPE="$<CONFIG>")

add_executable(groupby_bench groupby_bench.cpp)
set_source_files_properties(groupby_bench.cpp PROPERTIES LANGUAGE CUDA)
target_link_libraries(groupby_bench PRIVATE query_common)

add_executable(join_benchmark join_benchmark.cu)
target_link_libraries(join_benchmark PRIVATE dbcompiler)

add_executable(parquet_page_decode_benchmark parquet_page_decode_benchmark.cu)
target_link_libraries(parquet_page_decode_benchmark PRIVATE dbcompiler)
