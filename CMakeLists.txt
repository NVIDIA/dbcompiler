# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

cmake_minimum_required(VERSION 3.21 FATAL_ERROR)

if (NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(dbcompiler LANGUAGES CXX CUDA)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ##################################################################################################
# * compiler options ------------------------------------------------------------------------------

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)

add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Wall>")
add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Werror>")
add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:--compiler-options=-Wall>")
add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:--compiler-options=-Werror>")
add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda>")
add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>")
add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:--generate-line-info>")
add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:--nvvm-version=nvvm-latest>")

# ##################################################################################################
# * dependencies ----------------------------------------------------------------------------------

find_package(rmm CONFIG REQUIRED)
find_package(cudf CONFIG REQUIRED)
find_package(CUDAToolkit REQUIRED)

# LLVM version is pinned to match the bitcode format libNVVM accepts. Bumping LLVM here
# without confirming the installed libNVVM accepts the new bitcode version will break IR
# compatibility at runtime even when the C++ build succeeds.
find_package(LLVM 21.1.0 EXACT REQUIRED CONFIG)
llvm_map_components_to_libnames(DBCOMPILER_LLVM_LIBS core bitwriter support)

# libNVVM is installed alongside the CUDA toolkit but lives under a separate `nvvm/` prefix
# (its own include and lib64 directories) and is not surfaced by find_package(CUDAToolkit).
find_library(NVVM_LIB nvvm REQUIRED
  HINTS $ENV{CONDA_PREFIX}/nvvm/lib64
        ${CUDAToolkit_ROOT}/nvvm/lib64)
find_path(NVVM_INCLUDE_DIR nvvm.h REQUIRED
  HINTS $ENV{CONDA_PREFIX}/nvvm/include
        ${CUDAToolkit_ROOT}/nvvm/include)

include(FetchContent)
FetchContent_Declare(googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG v1.15.2)
FetchContent_MakeAvailable(googletest)

enable_testing()
include(GoogleTest)

# ##################################################################################################
# * targets ---------------------------------------------------------------------------------------

add_library(dbcompiler
  src/catalog.cpp
  src/compression/codec_host.cpp
  src/compression/dictionary.cu
  src/compression/for_bitpack.cu
  src/compression/rle.cu
  src/ltoir_module.cpp
  src/operator/code_container.cpp
  src/operator/filter/filter.cpp
  src/operator/anti_join/anti_join.cpp
  src/operator/inner_join/distinct_key_inner_join.cpp
  src/operator/inner_join/generic_inner_join.cpp
  src/operator/inner_join/helper.cu
  src/operator/global_groupby/global_groupby.cpp
  src/operator/groupby_common/helper.cpp
  src/operator/groupby_common/varlen_gather.cu
  src/operator/join_build/join_build.cpp
  src/operator/join_common/mask_compaction.cu
  src/operator/join_common/routing_shim.cpp
  src/operator/local_groupby/local_groupby.cpp
  src/operator/materialize/materialize.cpp
  src/operator/project/project.cpp
  src/operator/rle_semi_join/rle_semi_join.cpp
  src/operator/semi_join/semi_join.cpp
  src/operator/sort/precompiled_sort.cu
  src/operator/sort/sort.cpp
  src/operator/sort/sort_helper.cu
  src/operator/table_scan/table_scan.cpp
  src/llvm/aggregate_layout.cpp
  src/llvm/column_access.cpp
  src/llvm/expression_compiler.cpp
  src/llvm/filter.cpp
  src/llvm/groupby.cpp
  src/llvm/hash.cpp
  src/llvm/module.cpp
  src/llvm/reduce.cpp
  src/llvm/row_comparator.cpp
  src/llvm/sort.cpp
  src/llvm/table.cpp
  src/llvm/types.cpp
  src/operator/reduce/reduce.cpp
  src/primitive/concatenate.cu
  src/primitive/hash_map.cpp
  src/runtime/compile.cpp
  src/runtime/execute.cpp
  src/runtime/thp_host_memory_resource.cpp
  src/table/null_mask.cu
  src/table/buffer.cpp
  src/table/column.cpp
  src/table/cudf_conversion.cpp
  src/table/pos_list.cu
  src/table/string_conversion.cu
  src/table/table.cpp
  src/types.cpp
  src/utilities/device.cpp
  src/utilities/parquet_loader.cpp
  src/utilities/random.cu
)
target_include_directories(dbcompiler PUBLIC "${CMAKE_CURRENT_LIST_DIR}/include")
target_include_directories(dbcompiler PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
# Expose the project include directory to runtime NVRTC compilation (passed as `-I` in
# ltoir_module.cpp) so JIT sources can include the helper headers under dbcompiler/nvrtc/, such as
# row_hasher.cuh and row_comparator.cuh.
target_compile_definitions(dbcompiler PRIVATE
  DBCOMPILER_JIT_INCLUDE_PATH="${CMAKE_CURRENT_LIST_DIR}/include")
# Treat LLVM and libNVVM headers as SYSTEM so GCC suppresses diagnostics inside third-party
# code and -Werror does not trip on issues outside our control.
target_include_directories(dbcompiler SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS} ${NVVM_INCLUDE_DIR})
target_link_libraries(dbcompiler
  PUBLIC rmm::rmm cudf::cudf CUDA::cudart
  PRIVATE CUDA::nvrtc CUDA::cuda_driver ${DBCOMPILER_LLVM_LIBS} ${NVVM_LIB})
find_library(NVJITLINK_LIB nvJitLink HINTS ${CUDAToolkit_LIBRARY_DIR})
target_link_libraries(dbcompiler PRIVATE ${NVJITLINK_LIB})

# ##################################################################################################
# * pre-compiled LTO IR kernels -------------------------------------------------------------------
#
# These kernels are compiled separately to LTO IR object files that are loaded and linked at
# runtime by the JIT pipeline against the user-supplied predicate / expression sources.

add_library(dbcompiler_ltoir STATIC
  src/operator/anti_join/anti_join_build_right_probe_kernel.cu
  src/operator/filter/filter_kernel.cu
  src/operator/global_groupby/global_groupby_accumulate_kernel.cu
  src/operator/global_groupby/global_groupby_extract_kernel.cu
  src/operator/groupby_common/groupby_init_kernel.cu
  src/operator/inner_join/distinct_key_inner_join_probe_kernel.cu
  src/operator/inner_join/generic_inner_join_kernel.cu
  src/operator/join_build/join_build_kernel.cu
  src/operator/rle_semi_join/rle_semi_join_probe_kernel.cu
  src/operator/semi_join/semi_join_build_left_probe_kernel.cu
  src/operator/semi_join/semi_join_build_right_probe_kernel.cu
  src/operator/local_groupby/local_groupby_accumulate_filtered_kernel.cu
  src/operator/local_groupby/local_groupby_accumulate_unfiltered_kernel.cu
  src/operator/local_groupby/local_groupby_extract_kernel.cu
  src/operator/local_groupby/preagg_aggregate_filtered_kernel.cu
  src/operator/local_groupby/preagg_aggregate_kernel.cu
  src/operator/local_groupby/preagg_mapping_filtered_kernel.cu
  src/operator/local_groupby/preagg_mapping_kernel.cu
  src/operator/local_groupby/preagg_dict_aggregate_kernel.cu
  src/operator/local_groupby/preagg_dict_aggregate_filtered_kernel.cu
  src/operator/reduce/reduce_kernel.cu
  src/operator/reduce/reduce_unfiltered_kernel.cu
  src/operator/sort/sort_kernel.cu
)
target_link_libraries(dbcompiler_ltoir PUBLIC dbcompiler)
set_target_properties(dbcompiler_ltoir PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_compile_options(dbcompiler_ltoir PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-dlto>"
  "$<$<COMPILE_LANGUAGE:CUDA>:--gen-opt-lto>")

# Paths to LTO IR object files (linked at runtime with the JIT-compiled expressions)
# FIXME: The current path is fragile because CMakeFiles/.../*.o is a private CMake build artifact. It works internally, but it is not a great installed/exported interface.
set(FILTER_KERNEL_LTOIR_PATH
  "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/dbcompiler_ltoir.dir/src/operator/filter/filter_kernel.cu.o")
set(REDUCE_FILTERED_KERNEL_LTOIR_PATH
  "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/dbcompiler_ltoir.dir/src/operator/reduce/reduce_kernel.cu.o")
set(REDUCE_UNFILTERED_KERNEL_LTOIR_PATH
  "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/dbcompiler_ltoir.dir/src/operator/reduce/reduce_unfiltered_kernel.cu.o")
set(GROUPBY_INIT_LTOIR_PATH
  "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/dbcompiler_ltoir.dir/src/operator/groupby_common/groupby_init_kernel.cu.o")
set(LOCAL_GROUPBY_ACCUMULATE_FILTERED_LTOIR_PATH
  "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/dbcompiler_ltoir.dir/src/operator/local_groupby/local_groupby_accumulate_filtered_kernel.cu.o")
set(LOCAL_GROUPBY_ACCUMULATE_UNFILTERED_LTOIR_PATH
  "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/dbcompiler_ltoir.dir/src/operator/local_groupby/local_groupby_accumulate_unfiltered_kernel.cu.o")
set(LOCAL_GROUPBY_EXTRACT_LTOIR_PATH
  "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/dbcompiler_ltoir.dir/src/operator/local_groupby/local_groupby_extract_kernel.cu.o")
set(PREAGG_MAPPING_LTOIR_PATH
  "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/dbcompiler_ltoir.dir/src/operator/local_groupby/preagg_mapping_kernel.cu.o")
set(PREAGG_MAPPING_FILTERED_LTOIR_PATH
  "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/dbcompiler_ltoir.dir/src/operator/local_groupby/preagg_mapping_filtered_kernel.cu.o")
set(PREAGG_AGGREGATE_LTOIR_PATH
  "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/dbcompiler_ltoir.dir/src/operator/local_groupby/preagg_aggregate_kernel.cu.o")
set(PREAGG_AGGREGATE_FILTERED_LTOIR_PATH
  "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/dbcompiler_ltoir.dir/src/operator/local_groupby/preagg_aggregate_filtered_kernel.cu.o")
set(PREAGG_DICT_AGGREGATE_LTOIR_PATH
  "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/dbcompiler_ltoir.dir/src/operator/local_groupby/preagg_dict_aggregate_kernel.cu.o")
set(PREAGG_DICT_AGGREGATE_FILTERED_LTOIR_PATH
  "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/dbcompiler_ltoir.dir/src/operator/local_groupby/preagg_dict_aggregate_filtered_kernel.cu.o")
set(GLOBAL_GROUPBY_ACCUMULATE_LTOIR_PATH
  "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/dbcompiler_ltoir.dir/src/operator/global_groupby/global_groupby_accumulate_kernel.cu.o")
set(GLOBAL_GROUPBY_EXTRACT_LTOIR_PATH
  "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/dbcompiler_ltoir.dir/src/operator/global_groupby/global_groupby_extract_kernel.cu.o")
set(JOIN_BUILD_LTOIR_PATH
  "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/dbcompiler_ltoir.dir/src/operator/join_build/join_build_kernel.cu.o")
set(ANTI_JOIN_BUILD_RIGHT_PROBE_LTOIR_PATH
  "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/dbcompiler_ltoir.dir/src/operator/anti_join/anti_join_build_right_probe_kernel.cu.o")
set(SEMI_JOIN_BUILD_RIGHT_PROBE_LTOIR_PATH
  "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/dbcompiler_ltoir.dir/src/operator/semi_join/semi_join_build_right_probe_kernel.cu.o")
set(SEMI_JOIN_BUILD_LEFT_PROBE_LTOIR_PATH
  "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/dbcompiler_ltoir.dir/src/operator/semi_join/semi_join_build_left_probe_kernel.cu.o")
set(RLE_SEMI_JOIN_PROBE_LTOIR_PATH
  "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/dbcompiler_ltoir.dir/src/operator/rle_semi_join/rle_semi_join_probe_kernel.cu.o")
set(DISTINCT_KEY_INNER_JOIN_PROBE_LTOIR_PATH
  "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/dbcompiler_ltoir.dir/src/operator/inner_join/distinct_key_inner_join_probe_kernel.cu.o")
set(GENERIC_INNER_JOIN_PROBE_LTOIR_PATH
  "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/dbcompiler_ltoir.dir/src/operator/inner_join/generic_inner_join_kernel.cu.o")
set(SORT_KERNEL_LTOIR_PATH
  "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/dbcompiler_ltoir.dir/src/operator/sort/sort_kernel.cu.o")

target_compile_definitions(dbcompiler PRIVATE
  FILTER_KERNEL_LTOIR_PATH="${FILTER_KERNEL_LTOIR_PATH}"
  REDUCE_FILTERED_KERNEL_LTOIR_PATH="${REDUCE_FILTERED_KERNEL_LTOIR_PATH}"
  REDUCE_UNFILTERED_KERNEL_LTOIR_PATH="${REDUCE_UNFILTERED_KERNEL_LTOIR_PATH}"
  GROUPBY_INIT_LTOIR_PATH="${GROUPBY_INIT_LTOIR_PATH}"
  LOCAL_GROUPBY_ACCUMULATE_FILTERED_LTOIR_PATH="${LOCAL_GROUPBY_ACCUMULATE_FILTERED_LTOIR_PATH}"
  LOCAL_GROUPBY_ACCUMULATE_UNFILTERED_LTOIR_PATH="${LOCAL_GROUPBY_ACCUMULATE_UNFILTERED_LTOIR_PATH}"
  LOCAL_GROUPBY_EXTRACT_LTOIR_PATH="${LOCAL_GROUPBY_EXTRACT_LTOIR_PATH}"
  PREAGG_MAPPING_LTOIR_PATH="${PREAGG_MAPPING_LTOIR_PATH}"
  PREAGG_MAPPING_FILTERED_LTOIR_PATH="${PREAGG_MAPPING_FILTERED_LTOIR_PATH}"
  PREAGG_AGGREGATE_LTOIR_PATH="${PREAGG_AGGREGATE_LTOIR_PATH}"
  PREAGG_AGGREGATE_FILTERED_LTOIR_PATH="${PREAGG_AGGREGATE_FILTERED_LTOIR_PATH}"
  PREAGG_DICT_AGGREGATE_LTOIR_PATH="${PREAGG_DICT_AGGREGATE_LTOIR_PATH}"
  PREAGG_DICT_AGGREGATE_FILTERED_LTOIR_PATH="${PREAGG_DICT_AGGREGATE_FILTERED_LTOIR_PATH}"
  GLOBAL_GROUPBY_ACCUMULATE_LTOIR_PATH="${GLOBAL_GROUPBY_ACCUMULATE_LTOIR_PATH}"
  GLOBAL_GROUPBY_EXTRACT_LTOIR_PATH="${GLOBAL_GROUPBY_EXTRACT_LTOIR_PATH}"
  JOIN_BUILD_LTOIR_PATH="${JOIN_BUILD_LTOIR_PATH}"
  ANTI_JOIN_BUILD_RIGHT_PROBE_LTOIR_PATH="${ANTI_JOIN_BUILD_RIGHT_PROBE_LTOIR_PATH}"
  SEMI_JOIN_BUILD_RIGHT_PROBE_LTOIR_PATH="${SEMI_JOIN_BUILD_RIGHT_PROBE_LTOIR_PATH}"
  SEMI_JOIN_BUILD_LEFT_PROBE_LTOIR_PATH="${SEMI_JOIN_BUILD_LEFT_PROBE_LTOIR_PATH}"
  RLE_SEMI_JOIN_PROBE_LTOIR_PATH="${RLE_SEMI_JOIN_PROBE_LTOIR_PATH}"
  DISTINCT_KEY_INNER_JOIN_PROBE_LTOIR_PATH="${DISTINCT_KEY_INNER_JOIN_PROBE_LTOIR_PATH}"
  GENERIC_INNER_JOIN_PROBE_LTOIR_PATH="${GENERIC_INNER_JOIN_PROBE_LTOIR_PATH}"
  SORT_KERNEL_LTOIR_PATH="${SORT_KERNEL_LTOIR_PATH}")
add_dependencies(dbcompiler dbcompiler_ltoir)

# ##################################################################################################
# * tests -----------------------------------------------------------------------------------------

add_subdirectory(tests)

# ##################################################################################################
# * benchmark -------------------------------------------------------------------------------------

add_subdirectory(benchmark)

# ##################################################################################################
# * queries ---------------------------------------------------------------------------------------

add_subdirectory(queries)
