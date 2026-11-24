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

if (SKBUILD)
  # The static dbcompiler library links into the Python shared extension module, so every object
  # must be position-independent.
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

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

# The NVCOMP-parquet scan pulls in thrift and an out-of-tree nvCOMP 6.0 package, so it is
# opt-in; when disabled, Catalog::register_file_table throws NotImplementedError.
option(DBCOMPILER_ENABLE_PARQUET
       "Build the NVCOMP-parquet streaming scan (requires thrift and DBCOMPILER_NVCOMP_ROOT)" OFF)

if(DBCOMPILER_ENABLE_PARQUET)
  # Thrift supplies the TCompactProtocol used to parse the footers and page headers of
  # NVCOMP-encoded parquet files, plus the `thrift` compiler that generates the C++ bindings from
  # the vendored thrift/parquet.thrift. Provides the thrift::thrift imported target and the
  # THRIFT_COMPILER variable.
  find_package(Thrift CONFIG REQUIRED)
  if(NOT THRIFT_COMPILER)
    find_program(THRIFT_COMPILER thrift REQUIRED)
  endif()

  # Google's Snappy implementation on the host for parquet_writer.
  find_package(Snappy CONFIG REQUIRED)

  # cuDF still uses nvCOMP 5. Link our nvCOMP 6 codecs statically and hide their symbols so neither
  # version can interpose on the other's ABI. This also works when Python has already loaded cuDF.
  # Link cuDF's shared nvCOMP dependency explicitly so its references resolve to visible v5 symbols
  # instead of the hidden v6 definitions when the final executable or module is linked.
  # Use a separate target because cuDF's v5 package owns the nvcomp:: namespace.
  set(DBCOMPILER_NVCOMP_ROOT "$ENV{DBCOMPILER_NVCOMP_ROOT}" CACHE PATH
      "nvCOMP 6.0 CUDA package directory containing include/ and lib/")
  if(NOT DBCOMPILER_NVCOMP_ROOT)
    message(FATAL_ERROR
      "DBCOMPILER_ENABLE_PARQUET is ON but DBCOMPILER_NVCOMP_ROOT is not set. Pass "
      "-DDBCOMPILER_NVCOMP_ROOT=/path/to/nvcomp-linux-x86_64-6.0.0/cuda13 (or set the "
      "environment variable) pointing at the nvCOMP 6.0 CUDA package.")
  endif()
  foreach(required_file include/nvcomp/version.h include/nvcomp/cascaded.h lib/libnvcomp_static.a)
    if(NOT EXISTS "${DBCOMPILER_NVCOMP_ROOT}/${required_file}")
      message(FATAL_ERROR "nvCOMP 6.0 package is missing ${DBCOMPILER_NVCOMP_ROOT}/${required_file}")
    endif()
  endforeach()
  file(STRINGS "${DBCOMPILER_NVCOMP_ROOT}/include/nvcomp/version.h" nvcomp_version_defines
       REGEX "^#define NVCOMP_VER_(MAJOR|MINOR) ")
  if(NOT "#define NVCOMP_VER_MAJOR 6" IN_LIST nvcomp_version_defines OR
     NOT "#define NVCOMP_VER_MINOR 0" IN_LIST nvcomp_version_defines)
    message(FATAL_ERROR "DBCOMPILER_NVCOMP_ROOT must point to an nvCOMP 6.0 CUDA package")
  endif()
  # cuDF links nvCOMP privately and does not export it to consumers, so find its v5 package here.
  find_package(nvcomp 5 CONFIG REQUIRED)
  add_library(dbcompiler_nvcomp STATIC IMPORTED)
  set_target_properties(dbcompiler_nvcomp PROPERTIES
    IMPORTED_LOCATION "${DBCOMPILER_NVCOMP_ROOT}/lib/libnvcomp_static.a"
    INTERFACE_LINK_LIBRARIES "CUDA::cudart_static;nvcomp::nvcomp"
    INTERFACE_LINK_OPTIONS "LINKER:--exclude-libs,libnvcomp_static.a")
endif()

# The NIXL buffer transport reads buffers that other processes have registered, for multi-node
# execution. It is opt-in. scripts/build_nixl.sh builds NIXL from source and installs it under the
# conda environment, which is where DBCOMPILER_NIXL_ROOT points by default.
option(DBCOMPILER_ENABLE_NIXL "Build the NIXL buffer transport (requires NIXL 1.5)" OFF)
set(DBCOMPILER_NIXL_ROOT "$ENV{CONDA_PREFIX}/nixl" CACHE PATH "NIXL installation prefix")

if(DBCOMPILER_ENABLE_NIXL)
  find_path(NIXL_INCLUDE_DIR nixl.h REQUIRED PATHS "${DBCOMPILER_NIXL_ROOT}/include"
            NO_DEFAULT_PATH)
  find_library(NIXL_LIB nixl REQUIRED PATHS "${DBCOMPILER_NIXL_ROOT}/lib" NO_DEFAULT_PATH)
  # The descriptor list classes of NIXL's agent API live in a companion library.
  find_library(NIXL_BUILD_LIB nixl_build REQUIRED PATHS "${DBCOMPILER_NIXL_ROOT}/lib"
               NO_DEFAULT_PATH)
  get_filename_component(NIXL_LIBRARY_DIR "${NIXL_LIB}" DIRECTORY)
endif()

# LLVM version is pinned to match the bitcode format libNVVM accepts. Bumping LLVM here
# without confirming the installed libNVVM accepts the new bitcode version will break IR
# compatibility at runtime even when the C++ build succeeds.
find_package(LLVM 21.1.0 EXACT REQUIRED CONFIG)
llvm_map_components_to_libnames(DBCOMPILER_LLVM_LIBS core bitwriter support)

# Whether to enable the CPU backend. The CPU backend's host kernels are compiled by clang.
option(DBCOMPILER_ENABLE_CPU_BACKEND
       "Build the CPU backend's host kernels (requires clang of the same major version as LLVM)" OFF)

# libNVVM is installed alongside the CUDA toolkit but lives under a separate `nvvm/` prefix
# (its own include and lib64 directories) and is not surfaced by find_package(CUDAToolkit).
find_library(NVVM_LIB nvvm REQUIRED
  HINTS $ENV{CONDA_PREFIX}/nvvm/lib64
        ${CUDAToolkit_ROOT}/nvvm/lib64)
find_path(NVVM_INCLUDE_DIR nvvm.h REQUIRED
  HINTS $ENV{CONDA_PREFIX}/nvvm/include
        ${CUDAToolkit_ROOT}/nvvm/include)

# Tests, benchmarks, and query binaries are for the development build only; scikit-build-core
# (SKBUILD) builds just the library and the Python extension.
if (NOT SKBUILD)
  include(FetchContent)
  FetchContent_Declare(googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.15.2)
  FetchContent_MakeAvailable(googletest)

  enable_testing()
  include(GoogleTest)
endif()

# ##################################################################################################
# * targets ---------------------------------------------------------------------------------------

# NVCOMP-parquet-only sources; empty when the feature is disabled. The corresponding public
# headers are dependency-free and always usable.
set(dbcompiler_parquet_sources "")
if(DBCOMPILER_ENABLE_PARQUET)
  # Generate the Parquet thrift C++ bindings (parquet_types.{h,cpp}) from the vendored,
  # nvcomp-extended thrift definition at build time.
  set(thrift_gen_dir "${CMAKE_CURRENT_BINARY_DIR}/thrift_gen")
  set(thrift_input "${CMAKE_CURRENT_LIST_DIR}/thrift/parquet.thrift")
  set(thrift_gen_sources "${thrift_gen_dir}/parquet_types.cpp")
  set(thrift_gen_headers "${thrift_gen_dir}/parquet_types.h")
  add_custom_command(
    OUTPUT ${thrift_gen_sources} ${thrift_gen_headers}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${thrift_gen_dir}
    COMMAND ${THRIFT_COMPILER} --gen cpp -out ${thrift_gen_dir} ${thrift_input}
    DEPENDS ${thrift_input}
    COMMENT "Generating Parquet thrift C++ bindings from ${thrift_input}"
    VERBATIM)
  list(APPEND dbcompiler_parquet_sources
    ${thrift_gen_sources}
    src/io/nvcomp_parquet.cpp
    src/io/vanilla_parquet.cpp
    src/operator/parquet_scan/parquet_scan.cpp)
endif()

# NIXL-only sources; empty when the transport is disabled.
set(dbcompiler_nixl_sources "")
if(DBCOMPILER_ENABLE_NIXL)
  list(APPEND dbcompiler_nixl_sources src/runtime/nixl_transport.cpp)
endif()

add_library(dbcompiler
  ${dbcompiler_parquet_sources}
  ${dbcompiler_nixl_sources}
  src/catalog.cpp
  src/codegen/access_plan.cpp
  src/codegen/fragment_builder.cpp
  src/codegen/slot_map.cpp
  src/compression/codec_spec.cpp
  src/compression/column_encoding.cpp
  src/compression/decode.cpp
  src/compression/delta_bitpack.cu
  src/compression/dictionary.cu
  src/compression/encoded_sequence.cpp
  src/compression/for_bitpack.cu
  src/compression/linear.cu
  src/compression/materialization_plan.cpp
  src/compression/rle.cu
  src/io/io_cache.cpp
  src/io/parquet_page_decode.cu
  src/io/parquet_page_encode.cpp
  src/io/read.cpp
  src/ltoir_module.cpp
  src/operator/code_container.cpp
  src/operator/string_id_mapping/string_id_mapping.cpp
  src/operator/preload_columns.cpp
  src/operator/filter/filter.cpp
  src/operator/anti_join/anti_join.cpp
  src/operator/inner_join/distinct_key_inner_join.cpp
  src/operator/inner_join/generic_inner_join.cpp
  src/operator/inner_join/probe_output.cpp
  src/operator/outer_join/outer_join.cpp
  src/operator/global_groupby/global_groupby.cpp
  src/operator/global_groupby/rle_run_aggregate.cpp
  src/operator/group_join/preaggregated_group_join.cpp
  src/operator/group_join/group_join.cpp
  src/operator/groupby_common/helper.cpp
  src/operator/groupby_common/varlen_gather.cu
  src/operator/join_build/join_build.cpp
  src/operator/join_build/bloom_partition.cu
  src/operator/join_common/block_offsets_scan.cu
  src/operator/join_common/mask_compaction.cu
  src/operator/join_common/merged_mask_emit.cpp
  src/operator/join_common/routing_shim.cpp
  src/operator/local_groupby/local_groupby.cpp
  src/operator/materialize/materialize.cpp
  src/operator/materialize/reusable_materialize.cpp
  src/operator/exchange/exchange.cpp
  src/operator/shuffle/partition_materialization.cu
  src/operator/shuffle/shuffle.cpp
  src/operator/project/project.cpp
  src/operator/rle_inner_join/rle_distinct_key_inner_join.cpp
  src/operator/rle_semi_join/rle_semi_join.cpp
  src/operator/semi_join/semi_join.cpp
  src/operator/singleton_join/singleton_join.cpp
  src/operator/sort/precompiled_sort.cu
  src/operator/sort/sort.cpp
  src/operator/sort/sort_helper.cu
  src/operator/table_scan/cached_table_scan.cpp
  src/operator/table_scan/table_scan.cpp
  src/plan/aggregate.cpp
  src/plan/project.cpp
  src/plan/tma_preload.cpp
  src/llvm/aggregate_common.cpp
  src/llvm/aggregate_layout.cpp
  src/llvm/column_access.cpp
  src/llvm/expression_compiler.cpp
  src/llvm/string_match.cpp
  src/llvm/filter.cpp
  src/llvm/group_join.cpp
  src/llvm/groupby.cpp
  src/llvm/hash.cpp
  src/llvm/join.cpp
  src/llvm/module.cpp
  src/llvm/project.cpp
  src/llvm/reduce.cpp
  src/llvm/row_comparator.cpp
  src/llvm/sort.cpp
  src/llvm/table.cpp
  src/llvm/types.cpp
  src/operator/reduce/reduce.cpp
  src/primitive/concatenate.cu
  src/primitive/global_dictionary.cu
  src/primitive/hash_map.cpp
  src/runtime/jit_compile_service.cpp
  src/runtime/driver.cpp
  src/runtime/query_execution.cpp
  src/runtime/run_placement.cpp
  src/runtime/execute.cpp
  src/runtime/fabric_memory_resource.cpp
  src/runtime/gpu_runtime.cpp
  src/runtime/cluster_control_plane.cpp
  src/runtime/cluster_exchange.cpp
  src/runtime/cluster_runtime.cpp
  src/runtime/cuda_transport.cpp
  src/runtime/cuda_exchange.cpp
  src/runtime/local_publications.cpp
  src/runtime/exchange_blueprints.cpp
  src/runtime/numa_node_runtime.cpp
  src/runtime/scan_work_queue.cpp
  src/utilities/cpu_affinity.cpp
  src/runtime/concrete_operator_blueprints.cpp
  src/runtime/plan_lowering.cpp
  src/runtime/thp_host_memory_resource.cpp
  src/runtime/topology.cpp
  src/runtime/memory_location.cpp
  src/table/null_mask.cu
  src/table/buffer.cpp
  src/table/column.cpp
  src/table/column_materialization.cu
  src/table/cudf_conversion.cpp
  src/runtime/device_input_cache.cpp
  src/table/pos_list.cu
  src/table/string_conversion.cu
  src/table/table.cpp
  src/types.cpp
  src/utilities/cuda_event.cpp
  src/utilities/device.cpp
  src/utilities/memory.cu
  src/utilities/parse.cpp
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
if(DBCOMPILER_ENABLE_PARQUET)
  # PUBLIC so consumers (queries, tests) can compile their NVCOMP-parquet code paths behind
  # `#ifdef DBCOMPILER_ENABLE_PARQUET`.
  target_compile_definitions(dbcompiler PUBLIC DBCOMPILER_ENABLE_PARQUET)
  # The vendored-nvcomp headers must shadow the conda nvcomp headers that arrive through cudf's
  # include directories: a plain -I is searched ahead of the imported targets' -isystem dirs.
  target_include_directories(dbcompiler BEFORE PRIVATE "${DBCOMPILER_NVCOMP_ROOT}/include")
  # The generated thrift headers are included as system headers so thrift's own codegen does not
  # trip the project's -Wall -Werror; the generated .cpp is compiled with warnings disabled for
  # the same reason.
  target_include_directories(dbcompiler SYSTEM PRIVATE "${thrift_gen_dir}")
  set_source_files_properties(${thrift_gen_sources} PROPERTIES COMPILE_OPTIONS "-w")
  target_link_libraries(dbcompiler PRIVATE thrift::thrift dbcompiler_nvcomp Snappy::snappy)

  # Companion tool that re-encodes standard parquet files into the NVCOMP-parquet layout the
  # streaming scan reads, so this repo owns both sides of the format.
  add_executable(parquet_writer src/io/parquet_writer.cpp)
  target_include_directories(parquet_writer SYSTEM PRIVATE "${thrift_gen_dir}")
  target_include_directories(parquet_writer BEFORE PRIVATE "${DBCOMPILER_NVCOMP_ROOT}/include")
  target_link_libraries(parquet_writer PRIVATE dbcompiler thrift::thrift dbcompiler_nvcomp
                                               Snappy::snappy)
endif()
if(DBCOMPILER_ENABLE_NIXL)
  # PUBLIC so that tests can compile their NIXL code paths behind `#ifdef DBCOMPILER_ENABLE_NIXL`.
  # NIXL's own headers stay private to the transport's source file.
  target_compile_definitions(dbcompiler PUBLIC DBCOMPILER_ENABLE_NIXL)
  target_include_directories(dbcompiler SYSTEM PRIVATE "${NIXL_INCLUDE_DIR}")
  target_link_libraries(dbcompiler PRIVATE ${NIXL_LIB} ${NIXL_BUILD_LIB})
  # libnixl needs further libraries from its own directory. The conda toolchain's linker does not
  # search a library's RPATH for them, so every consumer names the directory explicitly.
  target_link_options(dbcompiler INTERFACE "LINKER:-rpath-link,${NIXL_LIBRARY_DIR}")
endif()
target_link_libraries(dbcompiler
  PUBLIC rmm::rmm cudf::cudf CUDA::cudart
  PRIVATE CUDA::nvrtc CUDA::cuda_driver CUDA::nvml CUDA::nvptxcompiler_static ${DBCOMPILER_LLVM_LIBS}
          ${NVVM_LIB})
find_library(NVJITLINK_LIB nvJitLink HINTS ${CUDAToolkit_LIBRARY_DIR})
target_link_libraries(dbcompiler PRIVATE ${NVJITLINK_LIB})

# ##################################################################################################
# * pre-compiled kernels ----------------------------------------------------------------------
#
# These kernels are compiled into both LTO IR and relocatable-SASS objects. The runtime JIT selects
# the representation matching its link mode and combines it with user-supplied expressions.

set(DBCOMPILER_KERNEL_SOURCES
  src/operator/anti_join/anti_join_build_right_probe_kernel.cu
  src/operator/filter/filter_kernel.cu
  src/operator/global_groupby/global_groupby_accumulate_kernel.cu
  src/operator/global_groupby/global_groupby_accumulate_kernel_kv.cu
  src/operator/global_groupby/global_groupby_extract_kernel.cu
  src/operator/global_groupby/global_groupby_extract_kernel_kv.cu
  src/operator/global_groupby/rle_run_aggregate_kernel.cu
  src/operator/group_join/preaggregated_group_join_probe_kernel.cu
  src/operator/group_join/group_join_extract_kernel.cu
  src/operator/group_join/group_join_probe_kernel.cu
  src/operator/groupby_common/groupby_init_kernel.cu
  src/operator/groupby_common/groupby_init_kernel_kv.cu
  src/operator/inner_join/distinct_key_inner_join_probe_kernel.cu
  src/operator/inner_join/generic_inner_join_kernel.cu
  src/operator/outer_join/outer_join_probe_kernel.cu
  src/operator/join_build/join_build_kernel.cu
  src/operator/rle_inner_join/rle_distinct_key_inner_join_probe_kernel.cu
  src/operator/rle_semi_join/rle_semi_join_probe_kernel.cu
  src/operator/semi_join/semi_join_build_left_probe_kernel.cu
  src/operator/semi_join/semi_join_build_right_probe_kernel.cu
  src/operator/shuffle/hash_partition_kernel.cu
  src/operator/singleton_join/singleton_join_probe_kernel.cu
  src/operator/local_groupby/local_groupby_accumulate_filtered_kernel.cu
  src/operator/local_groupby/local_groupby_accumulate_unfiltered_kernel.cu
  src/operator/local_groupby/local_groupby_extract_kernel.cu
  src/operator/local_groupby/preagg_aggregate_filtered_kernel.cu
  src/operator/local_groupby/preagg_aggregate_kernel.cu
  src/operator/local_groupby/preagg_mapping_filtered_kernel.cu
  src/operator/local_groupby/preagg_mapping_kernel.cu
  src/operator/local_groupby/preagg_dict_aggregate_kernel.cu
  src/operator/local_groupby/preagg_dict_aggregate_filtered_kernel.cu
  src/operator/project/project_kernel.cu
  src/operator/reduce/reduce_kernel.cu
  src/operator/reduce/reduce_unfiltered_kernel.cu
  src/operator/sort/sort_kernel.cu
)

add_library(dbcompiler_ltoir STATIC ${DBCOMPILER_KERNEL_SOURCES})
target_link_libraries(dbcompiler_ltoir PUBLIC dbcompiler)
set_target_properties(dbcompiler_ltoir PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_compile_options(dbcompiler_ltoir PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-dlto>"
  "$<$<COMPILE_LANGUAGE:CUDA>:--gen-opt-lto>")

# Parallel build of the same kernels as relocatable SASS objects for the no-LTO link path.
add_library(dbcompiler_reloc STATIC ${DBCOMPILER_KERNEL_SOURCES})
target_link_libraries(dbcompiler_reloc PUBLIC dbcompiler)
set_target_properties(dbcompiler_reloc PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
add_dependencies(dbcompiler dbcompiler_reloc)

# FIXME: CMakeFiles/.../*.o is a private CMake build artifact and is not a stable installed/exported
# interface.
function(set_kernel_object_paths variable_prefix source_path)
  set(${variable_prefix}_LTOIR_PATH
    "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/dbcompiler_ltoir.dir/${source_path}.o"
    PARENT_SCOPE)
  set(${variable_prefix}_RELOC_PATH
    "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/dbcompiler_reloc.dir/${source_path}.o"
    PARENT_SCOPE)
endfunction()

set_kernel_object_paths(FILTER_KERNEL src/operator/filter/filter_kernel.cu)
set_kernel_object_paths(HASH_PARTITION_KERNEL src/operator/shuffle/hash_partition_kernel.cu)
set_kernel_object_paths(PROJECT_KERNEL src/operator/project/project_kernel.cu)
set_kernel_object_paths(REDUCE_FILTERED_KERNEL src/operator/reduce/reduce_kernel.cu)
set_kernel_object_paths(REDUCE_UNFILTERED_KERNEL
                        src/operator/reduce/reduce_unfiltered_kernel.cu)
set_kernel_object_paths(GROUPBY_INIT_KV src/operator/groupby_common/groupby_init_kernel_kv.cu)
set_kernel_object_paths(GROUPBY_INIT src/operator/groupby_common/groupby_init_kernel.cu)
set_kernel_object_paths(LOCAL_GROUPBY_ACCUMULATE_FILTERED
                        src/operator/local_groupby/local_groupby_accumulate_filtered_kernel.cu)
set_kernel_object_paths(LOCAL_GROUPBY_ACCUMULATE_UNFILTERED
                        src/operator/local_groupby/local_groupby_accumulate_unfiltered_kernel.cu)
set_kernel_object_paths(LOCAL_GROUPBY_EXTRACT
                        src/operator/local_groupby/local_groupby_extract_kernel.cu)
set_kernel_object_paths(PREAGG_MAPPING src/operator/local_groupby/preagg_mapping_kernel.cu)
set_kernel_object_paths(PREAGG_MAPPING_FILTERED
                        src/operator/local_groupby/preagg_mapping_filtered_kernel.cu)
set_kernel_object_paths(PREAGG_AGGREGATE src/operator/local_groupby/preagg_aggregate_kernel.cu)
set_kernel_object_paths(PREAGG_AGGREGATE_FILTERED
                        src/operator/local_groupby/preagg_aggregate_filtered_kernel.cu)
set_kernel_object_paths(PREAGG_DICT_AGGREGATE
                        src/operator/local_groupby/preagg_dict_aggregate_kernel.cu)
set_kernel_object_paths(PREAGG_DICT_AGGREGATE_FILTERED
                        src/operator/local_groupby/preagg_dict_aggregate_filtered_kernel.cu)
set_kernel_object_paths(GLOBAL_GROUPBY_ACCUMULATE
                        src/operator/global_groupby/global_groupby_accumulate_kernel.cu)
set_kernel_object_paths(GLOBAL_GROUPBY_ACCUMULATE_KV
                        src/operator/global_groupby/global_groupby_accumulate_kernel_kv.cu)
set_kernel_object_paths(RLE_RUN_AGGREGATE
                        src/operator/global_groupby/rle_run_aggregate_kernel.cu)
set_kernel_object_paths(GLOBAL_GROUPBY_EXTRACT
                        src/operator/global_groupby/global_groupby_extract_kernel.cu)
set_kernel_object_paths(GLOBAL_GROUPBY_EXTRACT_KV
                        src/operator/global_groupby/global_groupby_extract_kernel_kv.cu)
set_kernel_object_paths(PREAGGREGATED_GROUP_JOIN_PROBE
                        src/operator/group_join/preaggregated_group_join_probe_kernel.cu)
set_kernel_object_paths(GROUP_JOIN_EXTRACT
                        src/operator/group_join/group_join_extract_kernel.cu)
set_kernel_object_paths(GROUP_JOIN_PROBE
                        src/operator/group_join/group_join_probe_kernel.cu)
set_kernel_object_paths(JOIN_BUILD src/operator/join_build/join_build_kernel.cu)
set_kernel_object_paths(ANTI_JOIN_BUILD_RIGHT_PROBE
                        src/operator/anti_join/anti_join_build_right_probe_kernel.cu)
set_kernel_object_paths(SEMI_JOIN_BUILD_RIGHT_PROBE
                        src/operator/semi_join/semi_join_build_right_probe_kernel.cu)
set_kernel_object_paths(SEMI_JOIN_BUILD_LEFT_PROBE
                        src/operator/semi_join/semi_join_build_left_probe_kernel.cu)
set_kernel_object_paths(SINGLETON_JOIN_PROBE
                        src/operator/singleton_join/singleton_join_probe_kernel.cu)
set_kernel_object_paths(RLE_SEMI_JOIN_PROBE
                        src/operator/rle_semi_join/rle_semi_join_probe_kernel.cu)
set_kernel_object_paths(RLE_DISTINCT_KEY_INNER_JOIN_PROBE
                        src/operator/rle_inner_join/rle_distinct_key_inner_join_probe_kernel.cu)
set_kernel_object_paths(DISTINCT_KEY_INNER_JOIN_PROBE
                        src/operator/inner_join/distinct_key_inner_join_probe_kernel.cu)
set_kernel_object_paths(GENERIC_INNER_JOIN_PROBE
                        src/operator/inner_join/generic_inner_join_kernel.cu)
set_kernel_object_paths(OUTER_JOIN_PROBE
                        src/operator/outer_join/outer_join_probe_kernel.cu)
set_kernel_object_paths(SORT_KERNEL src/operator/sort/sort_kernel.cu)

target_compile_definitions(dbcompiler PRIVATE
  FILTER_KERNEL_LTOIR_PATH="${FILTER_KERNEL_LTOIR_PATH}"
  FILTER_KERNEL_RELOC_PATH="${FILTER_KERNEL_RELOC_PATH}"
  HASH_PARTITION_KERNEL_LTOIR_PATH="${HASH_PARTITION_KERNEL_LTOIR_PATH}"
  HASH_PARTITION_KERNEL_RELOC_PATH="${HASH_PARTITION_KERNEL_RELOC_PATH}"
  PROJECT_KERNEL_LTOIR_PATH="${PROJECT_KERNEL_LTOIR_PATH}"
  PROJECT_KERNEL_RELOC_PATH="${PROJECT_KERNEL_RELOC_PATH}"
  REDUCE_FILTERED_KERNEL_LTOIR_PATH="${REDUCE_FILTERED_KERNEL_LTOIR_PATH}"
  REDUCE_FILTERED_KERNEL_RELOC_PATH="${REDUCE_FILTERED_KERNEL_RELOC_PATH}"
  REDUCE_UNFILTERED_KERNEL_LTOIR_PATH="${REDUCE_UNFILTERED_KERNEL_LTOIR_PATH}"
  REDUCE_UNFILTERED_KERNEL_RELOC_PATH="${REDUCE_UNFILTERED_KERNEL_RELOC_PATH}"
  GROUPBY_INIT_LTOIR_PATH="${GROUPBY_INIT_LTOIR_PATH}"
  GROUPBY_INIT_RELOC_PATH="${GROUPBY_INIT_RELOC_PATH}"
  GROUPBY_INIT_KV_LTOIR_PATH="${GROUPBY_INIT_KV_LTOIR_PATH}"
  GROUPBY_INIT_KV_RELOC_PATH="${GROUPBY_INIT_KV_RELOC_PATH}"
  LOCAL_GROUPBY_ACCUMULATE_FILTERED_LTOIR_PATH="${LOCAL_GROUPBY_ACCUMULATE_FILTERED_LTOIR_PATH}"
  LOCAL_GROUPBY_ACCUMULATE_FILTERED_RELOC_PATH="${LOCAL_GROUPBY_ACCUMULATE_FILTERED_RELOC_PATH}"
  LOCAL_GROUPBY_ACCUMULATE_UNFILTERED_LTOIR_PATH="${LOCAL_GROUPBY_ACCUMULATE_UNFILTERED_LTOIR_PATH}"
  LOCAL_GROUPBY_ACCUMULATE_UNFILTERED_RELOC_PATH="${LOCAL_GROUPBY_ACCUMULATE_UNFILTERED_RELOC_PATH}"
  LOCAL_GROUPBY_EXTRACT_LTOIR_PATH="${LOCAL_GROUPBY_EXTRACT_LTOIR_PATH}"
  LOCAL_GROUPBY_EXTRACT_RELOC_PATH="${LOCAL_GROUPBY_EXTRACT_RELOC_PATH}"
  PREAGG_MAPPING_LTOIR_PATH="${PREAGG_MAPPING_LTOIR_PATH}"
  PREAGG_MAPPING_RELOC_PATH="${PREAGG_MAPPING_RELOC_PATH}"
  PREAGG_MAPPING_FILTERED_LTOIR_PATH="${PREAGG_MAPPING_FILTERED_LTOIR_PATH}"
  PREAGG_MAPPING_FILTERED_RELOC_PATH="${PREAGG_MAPPING_FILTERED_RELOC_PATH}"
  PREAGG_AGGREGATE_LTOIR_PATH="${PREAGG_AGGREGATE_LTOIR_PATH}"
  PREAGG_AGGREGATE_RELOC_PATH="${PREAGG_AGGREGATE_RELOC_PATH}"
  PREAGG_AGGREGATE_FILTERED_LTOIR_PATH="${PREAGG_AGGREGATE_FILTERED_LTOIR_PATH}"
  PREAGG_AGGREGATE_FILTERED_RELOC_PATH="${PREAGG_AGGREGATE_FILTERED_RELOC_PATH}"
  PREAGG_DICT_AGGREGATE_LTOIR_PATH="${PREAGG_DICT_AGGREGATE_LTOIR_PATH}"
  PREAGG_DICT_AGGREGATE_RELOC_PATH="${PREAGG_DICT_AGGREGATE_RELOC_PATH}"
  PREAGG_DICT_AGGREGATE_FILTERED_LTOIR_PATH="${PREAGG_DICT_AGGREGATE_FILTERED_LTOIR_PATH}"
  PREAGG_DICT_AGGREGATE_FILTERED_RELOC_PATH="${PREAGG_DICT_AGGREGATE_FILTERED_RELOC_PATH}"
  GLOBAL_GROUPBY_ACCUMULATE_LTOIR_PATH="${GLOBAL_GROUPBY_ACCUMULATE_LTOIR_PATH}"
  GLOBAL_GROUPBY_ACCUMULATE_RELOC_PATH="${GLOBAL_GROUPBY_ACCUMULATE_RELOC_PATH}"
  GLOBAL_GROUPBY_ACCUMULATE_KV_LTOIR_PATH="${GLOBAL_GROUPBY_ACCUMULATE_KV_LTOIR_PATH}"
  GLOBAL_GROUPBY_ACCUMULATE_KV_RELOC_PATH="${GLOBAL_GROUPBY_ACCUMULATE_KV_RELOC_PATH}"
  RLE_RUN_AGGREGATE_LTOIR_PATH="${RLE_RUN_AGGREGATE_LTOIR_PATH}"
  RLE_RUN_AGGREGATE_RELOC_PATH="${RLE_RUN_AGGREGATE_RELOC_PATH}"
  GLOBAL_GROUPBY_EXTRACT_LTOIR_PATH="${GLOBAL_GROUPBY_EXTRACT_LTOIR_PATH}"
  GLOBAL_GROUPBY_EXTRACT_RELOC_PATH="${GLOBAL_GROUPBY_EXTRACT_RELOC_PATH}"
  GLOBAL_GROUPBY_EXTRACT_KV_LTOIR_PATH="${GLOBAL_GROUPBY_EXTRACT_KV_LTOIR_PATH}"
  GLOBAL_GROUPBY_EXTRACT_KV_RELOC_PATH="${GLOBAL_GROUPBY_EXTRACT_KV_RELOC_PATH}"
  PREAGGREGATED_GROUP_JOIN_PROBE_LTOIR_PATH="${PREAGGREGATED_GROUP_JOIN_PROBE_LTOIR_PATH}"
  PREAGGREGATED_GROUP_JOIN_PROBE_RELOC_PATH="${PREAGGREGATED_GROUP_JOIN_PROBE_RELOC_PATH}"
  GROUP_JOIN_EXTRACT_LTOIR_PATH="${GROUP_JOIN_EXTRACT_LTOIR_PATH}"
  GROUP_JOIN_EXTRACT_RELOC_PATH="${GROUP_JOIN_EXTRACT_RELOC_PATH}"
  GROUP_JOIN_PROBE_LTOIR_PATH="${GROUP_JOIN_PROBE_LTOIR_PATH}"
  GROUP_JOIN_PROBE_RELOC_PATH="${GROUP_JOIN_PROBE_RELOC_PATH}"
  GLOBAL_GROUPBY_INIT_LTOIR_PATH="${GLOBAL_GROUPBY_INIT_LTOIR_PATH}"
  GLOBAL_GROUPBY_INIT_RELOC_PATH="${GLOBAL_GROUPBY_INIT_RELOC_PATH}"
  JOIN_BUILD_LTOIR_PATH="${JOIN_BUILD_LTOIR_PATH}"
  JOIN_BUILD_RELOC_PATH="${JOIN_BUILD_RELOC_PATH}"
  ANTI_JOIN_BUILD_RIGHT_PROBE_LTOIR_PATH="${ANTI_JOIN_BUILD_RIGHT_PROBE_LTOIR_PATH}"
  ANTI_JOIN_BUILD_RIGHT_PROBE_RELOC_PATH="${ANTI_JOIN_BUILD_RIGHT_PROBE_RELOC_PATH}"
  SEMI_JOIN_BUILD_RIGHT_PROBE_LTOIR_PATH="${SEMI_JOIN_BUILD_RIGHT_PROBE_LTOIR_PATH}"
  SEMI_JOIN_BUILD_RIGHT_PROBE_RELOC_PATH="${SEMI_JOIN_BUILD_RIGHT_PROBE_RELOC_PATH}"
  SEMI_JOIN_BUILD_LEFT_PROBE_LTOIR_PATH="${SEMI_JOIN_BUILD_LEFT_PROBE_LTOIR_PATH}"
  SEMI_JOIN_BUILD_LEFT_PROBE_RELOC_PATH="${SEMI_JOIN_BUILD_LEFT_PROBE_RELOC_PATH}"
  SINGLETON_JOIN_PROBE_LTOIR_PATH="${SINGLETON_JOIN_PROBE_LTOIR_PATH}"
  SINGLETON_JOIN_PROBE_RELOC_PATH="${SINGLETON_JOIN_PROBE_RELOC_PATH}"
  RLE_SEMI_JOIN_PROBE_LTOIR_PATH="${RLE_SEMI_JOIN_PROBE_LTOIR_PATH}"
  RLE_SEMI_JOIN_PROBE_RELOC_PATH="${RLE_SEMI_JOIN_PROBE_RELOC_PATH}"
  RLE_DISTINCT_KEY_INNER_JOIN_PROBE_LTOIR_PATH="${RLE_DISTINCT_KEY_INNER_JOIN_PROBE_LTOIR_PATH}"
  RLE_DISTINCT_KEY_INNER_JOIN_PROBE_RELOC_PATH="${RLE_DISTINCT_KEY_INNER_JOIN_PROBE_RELOC_PATH}"
  DISTINCT_KEY_INNER_JOIN_PROBE_LTOIR_PATH="${DISTINCT_KEY_INNER_JOIN_PROBE_LTOIR_PATH}"
  DISTINCT_KEY_INNER_JOIN_PROBE_RELOC_PATH="${DISTINCT_KEY_INNER_JOIN_PROBE_RELOC_PATH}"
  GENERIC_INNER_JOIN_PROBE_LTOIR_PATH="${GENERIC_INNER_JOIN_PROBE_LTOIR_PATH}"
  GENERIC_INNER_JOIN_PROBE_RELOC_PATH="${GENERIC_INNER_JOIN_PROBE_RELOC_PATH}"
  OUTER_JOIN_PROBE_LTOIR_PATH="${OUTER_JOIN_PROBE_LTOIR_PATH}"
  OUTER_JOIN_PROBE_RELOC_PATH="${OUTER_JOIN_PROBE_RELOC_PATH}"
  SORT_KERNEL_LTOIR_PATH="${SORT_KERNEL_LTOIR_PATH}"
  SORT_KERNEL_RELOC_PATH="${SORT_KERNEL_RELOC_PATH}")
add_dependencies(dbcompiler dbcompiler_ltoir)

# ##################################################################################################
# * host kernels ----------------------------------------------------------------------------------
#
# The CPU backend's counterpart of the pre-compiled kernels. Clang compiles each host kernel twice:
# into unoptimized LLVM bitcode, which the runtime links with the query's fragments and optimizes
# so the fragments are inlined, and into an object file for the no-LTO mode, which calls the
# separately compiled fragments. Both stay out of the library. The JIT loads them at runtime, and
# the rest of the project stays compiled by GCC.

if(DBCOMPILER_ENABLE_CPU_BACKEND)
  # LLVM reads bitcode only from the same or an older release, so the clang that writes host kernel
  # bitcode must come from the LLVM release the runtime links. The NAMES_PER_DIR CMake option lets
  # LLVM's own bin directory win over any other clang on the PATH.
  find_program(DBCOMPILER_HOST_KERNEL_CLANG
    NAMES clang++-${LLVM_VERSION_MAJOR} clang++
    NAMES_PER_DIR
    HINTS ${LLVM_TOOLS_BINARY_DIR}
    DOC "clang++ that compiles the CPU backend's host kernels")
  if(NOT DBCOMPILER_HOST_KERNEL_CLANG)
    message(FATAL_ERROR
      "DBCOMPILER_ENABLE_CPU_BACKEND is ON but no clang++ was found. Install clang and clangxx "
      "${LLVM_PACKAGE_VERSION} as in conda/env-*.yml, or set DBCOMPILER_HOST_KERNEL_CLANG.")
  endif()
  execute_process(COMMAND ${DBCOMPILER_HOST_KERNEL_CLANG} -dumpversion
    OUTPUT_VARIABLE host_kernel_clang_version
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
  string(REGEX MATCH "^[0-9]+" host_kernel_clang_major "${host_kernel_clang_version}")
  if(NOT host_kernel_clang_major STREQUAL LLVM_VERSION_MAJOR)
    message(FATAL_ERROR
      "DBCOMPILER_ENABLE_CPU_BACKEND is ON but ${DBCOMPILER_HOST_KERNEL_CLANG} is clang "
      "${host_kernel_clang_version}, while the runtime links LLVM ${LLVM_PACKAGE_VERSION}. LLVM "
      "reads bitcode only from the same or an older release, so the major versions must match. "
      "Install clang and clangxx ${LLVM_PACKAGE_VERSION}, or set DBCOMPILER_HOST_KERNEL_CLANG.")
  endif()
  message(STATUS
    "Compiling host kernels with ${DBCOMPILER_HOST_KERNEL_CLANG} (clang ${host_kernel_clang_version})")

  # Make clang read the same libstdc++ and C library headers as the GCC that builds the library, so
  # both compilers see the shared headers identically.
  set(host_kernel_toolchain_flags "")
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    execute_process(COMMAND ${CMAKE_CXX_COMPILER} -print-libgcc-file-name
      OUTPUT_VARIABLE gcc_libgcc_path
      OUTPUT_STRIP_TRAILING_WHITESPACE
      COMMAND_ERROR_IS_FATAL ANY)
    get_filename_component(gcc_install_dir "${gcc_libgcc_path}" DIRECTORY)
    list(APPEND host_kernel_toolchain_flags "--gcc-install-dir=${gcc_install_dir}")
    execute_process(COMMAND ${CMAKE_CXX_COMPILER} -print-sysroot
      OUTPUT_VARIABLE gcc_sysroot
      OUTPUT_STRIP_TRAILING_WHITESPACE
      COMMAND_ERROR_IS_FATAL ANY)
    if(gcc_sysroot)
      list(APPEND host_kernel_toolchain_flags "--sysroot=${gcc_sysroot}")
    endif()
  endif()

  # The object file runs only on the machine that built it, so it targets the native CPU. The
  # bitcode does not, because the runtime replaces its target attributes with the host's.
  # `-mno-outline-atomics` keeps atomics as inline LSE instructions instead of calls to libgcc
  # helpers that the JIT cannot resolve. It exists only on AArch64, and clang's x86-64 target
  # rejects `-mcpu`, hence the per-processor selection.
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    set(host_kernel_processor_flags -mno-outline-atomics)
    set(host_kernel_native_cpu_flags -mcpu=native)
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    set(host_kernel_processor_flags "")
    set(host_kernel_native_cpu_flags -march=native)
  else()
    message(FATAL_ERROR
      "DBCOMPILER_ENABLE_CPU_BACKEND supports AArch64 and x86-64 hosts, not "
      "${CMAKE_SYSTEM_PROCESSOR}.")
  endif()

  # Flags shared by both forms. The custom commands below do not inherit the project's compile
  # options, so this list repeats the ones host kernels need, including the DBCOMPILER_*
  # definitions and the NDEBUG that CMake's release configurations define.
  # We can't use ordinary CMake target because there's no supported way to compile one target with
  # clang while the rest of the project uses GCC. The trade-off is that this list has to be kept in
  # sync by hand.
  set(host_kernel_common_flags
    ${host_kernel_toolchain_flags}
    -std=c++20
    -Wall
    -Werror
    -fno-exceptions
    -fPIC
    ${host_kernel_processor_flags}
    "-I${CMAKE_CURRENT_LIST_DIR}/include"
    -DDBCOMPILER_ENABLE_CPU_BACKEND
    "$<$<CONFIG:Release,RelWithDebInfo,MinSizeRel>:-DNDEBUG>")
  if(DBCOMPILER_ENABLE_PARQUET)
    list(APPEND host_kernel_common_flags -DDBCOMPILER_ENABLE_PARQUET)
  endif()

  # Project headers that host kernels may include, relative to the project root. Each must be free
  # of CUDA and rmm, and so must every project header it includes. Standard library headers are
  # always allowed. cmake/check_host_kernel_headers.cmake enforces the list on every compile.
  set(DBCOMPILER_HOST_KERNEL_HEADER_ALLOWLIST
    include/dbcompiler/compression/codec_spec.hpp
    include/dbcompiler/compression/column_encoding.hpp
    include/dbcompiler/compression/compression.hpp
    include/dbcompiler/compression/for_bitpack_decode.hpp
    include/dbcompiler/compression/linear_decode.hpp
    include/dbcompiler/compression/materialization_plan.hpp
    include/dbcompiler/nvrtc/table.hpp
    include/dbcompiler/types.hpp
    include/dbcompiler/utilities/helper.hpp)
  list(JOIN DBCOMPILER_HOST_KERNEL_HEADER_ALLOWLIST "," host_kernel_header_allowlist)
  set(host_kernel_header_check "${CMAKE_CURRENT_LIST_DIR}/cmake/check_host_kernel_headers.cmake")

  set(DBCOMPILER_HOST_KERNEL_OUTPUTS "")

  # Adds the rules that compile the host kernel `source_path` into `<source_path>.bc` and
  # `<source_path>.o` under host_kernels/ in the build directory, and sets
  # `<variable_prefix>_HOST_BITCODE_PATH` and `<variable_prefix>_HOST_OBJECT_PATH` to them.
  function(add_host_kernel variable_prefix source_path)
    set(source "${CMAKE_CURRENT_LIST_DIR}/${source_path}")
    set(bitcode_path "${CMAKE_CURRENT_BINARY_DIR}/host_kernels/${source_path}.bc")
    set(object_path "${CMAKE_CURRENT_BINARY_DIR}/host_kernels/${source_path}.o")
    get_filename_component(output_dir "${bitcode_path}" DIRECTORY)

    # `-O2 -Xclang -disable-llvm-passes` keeps clang's -O2 code generation, such as type-based
    # alias metadata and no `optnone`, but runs no LLVM pass. Loop passes would otherwise reshape
    # the loop around the still-opaque fragment call before the runtime can inline the fragment.
    set(bitcode_flags -O2 -Xclang -disable-llvm-passes -emit-llvm)
    # The object is compiled from the source rather than from the bitcode, because clang keeps the
    # bitcode's generic target attributes when it compiles IR, so `-mcpu=native` would not apply.
    set(object_flags -O3 ${host_kernel_native_cpu_flags})

    foreach(form bitcode object)
      set(output "${${form}_path}")
      add_custom_command(
        OUTPUT ${output}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${output_dir}
        COMMAND ${DBCOMPILER_HOST_KERNEL_CLANG} ${host_kernel_common_flags} ${${form}_flags}
                -MMD -MT ${output} -MF ${output}.d -c ${source} -o ${output}
        COMMAND ${CMAKE_COMMAND}
                -DDEPFILE=${output}.d
                -DOUTPUT=${output}
                -DSOURCE=${source}
                -DPROJECT_ROOT=${CMAKE_CURRENT_LIST_DIR}
                -DALLOWLIST=${host_kernel_header_allowlist}
                -P ${host_kernel_header_check}
        MAIN_DEPENDENCY ${source}
        DEPENDS ${host_kernel_header_check}
        DEPFILE ${output}.d
        COMMENT "Compiling host kernel ${form} ${source_path}"
        COMMAND_EXPAND_LISTS
        VERBATIM)
    endforeach()

    set(${variable_prefix}_HOST_BITCODE_PATH "${bitcode_path}" PARENT_SCOPE)
    set(${variable_prefix}_HOST_OBJECT_PATH "${object_path}" PARENT_SCOPE)
    set(DBCOMPILER_HOST_KERNEL_OUTPUTS ${DBCOMPILER_HOST_KERNEL_OUTPUTS} ${bitcode_path}
        ${object_path} PARENT_SCOPE)
  endfunction()

  add_host_kernel(FILTER_KERNEL src/operator/filter/host_filter_kernel.cpp)

  add_custom_target(dbcompiler_host_kernels DEPENDS ${DBCOMPILER_HOST_KERNEL_OUTPUTS})
  add_dependencies(dbcompiler dbcompiler_host_kernels)
  target_compile_definitions(dbcompiler
    PUBLIC DBCOMPILER_ENABLE_CPU_BACKEND
    PRIVATE
      FILTER_KERNEL_HOST_BITCODE_PATH="${FILTER_KERNEL_HOST_BITCODE_PATH}"
      FILTER_KERNEL_HOST_OBJECT_PATH="${FILTER_KERNEL_HOST_OBJECT_PATH}")
endif()

# ##################################################################################################
# * tests -----------------------------------------------------------------------------------------

if (NOT SKBUILD)
  add_subdirectory(tests)
endif()

# ##################################################################################################
# * benchmark -------------------------------------------------------------------------------------

if (NOT SKBUILD)
  add_subdirectory(benchmark)
endif()

# ##################################################################################################
# * queries ---------------------------------------------------------------------------------------

if (NOT SKBUILD)
  add_subdirectory(queries)
endif()

# ##################################################################################################
# * tools -----------------------------------------------------------------------------------------

if (NOT SKBUILD)
  # Checks that a set of hosts can form a cluster before a multi-node run. It needs no GPU.
  add_executable(cluster_check src/runtime/cluster_check.cpp)
  target_link_libraries(cluster_check PRIVATE dbcompiler)
endif()

# ##################################################################################################
# * python bindings -------------------------------------------------------------------------------

if (SKBUILD)
  add_subdirectory(python)
endif()
