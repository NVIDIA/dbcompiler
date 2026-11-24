# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

# Operator tests compile their code containers through this helper.
add_library(compile_utilities STATIC compile_utilities.cpp)
target_link_libraries(compile_utilities PUBLIC dbcompiler)

add_executable(filter_test filter_test.cpp)
target_link_libraries(filter_test PRIVATE dbcompiler compile_utilities GTest::gtest_main)
gtest_discover_tests(filter_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

add_executable(jit_compile_service_test jit_compile_service_test.cpp)
target_link_libraries(jit_compile_service_test PRIVATE dbcompiler GTest::gtest_main)
gtest_discover_tests(jit_compile_service_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

add_executable(sort_test sort_test.cpp)
target_link_libraries(sort_test PRIVATE dbcompiler compile_utilities GTest::gtest_main)
gtest_discover_tests(sort_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

add_executable(expression_test expression_test.cpp)
target_link_libraries(expression_test PRIVATE dbcompiler GTest::gtest_main)
gtest_discover_tests(expression_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

# Pure-host test of the shared aggregate-state layout (partial dedup). No LLVM/CUDA needed.
add_executable(aggregate_layout_test aggregate_layout_test.cpp)
target_link_libraries(aggregate_layout_test PRIVATE dbcompiler GTest::gtest_main)
gtest_discover_tests(aggregate_layout_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

# Verifies the LLVM + libNVVM wiring from the root CMakeLists. dbcompiler links these
# privately, so the test target picks them up directly here.
add_executable(llvm_link_test llvm_link_test.cpp)
# SYSTEM include keeps -Werror from firing on third-party LLVM/libNVVM headers.
target_include_directories(llvm_link_test SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS} ${NVVM_INCLUDE_DIR})
target_link_libraries(llvm_link_test PRIVATE ${DBCOMPILER_LLVM_LIBS} ${NVVM_LIB}
                                             GTest::gtest_main)
gtest_discover_tests(llvm_link_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

# LLVM emitter test. It drives the public bitcode APIs, then re-parses
# the bitcode and inspects the llvm::Module directly, so it includes LLVM headers and links the LLVM
# libs itself. SYSTEM include keeps -Werror from firing on third-party LLVM headers.
add_executable(llvm_emitter_test llvm_emitter_test.cpp)
target_include_directories(llvm_emitter_test SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS})
target_link_libraries(llvm_emitter_test PRIVATE dbcompiler ${DBCOMPILER_LLVM_LIBS}
                                                GTest::gtest_main)
gtest_discover_tests(llvm_emitter_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

# End-to-end NVVM compile test. Drives AST -> bitcode -> libNVVM -> nvJitLink -> CUmodule.
# Needs both filter-kernel representations because it constructs LTOIRModule directly rather than
# using FilterCodeContainer, which supplies the paths internally.
add_executable(nvvm_compile_test nvvm_compile_test.cpp)
target_link_libraries(nvvm_compile_test PRIVATE dbcompiler GTest::gtest_main)
target_compile_definitions(nvvm_compile_test PRIVATE
  FILTER_KERNEL_LTOIR_PATH="${FILTER_KERNEL_LTOIR_PATH}"
  FILTER_KERNEL_RELOC_PATH="${FILTER_KERNEL_RELOC_PATH}")
gtest_discover_tests(nvvm_compile_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

# reduce_test exercises emit_reduce end-to-end through the LLVM-free reduce API, so it
# needs no LLVM headers of its own; the codegen symbols come from dbcompiler.
add_executable(reduce_test reduce_test.cpp)
target_link_libraries(reduce_test PRIVATE dbcompiler compile_utilities GTest::gtest_main)
gtest_discover_tests(reduce_test)

add_executable(tma_preload_test tma_preload_test.cpp)
target_link_libraries(tma_preload_test PRIVATE dbcompiler compile_utilities GTest::gtest_main)
gtest_discover_tests(tma_preload_test)

add_executable(local_groupby_test local_groupby_test.cpp)
target_link_libraries(local_groupby_test PRIVATE dbcompiler compile_utilities GTest::gtest_main)
gtest_discover_tests(local_groupby_test)

add_executable(global_groupby_test global_groupby_test.cpp)
target_link_libraries(global_groupby_test PRIVATE dbcompiler compile_utilities GTest::gtest_main)
gtest_discover_tests(global_groupby_test)

add_executable(groupby_chain_test groupby_chain_test.cpp)
target_link_libraries(groupby_chain_test PRIVATE dbcompiler compile_utilities GTest::gtest_main)
gtest_discover_tests(groupby_chain_test)

add_executable(group_join_test group_join_test.cpp)
target_link_libraries(group_join_test PRIVATE dbcompiler compile_utilities GTest::gtest_main)
gtest_discover_tests(group_join_test)

add_executable(llvm_groupby_test llvm_groupby_test.cpp)
target_link_libraries(llvm_groupby_test PRIVATE dbcompiler compile_utilities GTest::gtest_main)
gtest_discover_tests(llvm_groupby_test)

add_executable(semi_join_build_right_test semi_join_build_right_test.cpp)
target_link_libraries(semi_join_build_right_test PRIVATE dbcompiler compile_utilities GTest::gtest_main)
gtest_discover_tests(semi_join_build_right_test)

add_executable(singleton_join_test singleton_join_test.cpp)
target_link_libraries(singleton_join_test PRIVATE dbcompiler compile_utilities GTest::gtest_main)
gtest_discover_tests(singleton_join_test)

add_executable(distinct_key_inner_join_test distinct_key_inner_join_test.cpp)
target_link_libraries(distinct_key_inner_join_test PRIVATE dbcompiler compile_utilities GTest::gtest_main)
gtest_discover_tests(distinct_key_inner_join_test)

add_executable(generic_inner_join_test generic_inner_join_test.cpp)
target_link_libraries(generic_inner_join_test PRIVATE dbcompiler compile_utilities GTest::gtest_main)
gtest_discover_tests(generic_inner_join_test)

add_executable(semi_join_build_left_test semi_join_build_left_test.cpp)
target_link_libraries(semi_join_build_left_test PRIVATE dbcompiler compile_utilities GTest::gtest_main)
gtest_discover_tests(semi_join_build_left_test)

add_executable(rle_semi_join_build_left_test rle_semi_join_build_left_test.cpp)
target_link_libraries(rle_semi_join_build_left_test PRIVATE dbcompiler compile_utilities GTest::gtest_main)
gtest_discover_tests(rle_semi_join_build_left_test)

add_executable(anti_join_build_right_test anti_join_build_right_test.cpp)
target_link_libraries(anti_join_build_right_test PRIVATE dbcompiler compile_utilities GTest::gtest_main)
gtest_discover_tests(anti_join_build_right_test)

add_executable(anti_join_build_left_test anti_join_build_left_test.cpp)
target_link_libraries(anti_join_build_left_test PRIVATE dbcompiler compile_utilities GTest::gtest_main)
gtest_discover_tests(anti_join_build_left_test)

add_executable(cudf_conversion_test cudf_conversion_test.cpp)
target_link_libraries(cudf_conversion_test PRIVATE dbcompiler GTest::gtest_main)
gtest_discover_tests(cudf_conversion_test)

add_executable(catalog_test catalog_test.cpp)
target_link_libraries(catalog_test PRIVATE dbcompiler GTest::gtest_main)
gtest_discover_tests(catalog_test)

add_executable(concatenate_test concatenate_test.cpp)
target_link_libraries(concatenate_test PRIVATE dbcompiler GTest::gtest_main)
gtest_discover_tests(concatenate_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

add_executable(table_view_test table_view_test.cpp)
target_link_libraries(table_view_test PRIVATE dbcompiler GTest::gtest_main)
gtest_discover_tests(table_view_test)

add_executable(project_test project_test.cpp)
target_link_libraries(project_test PRIVATE dbcompiler compile_utilities GTest::gtest_main)
gtest_discover_tests(project_test)

add_executable(table_scan_test table_scan_test.cpp)
target_link_libraries(table_scan_test PRIVATE dbcompiler GTest::gtest_main)
gtest_discover_tests(table_scan_test)

add_executable(parquet_loader_test parquet_loader_test.cpp)
target_link_libraries(parquet_loader_test PRIVATE dbcompiler GTest::gtest_main)
gtest_discover_tests(parquet_loader_test)

add_executable(io_cache_test io_cache_test.cpp)
target_link_libraries(io_cache_test PRIVATE dbcompiler GTest::gtest_main)
gtest_discover_tests(io_cache_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

add_executable(topology_test topology_test.cpp)
target_link_libraries(topology_test PRIVATE dbcompiler GTest::gtest_main)
gtest_discover_tests(topology_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

add_executable(memory_location_test memory_location_test.cpp)
target_link_libraries(memory_location_test PRIVATE dbcompiler GTest::gtest_main)
gtest_discover_tests(memory_location_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

add_executable(thp_host_memory_resource_test thp_host_memory_resource_test.cpp)
target_link_libraries(thp_host_memory_resource_test PRIVATE dbcompiler GTest::gtest_main)
gtest_discover_tests(thp_host_memory_resource_test
                     WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

# End-to-end tests of the device input cache: eviction, pinning, fallback, and cached scans driven
# through compile_plan against host-resident input.
add_executable(device_input_cache_test device_input_cache_test.cpp)
target_link_libraries(device_input_cache_test PRIVATE dbcompiler compile_utilities GTest::gtest_main)
gtest_discover_tests(device_input_cache_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

add_executable(materialize_test materialize_test.cpp)
target_link_libraries(materialize_test PRIVATE dbcompiler GTest::gtest_main)
gtest_discover_tests(materialize_test)

# Pure-host test of the NVRTC fragment source generator. No CUDA or LLVM needed.
add_executable(fragment_builder_test fragment_builder_test.cpp)
target_link_libraries(fragment_builder_test PRIVATE dbcompiler GTest::gtest_main)
gtest_discover_tests(fragment_builder_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

# Pure-host test of the ColumnLayout slot assignment. No CUDA or LLVM needed.
add_executable(slot_map_test slot_map_test.cpp)
target_link_libraries(slot_map_test PRIVATE dbcompiler GTest::gtest_main)
gtest_discover_tests(slot_map_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

# Pure-host test of the codec-tree shape: pre-order numbering, access classes, cache keys.
add_executable(codec_spec_test codec_spec_test.cpp)
target_link_libraries(codec_spec_test PRIVATE dbcompiler GTest::gtest_main)
gtest_discover_tests(codec_spec_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})


# Pins the DELTA_BITPACK payload layout: the chosen width, the field sign convention, the decode.
add_executable(delta_bitpack_test delta_bitpack_test.cpp)
target_link_libraries(delta_bitpack_test PRIVATE dbcompiler GTest::gtest_main)
gtest_discover_tests(delta_bitpack_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

# Round trips the vanilla Parquet page encodings through the host reference encoders and the GPU
# page decoders.
add_executable(parquet_page_decode_test parquet_page_decode_test.cpp)
target_link_libraries(parquet_page_decode_test PRIVATE dbcompiler GTest::gtest_main)
gtest_discover_tests(parquet_page_decode_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

# Pins the RLE wire format: the three-node shape, both streams' contents, and the zero-copy peel.
add_executable(rle_test rle_test.cpp)
target_link_libraries(rle_test PRIVATE dbcompiler GTest::gtest_main)
gtest_discover_tests(rle_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

add_executable(encoded_sequence_test encoded_sequence_test.cpp)
target_link_libraries(encoded_sequence_test PRIVATE dbcompiler GTest::gtest_main)
gtest_discover_tests(encoded_sequence_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

# Pins the LLVM backend's ColumnLayout mirror to the C++ struct. It inspects the llvm::Type
# directly, so it includes LLVM headers and links the LLVM libs itself; SYSTEM include keeps
# -Werror from firing on them.
add_executable(layout_contract_test layout_contract_test.cpp)
target_include_directories(layout_contract_test SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS})
target_link_libraries(layout_contract_test PRIVATE dbcompiler ${DBCOMPILER_LLVM_LIBS}
                                                   GTest::gtest_main)
gtest_discover_tests(layout_contract_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

add_executable(driver_test driver_test.cpp)
target_link_libraries(driver_test PRIVATE dbcompiler compile_utilities GTest::gtest_main)
gtest_discover_tests(driver_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

if(DBCOMPILER_ENABLE_PARQUET)
  add_executable(driver_parquet_test driver_parquet_test.cpp)
  target_link_libraries(driver_parquet_test PRIVATE dbcompiler compile_utilities GTest::gtest_main)
  target_compile_definitions(driver_parquet_test PRIVATE
    DBCOMPILER_PARQUET_WRITER_PATH="$<TARGET_FILE:parquet_writer>")
  add_dependencies(driver_parquet_test parquet_writer)
  gtest_discover_tests(driver_parquet_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

  # Drives the vanilla Parquet chunk encoder through the GPU page decoders, then converts a table
  # with parquet_writer and checks the file with cuDF, with thrift, and, when the Python interpreter
  # has pyarrow and DuckDB, with scripts/check_vanilla_parquet.py.
  add_executable(vanilla_parquet_writer_test vanilla_parquet_writer_test.cpp)
  target_include_directories(vanilla_parquet_writer_test SYSTEM PRIVATE "${thrift_gen_dir}")
  target_link_libraries(vanilla_parquet_writer_test
    PRIVATE dbcompiler thrift::thrift Snappy::snappy GTest::gtest_main)
  target_compile_definitions(vanilla_parquet_writer_test PRIVATE
    DBCOMPILER_PARQUET_WRITER_PATH="$<TARGET_FILE:parquet_writer>"
    DBCOMPILER_VANILLA_CHECK_SCRIPT="${PROJECT_SOURCE_DIR}/scripts/check_vanilla_parquet.py")
  find_package(Python3 COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    target_compile_definitions(vanilla_parquet_writer_test PRIVATE
      DBCOMPILER_PYTHON_PATH="${Python3_EXECUTABLE}")
  endif()
  add_dependencies(vanilla_parquet_writer_test parquet_writer)
  gtest_discover_tests(vanilla_parquet_writer_test
    WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
endif()

add_executable(driver_join_test driver_join_test.cpp)
target_link_libraries(driver_join_test PRIVATE dbcompiler compile_utilities GTest::gtest_main)
gtest_discover_tests(driver_join_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

add_executable(execute_test execute_test.cpp)
target_link_libraries(execute_test PRIVATE dbcompiler GTest::gtest_main)
gtest_discover_tests(execute_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

# Pure-host tests of execution/provenance reference counting and boundary release rules.
add_executable(pipeline_lifetime_test pipeline_lifetime_test.cpp)
target_link_libraries(pipeline_lifetime_test PRIVATE dbcompiler GTest::gtest_main)
gtest_discover_tests(pipeline_lifetime_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

add_executable(gpu_runtime_test gpu_runtime_test.cpp)
target_link_libraries(gpu_runtime_test PRIVATE dbcompiler compile_utilities GTest::gtest_main)
gtest_discover_tests(gpu_runtime_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

add_executable(numa_runtime_test numa_runtime_test.cpp)
target_link_libraries(numa_runtime_test PRIVATE dbcompiler compile_utilities GTest::gtest_main)
gtest_discover_tests(numa_runtime_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

add_executable(cuda_transport_test cuda_transport_test.cu)
target_link_libraries(cuda_transport_test PRIVATE dbcompiler GTest::gtest_main)
gtest_discover_tests(cuda_transport_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

add_executable(stage_execution_test stage_execution_test.cpp)
target_link_libraries(stage_execution_test PRIVATE dbcompiler GTest::gtest_main)
gtest_discover_tests(stage_execution_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

add_executable(exchange_test exchange_test.cpp)
target_link_libraries(exchange_test PRIVATE dbcompiler GTest::gtest_main)
gtest_discover_tests(exchange_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

add_executable(shuffle_test shuffle_test.cpp)
target_link_libraries(shuffle_test PRIVATE dbcompiler GTest::gtest_main)
gtest_discover_tests(shuffle_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

if(DBCOMPILER_ENABLE_CPU_BACKEND)
  # Checks the host kernel bitcode and object files that clang builds for the CPU backend. Reading
  # them with the runtime's LLVM also confirms that this LLVM accepts clang's bitcode. SYSTEM include
  # keeps -Werror from firing on third-party LLVM headers.
  llvm_map_components_to_libnames(host_kernel_build_test_llvm_libs bitreader core object support)
  add_executable(host_kernel_build_test host_kernel_build_test.cpp)
  target_include_directories(host_kernel_build_test SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS})
  target_link_libraries(host_kernel_build_test PRIVATE ${host_kernel_build_test_llvm_libs}
                                                       GTest::gtest_main)
  target_compile_definitions(host_kernel_build_test PRIVATE
    FILTER_KERNEL_HOST_BITCODE_PATH="${FILTER_KERNEL_HOST_BITCODE_PATH}"
    FILTER_KERNEL_HOST_OBJECT_PATH="${FILTER_KERNEL_HOST_OBJECT_PATH}")
  add_dependencies(host_kernel_build_test dbcompiler_host_kernels)
  gtest_discover_tests(host_kernel_build_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
endif()

add_executable(string_id_mapping_test string_id_mapping_test.cpp)
target_link_libraries(string_id_mapping_test PRIVATE dbcompiler GTest::gtest_main)
gtest_discover_tests(string_id_mapping_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

# Each case forms a cluster on this host from processes started from this executable. The control
# plane needs no NIXL.
add_executable(cluster_test cluster_test.cpp)
target_link_libraries(cluster_test PRIVATE dbcompiler GTest::gtest_main)
gtest_discover_tests(cluster_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

# Forms clusters inside one process, and with NIXL also across processes that share the GPU.
add_executable(multi_rank_test multi_rank_test.cpp)
target_link_libraries(multi_rank_test PRIVATE dbcompiler GTest::gtest_main)
if(DBCOMPILER_ENABLE_PARQUET)
  # The file scenario converts its input with parquet_writer.
  target_compile_definitions(multi_rank_test PRIVATE
    DBCOMPILER_PARQUET_WRITER_PATH="$<TARGET_FILE:parquet_writer>")
  add_dependencies(multi_rank_test parquet_writer)
endif()
gtest_discover_tests(multi_rank_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

if(DBCOMPILER_ENABLE_NIXL)
  # Each case starts a peer process from this executable and reads the peer's memory through NIXL.
  add_executable(nixl_transport_test nixl_transport_test.cpp)
  target_link_libraries(nixl_transport_test PRIVATE dbcompiler GTest::gtest_main)
  gtest_discover_tests(nixl_transport_test WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
endif()

add_executable(bloom_partition_test bloom_partition_test.cu)
target_link_libraries(bloom_partition_test PRIVATE dbcompiler GTest::gtest_main)
gtest_discover_tests(bloom_partition_test)
