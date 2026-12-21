# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(query_common STATIC cpp/helper.cpp cpp/tpch_common.cpp)
target_link_libraries(query_common PUBLIC dbcompiler)
target_include_directories(query_common PUBLIC ${CMAKE_CURRENT_LIST_DIR}/cpp)

foreach(query IN ITEMS
    tpch_q1
    tpch_q1_compressed
    tpch_q4
    tpch_q4_compressed
    tpch_q6
    tpch_q6_compressed
    tpch_q9
    tpch_q9_compressed
    tpch_q18_compressed
    tpch_q21
    tpch_q21_compressed
)
  add_executable(${query} cpp/${query}.cpp)
  target_link_libraries(${query} PRIVATE query_common)
endforeach()
