# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(query_common STATIC helper.cpp tpch_common.cpp)
target_link_libraries(query_common PUBLIC dbcompiler)
target_include_directories(query_common PUBLIC ${CMAKE_CURRENT_LIST_DIR})

add_executable(tpch_q1 tpch_q1.cpp)
target_link_libraries(tpch_q1 PRIVATE query_common)

add_executable(tpch_q1_compressed tpch_q1_compressed.cpp)
target_link_libraries(tpch_q1_compressed PRIVATE query_common)

add_executable(tpch_q6 tpch_q6.cpp)
target_link_libraries(tpch_q6 PRIVATE query_common)

add_executable(tpch_q6_compressed tpch_q6_compressed.cpp)
target_link_libraries(tpch_q6_compressed PRIVATE query_common)

add_executable(tpch_q4 tpch_q4.cpp)
target_link_libraries(tpch_q4 PRIVATE query_common)

add_executable(tpch_q4_compressed tpch_q4_compressed.cpp)
target_link_libraries(tpch_q4_compressed PRIVATE query_common)

add_executable(tpch_q21 tpch_q21.cpp)
target_link_libraries(tpch_q21 PRIVATE query_common)

add_executable(tpch_q21_compressed tpch_q21_compressed.cpp)
target_link_libraries(tpch_q21_compressed PRIVATE query_common)

add_executable(tpch_q9 tpch_q9.cpp)
target_link_libraries(tpch_q9 PRIVATE query_common)

add_executable(tpch_q18_compressed tpch_q18_compressed.cpp)
target_link_libraries(tpch_q18_compressed PRIVATE query_common)

add_executable(tpch_q9_compressed tpch_q9_compressed.cpp)
target_link_libraries(tpch_q9_compressed PRIVATE query_common)
