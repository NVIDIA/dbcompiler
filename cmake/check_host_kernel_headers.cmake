# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

# Fails a host kernel compile that included a header outside the host kernel header allowlist.
#
# Host kernels are compiled by clang without CUDA or rmm include paths and run inside the process
# through the JIT, so they may only include headers that are known to be free of CUDA and rmm. The
# compile writes a dependency file with `-MMD`, which lists the source and every non-system header
# it included. This script compares those headers against the allowlist and, on a violation,
# deletes the compiled output so that the next build compiles and checks the kernel again.
#
# Run with `cmake -P` and these variables:
#   DEPFILE       Dependency file written by the compile.
#   OUTPUT        Compiled bitcode or object file, deleted on a violation.
#   SOURCE        Host kernel source file.
#   PROJECT_ROOT  Project source directory.
#   ALLOWLIST     Comma-separated allowed headers, relative to PROJECT_ROOT.

cmake_minimum_required(VERSION 3.21)

file(READ "${DEPFILE}" depfile_text)
# Join the continuation lines and drop the "<output>:" rule target in front of the dependencies.
string(REPLACE "\\\n" " " depfile_text "${depfile_text}")
string(REGEX REPLACE "^[^:]*:" "" depfile_text "${depfile_text}")
separate_arguments(dependencies UNIX_COMMAND "${depfile_text}")

string(REPLACE "," ";" allowed_headers "${ALLOWLIST}")
file(REAL_PATH "${PROJECT_ROOT}" project_root)
file(REAL_PATH "${SOURCE}" source_path)

set(violations "")
foreach(dependency IN LISTS dependencies)
  file(REAL_PATH "${dependency}" dependency_path)
  if(dependency_path STREQUAL source_path)
    continue()
  endif()
  cmake_path(IS_PREFIX project_root "${dependency_path}" NORMALIZE is_project_file)
  if(is_project_file)
    file(RELATIVE_PATH relative_path "${project_root}" "${dependency_path}")
    if(relative_path IN_LIST allowed_headers)
      continue()
    endif()
  endif()
  list(APPEND violations "${dependency}")
endforeach()

if(violations)
  file(REMOVE "${OUTPUT}")
  list(JOIN violations "\n  " violation_lines)
  message(FATAL_ERROR
    "Host kernel ${SOURCE} includes headers outside DBCOMPILER_HOST_KERNEL_HEADER_ALLOWLIST in "
    "CMakeLists.txt:\n  ${violation_lines}\n"
    "Host kernels may include only headers that are free of CUDA and rmm. Add a header to the "
    "allowlist only after confirming that it and everything it includes meet that rule.")
endif()
