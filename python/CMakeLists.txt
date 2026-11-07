# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

# nanobind extension module `dbcompiler._native`, built only as part of installing the Python
# package: scikit-build-core (pyproject.toml at the repo root) drives this CMake and installs the
# extension next to the pure-Python sources. Building it any other way would leave a second copy of
# the extension that an import could pick up instead of the installed one.

find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)

# nanobind ships its CMake config inside the Python package; ask the interpreter where it lives.
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_VARIABLE nanobind_ROOT
  OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_native csrc/module.cpp)
target_link_libraries(_native PRIVATE dbcompiler)

# CMake strips the build-tree RPATH at install time, so bake the conda env's lib dir and the
# libNVVM dir into the install RPATH; the installed extension then finds libcudf/libnvvm without
# env activation, at the cost of tying the wheel to the local env (fine for editable installs).
get_filename_component(DBCOMPILER_NVVM_LIB_DIR "${NVVM_LIB}" DIRECTORY)
get_filename_component(DBCOMPILER_PYTHON_BIN_DIR "${Python_EXECUTABLE}" DIRECTORY)
get_filename_component(DBCOMPILER_ENV_PREFIX "${DBCOMPILER_PYTHON_BIN_DIR}" DIRECTORY)
set(DBCOMPILER_PYTHON_RPATH "${DBCOMPILER_ENV_PREFIX}/lib;${DBCOMPILER_NVVM_LIB_DIR}")
if(DBCOMPILER_ENABLE_NIXL)
  # NIXL installs into its own prefix, outside the env's lib dir.
  list(APPEND DBCOMPILER_PYTHON_RPATH "${NIXL_LIBRARY_DIR}")
endif()
set_target_properties(_native PROPERTIES INSTALL_RPATH "${DBCOMPILER_PYTHON_RPATH}")
install(TARGETS _native LIBRARY DESTINATION dbcompiler)
