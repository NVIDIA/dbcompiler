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

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <type_traits>

/**
 * @brief Macro to check CUDA runtime calls and throw on failure.
 *
 * Clears the CUDA error state before throwing so subsequent calls are not
 * poisoned by a stale error.
 */
#define DBCOMPILER_CUDA_TRY(call)                                                             \
  do {                                                                                        \
    cudaError_t const error = (call);                                                         \
    if (cudaSuccess != error) {                                                               \
      cudaGetLastError();                                                                     \
      throw dbcompiler::CUDAError{std::string{"CUDA error at "} + __FILE__ + ":" +            \
                                  std::to_string(__LINE__) + ": " + cudaGetErrorName(error) + \
                                  " " + cudaGetErrorString(error)};                           \
    }                                                                                         \
  } while (0)

// Stringify a macro argument.
#define DBCOMPILER_STRINGIFY_DETAIL(x) #x

// Stringify a macro argument.
#define DBCOMPILER_STRINGIFY(x) DBCOMPILER_STRINGIFY_DETAIL(x)

/**
 * @brief Macro for checking preconditions that throws when violated.
 *
 * Accepts either two arguments (condition, reason) or three
 * arguments (condition, reason, exception_type). The default
 * exception type is dbcompiler::LogicError.
 *
 * @param _condition Expression that must evaluate to true
 * @param _reason    String literal used as the error message
 * @param _exception_type Optional exception type deriving from std::exception
 */
#define DBCOMPILER_EXPECTS(...)                                                         \
  GET_DBCOMPILER_EXPECTS_MACRO(__VA_ARGS__, DBCOMPILER_EXPECTS_3, DBCOMPILER_EXPECTS_2) \
  (__VA_ARGS__)

#define GET_DBCOMPILER_EXPECTS_MACRO(_1, _2, _3, NAME, ...) NAME

#define DBCOMPILER_EXPECTS_3(_condition, _reason, _exception_type)                         \
  do {                                                                                     \
    static_assert(std::is_base_of_v<std::exception, _exception_type>);                     \
    (_condition) ? static_cast<void>(0)                                                    \
                 : throw _exception_type{"DBCOMPILER failure at: " __FILE__                \
                                         ":" DBCOMPILER_STRINGIFY(__LINE__) ": " _reason}; \
  } while (0)

#define DBCOMPILER_EXPECTS_2(_condition, _reason) \
  DBCOMPILER_EXPECTS_3(_condition, _reason, dbcompiler::LogicError)

namespace dbcompiler {

/**
 * @brief Exception thrown when a logical precondition is violated.
 */
class LogicError : public std::logic_error {
  using std::logic_error::logic_error;
};

/**
 * @brief Exception thrown for CUDA runtime errors.
 */
class CUDAError : public std::runtime_error {
  using std::runtime_error::runtime_error;
};

/**
 * @brief Exception thrown for features that are not yet implemented.
 */
class NotImplementedError : public std::runtime_error {
  using std::runtime_error::runtime_error;
};

}  // namespace dbcompiler
