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

/**
 * @brief Macro to check CUDA driver API calls and throw on failure.
 */
#define DBCOMPILER_CU_TRY(call)                                                           \
  do {                                                                                    \
    CUresult const result = (call);                                                       \
    if (CUDA_SUCCESS != result) {                                                         \
      char const* error_name = nullptr;                                                   \
      cuGetErrorName(result, &error_name);                                                \
      throw dbcompiler::CUDAError{std::string{"CUDA driver error at "} + __FILE__ + ":" + \
                                  std::to_string(__LINE__) + ": " +                       \
                                  (error_name ? error_name : "unknown")};                 \
    }                                                                                     \
  } while (0)

/**
 * @brief Macro to check NVRTC calls and throw on failure.
 */
#define DBCOMPILER_NVRTC_TRY(call)                                                                \
  do {                                                                                            \
    nvrtcResult const result = (call);                                                            \
    if (NVRTC_SUCCESS != result) {                                                                \
      throw dbcompiler::CUDAError{std::string{"NVRTC error at "} + __FILE__ + ":" +               \
                                  std::to_string(__LINE__) + ": " + nvrtcGetErrorString(result)}; \
    }                                                                                             \
  } while (0)

/**
 * @brief Macro to check libNVVM calls and throw on failure.
 */
#define DBCOMPILER_NVVM_TRY(call)                                                                \
  do {                                                                                           \
    nvvmResult const result = (call);                                                            \
    if (NVVM_SUCCESS != result) {                                                                \
      throw dbcompiler::CUDAError{std::string{"libNVVM error at "} + __FILE__ + ":" +            \
                                  std::to_string(__LINE__) + ": " + nvvmGetErrorString(result)}; \
    }                                                                                            \
  } while (0)

/**
 * @brief Macro to check nvJitLink calls and throw on failure.
 */
#define DBCOMPILER_NVJITLINK_TRY(call)                                                            \
  do {                                                                                            \
    nvJitLinkResult const result = (call);                                                        \
    if (NVJITLINK_SUCCESS != result) {                                                            \
      throw dbcompiler::CUDAError{std::string{"nvJitLink error at "} + __FILE__ + ":" +           \
                                  std::to_string(__LINE__) + ": code " + std::to_string(result)}; \
    }                                                                                             \
  } while (0)

/**
 * @brief Macro to check nvCOMP host API calls and throw on failure.
 */
#define DBCOMPILER_NVCOMP_TRY(call)                                                    \
  do {                                                                                 \
    nvcompStatus_t const result = (call);                                              \
    if (nvcompSuccess != result) {                                                     \
      throw dbcompiler::NVCompError{std::string{"nvCOMP error at "} + __FILE__ + ":" + \
                                    std::to_string(__LINE__) + ": status " +           \
                                    std::to_string(static_cast<int>(result))};         \
    }                                                                                  \
  } while (0)

/**
 * @brief Macro to check nvPTXCompiler calls and throw on failure. nvPTXCompiler has no
 * error-to-string API, so the numeric result code is reported.
 */
#define DBCOMPILER_NVPTXCOMPILER_TRY(call)                                                        \
  do {                                                                                            \
    nvPTXCompileResult const result = (call);                                                     \
    if (NVPTXCOMPILE_SUCCESS != result) {                                                         \
       throw dbcompiler::CUDAError{std::string{"nvPTXCompiler error at "} + __FILE__ + ":" +       \
                                   std::to_string(__LINE__) + ": code " + std::to_string(result)}; \
     }                                                                                             \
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
 * @brief Exception thrown for nvCOMP errors.
 */
class NVCompError : public std::runtime_error {
  using std::runtime_error::runtime_error;
};

/**
 * @brief Exception thrown when NIXL rejects a registration, metadata exchange, or transfer.
 */
class NIXLError : public std::runtime_error {
  using std::runtime_error::runtime_error;
};

/**
 * @brief Exception thrown when a multi-node cluster cannot form, or when a rank aborts it, leaves
 * it, or loses its control connection.
 */
class ClusterError : public std::runtime_error {
  using std::runtime_error::runtime_error;
};

/**
 * @brief Exception thrown for operating system or runtime environment failures.
 */
class SystemError : public std::runtime_error {
  using std::runtime_error::runtime_error;
};

/**
 * @brief Exception thrown for features that are not yet implemented.
 */
class NotImplementedError : public std::runtime_error {
  using std::runtime_error::runtime_error;
};

}  // namespace dbcompiler
