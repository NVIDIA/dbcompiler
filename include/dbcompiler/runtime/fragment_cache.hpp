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

#include <dbcompiler/ltoir_module.hpp>

#include <functional>
#include <future>
#include <mutex>
#include <string>
#include <unordered_map>

namespace dbcompiler {

/**
 * @brief Deduplicates concurrent compilation of identical JIT inputs.
 *
 * A cache coordinates source compilation across the link units in one compile_in_parallel()
 * batch. The first request for an input performs the compilation, concurrent requests wait for
 * that attempt, and subsequent requests reuse the completed fragment. NVRTC and libNVVM inputs
 * occupy separate key spaces; within each frontend, the exact source or bitcode bytes identify an
 * input.
 *
 * `program_name` is deliberately not part of the identity: it selects the fragment's nvJitLink
 * input name and appears in compiler diagnostics, but the generated code must not depend on it.
 * NVRTC does expand `__FILE__` in the top-level source to the program name, so a source that uses
 * `__FILE__` (directly or through a device `assert`) may be served a fragment carrying another
 * caller's name. Callers must not make code generation depend on `program_name`.
 *
 * The cache is thread-safe and retains successful fragments for its lifetime.
 */
class FragmentCache {
 public:
  /**
   * @brief Compiles an NVRTC source or reuses the fragment for identical CUDA source text.
   *
   * A reused fragment is returned with the requesting `program_name`, zero `compile_ms`, and
   * `deduped` set to true. The caller that performs the compilation receives the compiler's
   * original fragment.
   *
   * If compilation throws, every caller sharing that attempt observes the exception. The failed
   * entry is removed so a later request can try again.
   *
   * @param[in] source The CUDA source to compile or look up
   * @return The compiled or cached fragment
   */
  [[nodiscard]] LTOIRFragment get_or_compile(NvrtcSource const& source);

  /**
   * @brief Compiles a libNVVM source or reuses the fragment for identical bitcode.
   *
   * Uses the exact bitcode bytes as the cache identity and otherwise has the same cache-hit and
   * failure behavior as the NVRTC overload.
   *
   * @param[in] source The LLVM bitcode to compile or look up
   * @return The compiled or cached fragment
   */
  [[nodiscard]] LTOIRFragment get_or_compile(NvvmSource const& source);

 private:
  // Only the caller that inserts `key` invokes `compile_fn`; other callers consume its future.
  [[nodiscard]] LTOIRFragment get_or_compile(std::string const& key,
                                             std::string const& program_name,
                                             std::function<LTOIRFragment()> const& compile_fn);

  std::mutex mutex_;
  std::unordered_map<std::string, std::shared_future<LTOIRFragment>> fragments_;
};

}  // namespace dbcompiler
