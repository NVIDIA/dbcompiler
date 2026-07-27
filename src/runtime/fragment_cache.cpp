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

#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/runtime/fragment_cache.hpp>

#include <functional>
#include <future>
#include <mutex>
#include <string>
#include <utility>

namespace dbcompiler {

namespace {

// Key prefixes keeping NVRTC source text and libNVVM bitcode in separate key spaces.
constexpr char nvrtc_key_tag = 'r';
constexpr char nvvm_key_tag  = 'v';

std::string make_key(char frontend_tag, char const* bytes, size_t size)
{
  std::string key;
  key.reserve(size + 1);
  key.push_back(frontend_tag);
  key.append(bytes, size);
  return key;
}

}  // namespace

LTOIRFragment FragmentCache::get_or_compile(NvrtcSource const& source)
{
  return get_or_compile(make_key(nvrtc_key_tag, source.source.data(), source.source.size()),
                        source.program_name,
                        [&source] { return compile_to_ltoir(source); });
}

LTOIRFragment FragmentCache::get_or_compile(NvvmSource const& source)
{
  return get_or_compile(make_key(nvvm_key_tag, source.bitcode.data(), source.bitcode.size()),
                        source.program_name,
                        [&source] { return compile_to_ltoir(source); });
}

LTOIRFragment FragmentCache::get_or_compile(std::string const& key,
                                            std::string const& program_name,
                                            std::function<LTOIRFragment()> const& compile_fn)
{
  std::promise<LTOIRFragment> promise;
  std::shared_future<LTOIRFragment> future;
  bool this_caller_compiles = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto [entry, inserted] = fragments_.try_emplace(key);
    if (inserted) {
      entry->second        = promise.get_future().share();
      this_caller_compiles = true;
    }
    future = entry->second;
  }

  if (this_caller_compiles) {
    try {
      LTOIRFragment fragment = compile_fn();
      promise.set_value(fragment);
      return fragment;
    } catch (...) {
      // Publish the failure to every caller sharing this attempt, then evict it so a request after
      // the eviction can start a new compilation.
      promise.set_exception(std::current_exception());
      {
        std::lock_guard<std::mutex> lock(mutex_);
        fragments_.erase(key);
      }
      throw;
    }
  }

  // Cache hit: wait for the producing caller, then invoke fragment's copy constructor.
  LTOIRFragment fragment = future.get();
  fragment.name          = program_name;
  fragment.compile_ms    = 0.0;
  fragment.deduped       = true;
  return fragment;
}

}  // namespace dbcompiler
