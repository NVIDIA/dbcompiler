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

#include <dbcompiler/error.hpp>
#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/runtime/fragment_cache.hpp>

#include <memory>
#include <utility>
#include <vector>

namespace dbcompiler {

LinkUnit::LinkUnit(std::vector<NvrtcSource> nvrtc_sources,
                   std::vector<NvvmSource> nvvm_sources,
                   std::vector<KernelObject> kernel_objects,
                   ResolveFn resolve)
  : nvrtc_sources_{std::move(nvrtc_sources)},
    nvvm_sources_{std::move(nvvm_sources)},
    kernel_objects_{std::move(kernel_objects)},
    // Pre-size the fragment slots so concurrent run_compile_task calls write directly into
    // separate slots.
    ltoir_fragments_(nvrtc_sources_.size() + nvvm_sources_.size()),
    resolve_{std::move(resolve)}
{
}

void LinkUnit::compile()
{
  DBCOMPILER_EXPECTS(!is_compiled(), "LinkUnit::compile() called more than once");
  SizeType const num_tasks = num_compile_tasks();
  for (SizeType task_idx = 0; task_idx < num_tasks; ++task_idx) {
    run_compile_task(task_idx, /*fragment_cache=*/nullptr);
  }
  link_and_resolve();
}

bool LinkUnit::is_compiled() const { return ltoir_module_.has_value(); }

JitTimings LinkUnit::jit_timings() const { return ltoir_module_->jit_timings(); }

SizeType LinkUnit::num_compile_tasks() const
{ return static_cast<SizeType>(nvrtc_sources_.size() + nvvm_sources_.size()); }

void LinkUnit::run_compile_task(SizeType task_idx, FragmentCache* fragment_cache)
{
  SizeType const num_nvrtc = static_cast<SizeType>(nvrtc_sources_.size());
  if (task_idx < num_nvrtc) {
    NvrtcSource const& source = nvrtc_sources_[task_idx];
    ltoir_fragments_[task_idx] =
      fragment_cache ? fragment_cache->get_or_compile(source) : compile_to_ltoir(source);
  } else {
    NvvmSource const& source = nvvm_sources_[task_idx - num_nvrtc];
    ltoir_fragments_[task_idx] =
      fragment_cache ? fragment_cache->get_or_compile(source) : compile_to_ltoir(source);
  }
}

void LinkUnit::link_and_resolve()
{
  DBCOMPILER_EXPECTS(!is_compiled(), "LinkUnit compiled more than once");
  // Resolve against a local module and commit only after success, so a resolution failure does not
  // leave the unit marked compiled with partial kernel handles.
  LTOIRModule module{ltoir_fragments_, kernel_objects_};
  if (resolve_) { resolve_(module); }
  ltoir_module_.emplace(std::move(module));
  // Release the sources, the intermediate LTO IR, and the resolve hook's captured state. Only the
  // linked cubin and its device-specific modules are needed from here on.
  nvrtc_sources_   = {};
  nvvm_sources_    = {};
  ltoir_fragments_ = {};
  resolve_         = nullptr;
}

void LinkUnit::prepare(GPUDeviceId device) const
{
  DBCOMPILER_EXPECTS(is_compiled(), "Link unit has not been compiled");
  ltoir_module_->prepare(device);
}

void CodeContainer::prepare(GPUDeviceId device) const
{
  for (auto const& unit : units_) {
    unit->prepare(device);
  }
}

void CodeContainer::compile()
{
  for (std::unique_ptr<LinkUnit> const& unit : units_) {
    unit->compile();
  }
}

bool CodeContainer::is_compiled() const
{
  for (std::unique_ptr<LinkUnit> const& unit : units_) {
    if (!unit->is_compiled()) { return false; }
  }
  return true;
}

JitTimings CodeContainer::jit_timings() const
{
  JitTimings totals{};
  for (std::unique_ptr<LinkUnit> const& unit : units_) {
    JitTimings const unit_timings = unit->jit_timings();
    totals.compile_ms += unit_timings.compile_ms;
    totals.fatbin_load_ms += unit_timings.fatbin_load_ms;
    totals.jitlink_ms += unit_timings.jitlink_ms;
    totals.module_load_ms += unit_timings.module_load_ms;
    totals.ltoir_size += unit_timings.ltoir_size;
    totals.kernel_object_size += unit_timings.kernel_object_size;
    totals.cubin_size += unit_timings.cubin_size;
    totals.deduped_fragments += unit_timings.deduped_fragments;
    totals.link_count += unit_timings.link_count;
    totals.module_load_count += unit_timings.module_load_count;
  }
  return totals;
}

LinkUnit& CodeContainer::add_link_unit(std::vector<NvrtcSource> nvrtc_sources,
                                       std::vector<NvvmSource> nvvm_sources,
                                       std::vector<KernelObject> kernel_objects,
                                       LinkUnit::ResolveFn resolve)
{
  units_.push_back(std::make_unique<LinkUnit>(std::move(nvrtc_sources),
                                              std::move(nvvm_sources),
                                              std::move(kernel_objects),
                                              std::move(resolve)));
  return *units_.back();
}

}  // namespace dbcompiler
