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
#include <dbcompiler/utilities/fingerprint.hpp>

#include <memory>
#include <string_view>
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

bool LinkUnit::is_compiled() const { return ltoir_module_.has_value(); }

JitTimings LinkUnit::jit_timings() const { return ltoir_module_->jit_timings(); }

SizeType LinkUnit::num_compile_tasks() const
{ return static_cast<SizeType>(nvrtc_sources_.size() + nvvm_sources_.size()); }

void LinkUnit::run_compile_task(SizeType task_idx)
{
  SizeType const num_nvrtc = static_cast<SizeType>(nvrtc_sources_.size());
  if (task_idx < num_nvrtc) {
    ltoir_fragments_[task_idx] = compile_to_ltoir(nvrtc_sources_[task_idx]);
  } else {
    ltoir_fragments_[task_idx] = compile_to_ltoir(nvvm_sources_[task_idx - num_nvrtc]);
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
  DBCOMPILER_EXPECTS(is_compiled(), "CodeContainer::prepare: the container is not compiled");
  for (std::unique_ptr<LinkUnit> const& unit : units_) {
    unit->prepare(device);
  }
}

CompileState CodeContainer::compile_state() const { return state_.load(std::memory_order_acquire); }

bool CodeContainer::is_compiled() const { return compile_state() == CompileState::compiled; }

JitTimings CodeContainer::jit_timings() const
{
  JitTimings totals{};
  for (JitTimings const& timings : unit_timings()) {
    totals.compile_ms += timings.compile_ms;
    totals.fatbin_load_ms += timings.fatbin_load_ms;
    totals.jitlink_ms += timings.jitlink_ms;
    totals.module_load_ms += timings.module_load_ms;
    totals.ltoir_size += timings.ltoir_size;
    totals.kernel_object_size += timings.kernel_object_size;
    totals.cubin_size += timings.cubin_size;
    totals.link_count += timings.link_count;
    totals.module_load_count += timings.module_load_count;
  }
  return totals;
}

std::vector<JitTimings> CodeContainer::unit_timings() const
{
  DBCOMPILER_EXPECTS(is_compiled(),
                     "CodeContainer: timings exist only once the container is compiled");
  std::vector<JitTimings> timings;
  timings.reserve(units_.size());
  for (std::unique_ptr<LinkUnit> const& unit : units_) {
    timings.push_back(unit->jit_timings());
  }
  return timings;
}

std::vector<std::vector<std::string>> CodeContainer::unit_kernel_names() const
{
  std::vector<std::vector<std::string>> names;
  names.reserve(units_.size());
  for (std::unique_ptr<LinkUnit> const& unit : units_) {
    std::vector<std::string>& unit_names = names.emplace_back();
    for (KernelObject const& kernel_object : unit->kernel_objects_) {
      unit_names.push_back(kernel_object.name);
    }
  }
  return names;
}

std::uint64_t CodeContainer::source_fingerprint() const
{
  DBCOMPILER_EXPECTS(compile_state() == CompileState::not_compiled,
                     "CodeContainer: the sources are released once compilation starts");
  Fingerprint fingerprint;
  fingerprint.add(static_cast<std::uint64_t>(units_.size()));
  for (std::unique_ptr<LinkUnit> const& unit : units_) {
    fingerprint.add(static_cast<std::uint64_t>(unit->nvrtc_sources_.size()));
    for (NvrtcSource const& source : unit->nvrtc_sources_) {
      fingerprint.add(std::string_view{source.program_name});
      fingerprint.add(std::string_view{source.source});
    }
    fingerprint.add(static_cast<std::uint64_t>(unit->nvvm_sources_.size()));
    for (NvvmSource const& source : unit->nvvm_sources_) {
      fingerprint.add(std::string_view{source.program_name});
      fingerprint.add(std::string_view{source.bitcode.data(), source.bitcode.size()});
    }
    fingerprint.add(static_cast<std::uint64_t>(unit->kernel_objects_.size()));
    for (KernelObject const& kernel_object : unit->kernel_objects_) {
      fingerprint.add(std::string_view{kernel_object.name});
      for (std::string const& kernel : kernel_object.used_kernels) {
        fingerprint.add(std::string_view{kernel});
      }
    }
  }
  return fingerprint.value();
}

void CodeContainer::add_link_unit(std::vector<NvrtcSource> nvrtc_sources,
                                  std::vector<NvvmSource> nvvm_sources,
                                  std::vector<KernelObject> kernel_objects,
                                  LinkUnit::ResolveFn resolve)
{
  units_.push_back(std::make_unique<LinkUnit>(std::move(nvrtc_sources),
                                              std::move(nvvm_sources),
                                              std::move(kernel_objects),
                                              std::move(resolve)));
}

}  // namespace dbcompiler
