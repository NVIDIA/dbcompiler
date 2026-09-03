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
#include <dbcompiler/utilities/cuda_event.hpp>

#include <rmm/cuda_stream_view.hpp>

#include <cuda_runtime_api.h>

#include <utility>

namespace dbcompiler {

CudaEvent::CudaEvent(unsigned int flags)
{ DBCOMPILER_CUDA_TRY(cudaEventCreateWithFlags(&event_, flags)); }

CudaEvent::~CudaEvent()
{
  if (event_ != nullptr) { static_cast<void>(cudaEventDestroy(event_)); }
}

CudaEvent::CudaEvent(CudaEvent&& other) noexcept : event_{std::exchange(other.event_, nullptr)} {}

CudaEvent& CudaEvent::operator=(CudaEvent&& other) noexcept
{
  if (this != &other) {
    if (event_ != nullptr) { static_cast<void>(cudaEventDestroy(event_)); }
    event_ = std::exchange(other.event_, nullptr);
  }
  return *this;
}

void CudaEvent::record(rmm::cuda_stream_view stream) const
{ DBCOMPILER_CUDA_TRY(cudaEventRecord(event_, stream.value())); }

void CudaEvent::stream_wait(rmm::cuda_stream_view stream) const
{ DBCOMPILER_CUDA_TRY(cudaStreamWaitEvent(stream.value(), event_, cudaEventWaitDefault)); }

void CudaEvent::synchronize() const { DBCOMPILER_CUDA_TRY(cudaEventSynchronize(event_)); }

float elapsed_ms(CudaEvent const& start, CudaEvent const& stop)
{
  float milliseconds = 0.0f;
  DBCOMPILER_CUDA_TRY(cudaEventElapsedTime(&milliseconds, start.get(), stop.get()));
  return milliseconds;
}

}  // namespace dbcompiler
