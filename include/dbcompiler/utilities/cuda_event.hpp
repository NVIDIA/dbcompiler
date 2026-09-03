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

#include <rmm/cuda_stream_view.hpp>

#include <cuda_runtime_api.h>

namespace dbcompiler {

/**
 * @brief Owns one CUDA event for the lifetime of the object.
 */
class CudaEvent {
 public:
  /**
   * @brief Creates an event.
   *
   * @param[in] flags Flags for `cudaEventCreateWithFlags`. The default disables timing. Use
   * `cudaEventDefault` to time work with `elapsed_ms()`.
   */
  explicit CudaEvent(unsigned int flags = cudaEventDisableTiming);

  // CUDA keeps a destroyed event alive until every wait already enqueued on it has completed, so an
  // event may go out of scope as soon as its last `stream_wait()` call returns.
  ~CudaEvent();

  CudaEvent(CudaEvent const&)            = delete;
  CudaEvent& operator=(CudaEvent const&) = delete;

  CudaEvent(CudaEvent&& other) noexcept;
  CudaEvent& operator=(CudaEvent&& other) noexcept;

  /**
   * @brief Returns the underlying handle.
   */
  [[nodiscard]] cudaEvent_t get() const noexcept { return event_; }

  /**
   * @brief Records the event after the work currently enqueued on `stream`.
   */
  void record(rmm::cuda_stream_view stream) const;

  /**
   * @brief Makes work enqueued on `stream` after this call wait for the last recorded work.
   */
  void stream_wait(rmm::cuda_stream_view stream) const;

  /**
   * @brief Blocks the calling thread until the last recorded work has completed.
   */
  void synchronize() const;

 private:
  cudaEvent_t event_{};
};

/**
 * @brief Returns the milliseconds between two completed events created with timing enabled.
 */
[[nodiscard]] float elapsed_ms(CudaEvent const& start, CudaEvent const& stop);

}  // namespace dbcompiler
