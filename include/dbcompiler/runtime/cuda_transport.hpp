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

#include <dbcompiler/runtime/buffer_transport.hpp>

#include <rmm/cuda_stream_view.hpp>

#include <vector>

namespace dbcompiler {

/// Borrows a CUDA stream on the specified device. Entry points restore the caller's device.
class CUDATransferContext final : public TransferContext {
 public:
  CUDATransferContext(GPUDeviceId device, rmm::cuda_stream_view stream);
  /// Uses the stream's GPU. Default streams use the calling thread's current GPU.
  explicit CUDATransferContext(rmm::cuda_stream_view stream);
  [[nodiscard]] GPUDeviceId device() const { return device_; }
  [[nodiscard]] rmm::cuda_stream_view stream() const { return stream_; }
  [[nodiscard]] std::unique_ptr<TransferCompletion> completion() const override;
  void wait_on(TransferCompletion const& dependency) const override;
  void synchronize() const override;

 private:
  GPUDeviceId device_;
  rmm::cuda_stream_view stream_;
};

/**
 * @brief CUDA copies on borrowed worker streams, with no buffer ownership or query-wide lock.
 *
 * An explicit group restricts device ranges to that group and validates mutual peer capability.
 * GPURuntime enables access to its pools separately. The default constructor supports legacy
 * callers whose allocations and peer access are managed externally. It checks peer capability
 * when a copy crosses devices. Remote descriptors require a different backend.
 */
class CUDATransport final : public BufferTransport {
 public:
  CUDATransport() = default;
  explicit CUDATransport(std::span<GPUDeviceId const> devices);
  void copy_async(std::span<BufferCopy const> copies,
                  TransferContext const& context) const override;

 private:
  std::vector<GPUDeviceId> devices_;
};

}  // namespace dbcompiler
