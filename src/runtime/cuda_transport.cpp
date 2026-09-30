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
#include <dbcompiler/runtime/cuda_transport.hpp>
#include <dbcompiler/runtime/topology.hpp>
#include <dbcompiler/utilities/cuda_event.hpp>
#include <dbcompiler/utilities/device.hpp>

#include <rmm/cuda_device.hpp>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <mutex>

namespace dbcompiler {
namespace {
GPUDeviceId stream_device(rmm::cuda_stream_view stream)
{
  int device = 0;
  DBCOMPILER_CUDA_TRY(cudaStreamGetDevice(stream.value(), &device));
  return GPUDeviceId{device};
}

class CUDACompletion final : public TransferCompletion {
 public:
  explicit CUDACompletion(CUDATransferContext const& context) : device_{context.device()}
  {
    CUDADeviceGuard const guard{device_};
    event_ = std::make_unique<CudaEvent>();
    event_->record(context.stream());
  }
  ~CUDACompletion() override
  {
    rmm::cuda_set_device_raii const guard{rmm::cuda_device_id{device_.value}};
    event_.reset();
  }
  TransferStatus status() const override
  {
    CUDADeviceGuard const guard{device_};
    std::lock_guard<std::mutex> const lock{mutex_};
    if (failure_) { return TransferStatus::failed; }
    cudaError_t const result = cudaEventQuery(event_->get());
    if (result == cudaErrorNotReady) { return TransferStatus::pending; }
    remember_error(result);
    return failure_ ? TransferStatus::failed : TransferStatus::succeeded;
  }
  void wait() const override
  {
    CUDADeviceGuard const guard{device_};
    std::lock_guard<std::mutex> const lock{mutex_};
    // Drain even when a prior query has already reported failure.
    remember_error(cudaEventSynchronize(event_->get()));
    if (failure_) { std::rethrow_exception(failure_); }
  }
  void order_after(rmm::cuda_stream_view stream) const
  {
    std::lock_guard<std::mutex> const lock{mutex_};
    if (failure_) { std::rethrow_exception(failure_); }
    event_->stream_wait(stream);
  }

 private:
  void remember_error(cudaError_t result) const
  {
    if (result == cudaSuccess || failure_) { return; }
    try {
      DBCOMPILER_CUDA_TRY(result);
    } catch (...) {
      failure_ = std::current_exception();
    }
  }
  GPUDeviceId device_;
  std::unique_ptr<CudaEvent> event_;
  mutable std::mutex mutex_;
  mutable std::exception_ptr failure_;
};

void validate_range(BufferRange const& range)
{
  DBCOMPILER_EXPECTS(
    range.offset <= range.buffer.bytes && range.bytes <= range.buffer.bytes - range.offset,
    "BufferTransport: range exceeds allocation size");
  DBCOMPILER_EXPECTS(std::holds_alternative<void const*>(range.buffer.address),
                     "CUDATransport cannot copy a remote buffer descriptor",
                     NotImplementedError);
  void const* const address = std::get<void const*>(range.buffer.address);
  if (range.bytes == 0) { return; }
  DBCOMPILER_EXPECTS(
    address != nullptr && range.buffer.location.kind() != MemoryLocation::Kind::empty,
    "BufferTransport: nonempty range requires storage and placement");
  std::uintptr_t const base = reinterpret_cast<std::uintptr_t>(address);
  DBCOMPILER_EXPECTS(
    range.offset <= UINTPTR_MAX - base && range.bytes <= UINTPTR_MAX - base - range.offset,
    "BufferTransport: address range overflows");
}

void const* address(BufferRange const& range)
{
  return static_cast<std::byte const*>(std::get<void const*>(range.buffer.address)) + range.offset;
}
}  // namespace

CUDATransferContext::CUDATransferContext(GPUDeviceId device, rmm::cuda_stream_view stream)
  : device_{device}, stream_{stream}
{
  CUDADeviceGuard const guard{device_};
  int stream_device = 0;
  DBCOMPILER_CUDA_TRY(cudaStreamGetDevice(stream_.value(), &stream_device));
  DBCOMPILER_EXPECTS(stream_device == device_.value,
                     "CUDATransferContext: stream belongs to another device");
}
CUDATransferContext::CUDATransferContext(rmm::cuda_stream_view stream)
  : CUDATransferContext{stream_device(stream), stream}
{
}
std::unique_ptr<TransferCompletion> CUDATransferContext::completion() const
{ return std::make_unique<CUDACompletion>(*this); }
void CUDATransferContext::wait_on(TransferCompletion const& dependency) const
{
  auto const* cuda_completion = dynamic_cast<CUDACompletion const*>(&dependency);
  DBCOMPILER_EXPECTS(cuda_completion != nullptr,
                     "CUDATransferContext cannot wait on another backend",
                     NotImplementedError);
  CUDADeviceGuard const guard{device_};
  cuda_completion->order_after(stream_);
}
void CUDATransferContext::synchronize() const
{
  CUDADeviceGuard const guard{device_};
  stream_.synchronize();
}

CUDATransport::CUDATransport(std::span<GPUDeviceId const> devices)
  : devices_{devices.begin(), devices.end()}
{ MachineTopology::discover().require_mutual_peer_access(devices_); }

void CUDATransport::copy_async(std::span<BufferCopy const> copies,
                               TransferContext const& context) const
{
  auto const* cuda_context = dynamic_cast<CUDATransferContext const*>(&context);
  DBCOMPILER_EXPECTS(cuda_context != nullptr,
                     "CUDATransport requires a CUDA execution context",
                     NotImplementedError);
  CUDADeviceGuard const guard{cuda_context->device()};
  // Validate the complete request before submitting any copies.
  for (BufferCopy const& copy : copies) {
    validate_range(copy.source);
    validate_range(copy.destination);
    DBCOMPILER_EXPECTS(copy.source.bytes == copy.destination.bytes,
                       "BufferTransport: source and destination sizes differ");
    if (copy.source.bytes == 0) { continue; }
    for (MemoryLocation location :
         {copy.source.buffer.location, copy.destination.buffer.location}) {
      if (auto const device = location.device_id(); device && !devices_.empty()) {
        DBCOMPILER_EXPECTS(std::find(devices_.begin(), devices_.end(), *device) != devices_.end(),
                           "CUDATransport: buffer device is outside the selected group");
      }
    }
    auto const source_gpu           = copy.source.buffer.location.device_id();
    auto const destination_gpu      = copy.destination.buffer.location.device_id();
    GPUDeviceId const execution_gpu = cuda_context->device();
    DBCOMPILER_EXPECTS(!destination_gpu || *destination_gpu == execution_gpu,
                       "CUDATransport: device destination must belong to the execution context");
    if (!destination_gpu && source_gpu) {
      DBCOMPILER_EXPECTS(*source_gpu == execution_gpu,
                         "CUDATransport: host copies use the source GPU's context");
    }
    if (source_gpu && destination_gpu && source_gpu != destination_gpu && devices_.empty()) {
      int accessible = 0;
      DBCOMPILER_CUDA_TRY(
        cudaDeviceCanAccessPeer(&accessible, destination_gpu->value, source_gpu->value));
      DBCOMPILER_EXPECTS(
        accessible != 0, "CUDATransport requires direct peer access", NotImplementedError);
    }
    std::uintptr_t const source      = reinterpret_cast<std::uintptr_t>(address(copy.source));
    std::uintptr_t const destination = reinterpret_cast<std::uintptr_t>(address(copy.destination));
    DBCOMPILER_EXPECTS(
      source + copy.source.bytes <= destination || destination + copy.destination.bytes <= source,
      "BufferTransport: overlapping copies are unsupported");
  }
  for (BufferCopy const& copy : copies) {
    if (copy.source.bytes == 0) { continue; }
    void const* source         = address(copy.source);
    void* destination          = const_cast<void*>(address(copy.destination));
    auto const source_gpu      = copy.source.buffer.location.device_id();
    auto const destination_gpu = copy.destination.buffer.location.device_id();
    if (source_gpu && destination_gpu && source_gpu != destination_gpu) {
      DBCOMPILER_CUDA_TRY(cudaMemcpyPeerAsync(destination,
                                              destination_gpu->value,
                                              source,
                                              source_gpu->value,
                                              copy.source.bytes,
                                              cuda_context->stream().value()));
    } else {
      cudaMemcpyKind const kind =
        source_gpu ? (destination_gpu ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost)
                   : (destination_gpu ? cudaMemcpyHostToDevice : cudaMemcpyHostToHost);
      DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(
        destination, source, copy.source.bytes, kind, cuda_context->stream().value()));
    }
  }
}
}  // namespace dbcompiler
