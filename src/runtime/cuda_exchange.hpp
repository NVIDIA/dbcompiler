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
#include <dbcompiler/runtime/exchange.hpp>

#include <memory>
#include <span>

namespace dbcompiler {

struct CUDAExchangeResource {
  GPUDeviceId device;
  rmm::cuda_stream_view stream;
  rmm::device_async_resource_ref mr;
  BufferTransport const* transport = nullptr;
};

/**
 * @brief Delivers tables within a mutually accessible GPU group.
 *
 * Instance indices map round-robin onto resources. Borrowing is the default because setup has
 * enabled access to the group's pools. Disabling it requests independent owning copies, useful
 * for exercising the receive-ownership path also required by a future remote backend.
 * Publications and inputs must be destroyed before this service and its borrowed resources.
 */
class CUDAExchangeRuntime final : public ExchangeRuntime {
 public:
  CUDAExchangeRuntime(std::span<CUDAExchangeResource const> resources,
                      bool borrow_accessible = true);
  ~CUDAExchangeRuntime() override;
  std::unique_ptr<ExchangePublication> make_publication(ExchangeId exchange,
                                                        SizeType producer,
                                                        std::span<SizeType const> receivers,
                                                        StageCompletion& completion) override;
  std::unique_ptr<ExchangeInput> make_input(ExchangeId exchange, SizeType receiver) override;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace dbcompiler
