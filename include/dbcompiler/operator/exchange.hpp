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

#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/operator/result_sink.hpp>
#include <dbcompiler/runtime/exchange.hpp>

#include <mutex>
#include <vector>

namespace dbcompiler {

/// Publishes each complete input chunk to every receiver configured for broadcast or gather.
class BroadcastGatherSinkOperator : public Operator {
 public:
  explicit BroadcastGatherSinkOperator(std::unique_ptr<ExchangePublication> publication);
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;
  void finalize(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr) override;

 private:
  std::unique_ptr<ExchangePublication> publication_;
};

/// Emits completed deliveries through a receiver's shared cursor after the stage barrier.
class ExchangeSourceOperator : public Operator {
 public:
  explicit ExchangeSourceOperator(std::unique_ptr<ExchangeInput> input);
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;

 private:
  std::unique_ptr<ExchangeInput> input_;
};

/// Collects plain input chunks into a dense table owning every buffer, including string storage.
/// An empty input still returns the supplied schema. Input owners survive finalization's GPU work.
class CollectOperator : public Operator, public ResultSink {
 public:
  explicit CollectOperator(std::vector<DataType> types);
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;
  void finalize(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr) override;
  std::unique_ptr<Table> release_result() override;

 private:
  std::vector<DataType> types_;
  std::mutex mutex_;
  std::vector<std::unique_ptr<Table>> chunks_;
  std::unique_ptr<Table> result_;
};

}  // namespace dbcompiler
