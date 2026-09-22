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

#include "test_utils.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/runtime/execute.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <gtest/gtest.h>

#include <memory>
#include <utility>
#include <vector>

namespace {

using namespace dbcompiler;

std::unique_ptr<Table> make_marker_table(SizeType marker)
{ return std::make_unique<Table>(marker, std::vector<std::unique_ptr<Column>>{}); }

class MarkerSource final : public Operator {
 public:
  explicit MarkerSource(std::vector<SizeType> markers) : markers_{std::move(markers)} {}

  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view,
                        rmm::device_async_resource_ref) override
  {
    DBCOMPILER_EXPECTS(input == nullptr, "MarkerSource input must be null");
    SizeType const marker_idx = next_marker_++;
    if (marker_idx >= markers_.size()) {
      output = nullptr;
      return OperatorState::finished;
    }
    output = make_marker_table(markers_[marker_idx]);
    return marker_idx + 1 < markers_.size() ? OperatorState::has_more_output
                                            : OperatorState::finished;
  }

 private:
  std::vector<SizeType> markers_;
  SizeType next_marker_{0};
};

class TailOperator final : public Operator {
 public:
  explicit TailOperator(std::vector<SizeType> tail_markers) : tail_markers_{std::move(tail_markers)}
  {
  }

  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view,
                        rmm::device_async_resource_ref) override
  {
    DBCOMPILER_EXPECTS(input != nullptr, "TailOperator input must not be null");
    executed_markers_.push_back(input->num_rows());
    output = std::move(input);
    return OperatorState::finished;
  }

  OperatorState drain(std::unique_ptr<Table>& output,
                      rmm::cuda_stream_view,
                      rmm::device_async_resource_ref) override
  {
    if (next_tail_ >= tail_markers_.size()) {
      output = nullptr;
      return OperatorState::finished;
    }
    output = make_marker_table(tail_markers_[next_tail_]);
    ++next_tail_;
    return next_tail_ < tail_markers_.size() ? OperatorState::has_more_output
                                             : OperatorState::finished;
  }

  [[nodiscard]] std::vector<SizeType> executed_markers() const { return executed_markers_; }

 private:
  std::vector<SizeType> tail_markers_;
  SizeType next_tail_{0};
  std::vector<SizeType> executed_markers_;
};

class RecordingSink final : public Operator {
 public:
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view,
                        rmm::device_async_resource_ref) override
  {
    DBCOMPILER_EXPECTS(input != nullptr, "RecordingSink input must not be null");
    markers_.push_back(input->num_rows());
    output = nullptr;
    return OperatorState::finished;
  }

  [[nodiscard]] std::vector<SizeType> markers() const { return markers_; }

 private:
  std::vector<SizeType> markers_;
};

class ExecuteTest : public dbcompiler::test::TestWithRmm {};

TEST_F(ExecuteTest, RoutesDrainOutputsThroughOnlyTheRemainingPipelineSuffix)
{
  MarkerSource source{{1, 2}};
  TailOperator first_tail{{10, 11}};
  TailOperator second_tail{{20}};
  RecordingSink sink;
  std::vector<Operator*> pipeline{&source, &first_tail, &second_tail, &sink};

  execute_single_thread(pipeline, stream(), mr());

  EXPECT_EQ(first_tail.executed_markers(), (std::vector<SizeType>{1, 2}));
  EXPECT_EQ(second_tail.executed_markers(), (std::vector<SizeType>{1, 2, 10, 11}));
  EXPECT_EQ(sink.markers(), (std::vector<SizeType>{1, 2, 10, 11, 20}));
}

}  // namespace
