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

#include "../src/runtime/pipeline_lifetime.hpp"

#include <dbcompiler/error.hpp>

#include <gtest/gtest.h>

#include <vector>

namespace {

using dbcompiler::Pipeline;
using dbcompiler::PipelineLifetimeTracker;

TEST(PipelineLifetimeTrackerTest, ReleasesQ4OwnersAfterTheirLastConsumerCompletes)
{
  std::vector<Pipeline> pipelines(4);
  pipelines[1].execution_dependencies = {0};     // Probe reads the build.
  pipelines[2].execution_dependencies = {0, 1};  // Emit reads build chunks and probe mask.
  pipelines[3].execution_dependencies = {2};     // Sort emits the grouped result.

  PipelineLifetimeTracker lifetime{pipelines};
  EXPECT_EQ(lifetime.remaining_references(0), 2);
  EXPECT_EQ(lifetime.remaining_references(1), 1);
  EXPECT_EQ(lifetime.remaining_references(2), 1);

  lifetime.release_completion_dependencies(0);
  EXPECT_FALSE(lifetime.can_release(0));

  lifetime.release_completion_dependencies(1);
  EXPECT_EQ(lifetime.remaining_references(0), 1);
  EXPECT_FALSE(lifetime.can_release(1));

  lifetime.release_completion_dependencies(2);
  EXPECT_TRUE(lifetime.can_release(0));
  EXPECT_TRUE(lifetime.can_release(1));
  EXPECT_FALSE(lifetime.can_release(2));
  lifetime.release_retained_dependencies(1);
  lifetime.release_retained_dependencies(0);

  lifetime.release_completion_dependencies(3);
  EXPECT_TRUE(lifetime.can_release(2));
  EXPECT_TRUE(lifetime.can_release(3));
}

TEST(PipelineLifetimeTrackerTest, RetainedProvenanceReleasesWithTheDependentResidue)
{
  std::vector<Pipeline> pipelines(3);
  pipelines[1].retained_provenance_dependencies = {0};
  pipelines[2].execution_dependencies           = {1};

  PipelineLifetimeTracker lifetime{pipelines};
  lifetime.release_completion_dependencies(0);
  lifetime.release_completion_dependencies(1);
  EXPECT_FALSE(lifetime.can_release(0));
  EXPECT_FALSE(lifetime.can_release(1));

  lifetime.release_completion_dependencies(2);
  ASSERT_TRUE(lifetime.can_release(1));
  lifetime.release_retained_dependencies(1);
  EXPECT_TRUE(lifetime.can_release(0));
}

TEST(PipelineLifetimeTrackerTest, ExecutionStateReleasableWhileRetainedClaimsRemain)
{
  std::vector<Pipeline> pipelines(3);
  // Pipeline 1 reads pipeline 0 and then retains views of its storage in the completed sink.
  pipelines[1].execution_dependencies           = {0};
  pipelines[1].retained_provenance_dependencies = {0};
  pipelines[2].execution_dependencies           = {1};

  PipelineLifetimeTracker lifetime{pipelines};
  EXPECT_EQ(lifetime.remaining_references(0), 2);

  lifetime.release_completion_dependencies(0);
  EXPECT_FALSE(lifetime.can_release_execution_state(0));

  lifetime.release_completion_dependencies(1);
  // Only the retained view remains, so pipeline 0 may discard non-storage execution state without
  // destroying its endpoint.
  EXPECT_TRUE(lifetime.can_release_execution_state(0));
  EXPECT_FALSE(lifetime.can_release(0));

  lifetime.release_completion_dependencies(2);
  ASSERT_TRUE(lifetime.can_release(1));
  lifetime.release_retained_dependencies(1);
  EXPECT_TRUE(lifetime.can_release(0));
}

TEST(PipelineLifetimeTrackerTest, KeepsSharedOwnerThroughEveryBorrowingConsumer)
{
  std::vector<Pipeline> pipelines(3);
  pipelines[1].execution_dependencies = {0};
  pipelines[2].execution_dependencies = {0};

  PipelineLifetimeTracker lifetime{pipelines};
  EXPECT_EQ(lifetime.remaining_references(0), 2);

  lifetime.release_completion_dependencies(0);
  EXPECT_FALSE(lifetime.can_release(0));

  lifetime.release_completion_dependencies(1);
  EXPECT_EQ(lifetime.remaining_references(0), 1);
  EXPECT_FALSE(lifetime.can_release(0));

  lifetime.release_completion_dependencies(2);
  EXPECT_TRUE(lifetime.can_release(0));
}

TEST(PipelineLifetimeTrackerTest, RejectsDependenciesOnTheSameOrLaterPipeline)
{
  std::vector<Pipeline> pipelines(2);
  pipelines[0].execution_dependencies = {0};
  EXPECT_THROW((void)PipelineLifetimeTracker{pipelines}, dbcompiler::LogicError);

  pipelines[0].execution_dependencies.clear();
  pipelines[1].execution_dependencies = {2};
  EXPECT_THROW((void)PipelineLifetimeTracker{pipelines}, dbcompiler::LogicError);
}

}  // namespace
