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
#include <dbcompiler/llvm/groupby.hpp>
#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/operator/filter.hpp>
#include <dbcompiler/operator/local_groupby.hpp>
#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/plan/column_descriptor.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/runtime/jit_compile_service.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <cuda.h>
#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <exception>
#include <memory>
#include <numeric>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using dbcompiler::CompileState;
using dbcompiler::CUDAError;
using dbcompiler::FilterCodeContainer;
using dbcompiler::JitCompileService;
using dbcompiler::LogicError;
using dbcompiler::test::make_int32_column;

/// Wraps a predicate body in the dual-index `filter_predicate` signature the filter kernel
/// expects, as in filter_test.cpp.
dbcompiler::NvrtcSource make_predicate(std::string const& body)
{
  std::string source =
    "#include <dbcompiler/compression/for_bitpack_device.cuh>\n"
    "using namespace dbcompiler;\n"
    "extern \"C\" __device__ unsigned int filter_predicate(\n"
    "    ColumnLayout const* cols, void const* shared_base,\n"
    "    unsigned int local_idx, unsigned int global_idx) {\n"
    "  " +
    body + "\n}\n";
  return dbcompiler::NvrtcSource{std::move(source), "predicate.cu"};
}

/// A column-0 integer threshold predicate body, e.g. `("<", 800)`.
std::string make_threshold_predicate(char const* cmp, int threshold)
{
  return std::string{
           "auto const* c = static_cast<int const*>(slot_ptr(cols, 0u));\n"
           "  return c[global_idx] "} +
         cmp + " " + std::to_string(threshold) + ";";
}

/// A source that NVRTC rejects.
dbcompiler::NvrtcSource make_invalid_predicate()
{ return make_predicate("this is not valid C++;"); }

/// SUM(column 1) GROUP BY column 0 with both pre-aggregation paths enabled. That gives six link
/// units, several of which share fragments.
std::unique_ptr<dbcompiler::LocalGroupbyCodeContainer> make_six_unit_container()
{
  using namespace dbcompiler;
  std::vector<ColumnDescriptor> const input_columns{
    ColumnDescriptor{.type = DataType{DataType::INT32}},
    ColumnDescriptor{.type = DataType{DataType::INT64}}};
  std::vector<std::shared_ptr<Expression const>> const keys{
    std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32})};
  std::vector<AggregationNode::Aggregate> const aggregates{
    {std::make_shared<ColumnRefExpression>(1u, DataType{DataType::INT64}),
     AggregationNode::AggregateFunction::SUM}};
  LocalGroupbyBitcode bitcode =
    emit_local_groupby(nullptr, keys, aggregates, input_columns, {}, {});
  return std::make_unique<LocalGroupbyCodeContainer>(std::move(bitcode.hasher_source),
                                                     std::move(bitcode.comparator_source),
                                                     std::move(bitcode.init_source),
                                                     std::move(bitcode.update_source),
                                                     std::move(bitcode.extract_source),
                                                     /*use_preagg=*/true,
                                                     /*use_dict_preagg=*/true);
}

/// Links one empty kernel and records the CUDA context that was current while it linked, which is
/// the context its module was loaded into.
class ContextRecordingContainer : public dbcompiler::CodeContainer {
 public:
  ContextRecordingContainer()
  {
    add_link_unit(
      {dbcompiler::NvrtcSource{R"(extern "C" __global__ void noop() {})", "noop.cu"}},
      {},
      {},
      [this](dbcompiler::LTOIRModule const&) { DBCOMPILER_CU_TRY(cuCtxGetCurrent(&linked_in_)); });
  }

  [[nodiscard]] CUcontext linked_in() const { return linked_in_; }

 private:
  CUcontext linked_in_ = nullptr;
};

/// Runs `task` on a new thread and rethrows its exception, if any, on the calling thread.
template <typename Task>
void run_on_new_thread(Task&& task)
{
  std::exception_ptr error;
  std::thread{[&task, &error] {
    try {
      task();
    } catch (...) {
      error = std::current_exception();
    }
  }}.join();
  if (error) { std::rethrow_exception(error); }
}

class JitCompileServiceTest : public dbcompiler::test::TestWithRmm {
 protected:
  void SetUp() override
  {
    // Initialize the primary context so services constructed on this thread can capture it.
    DBCOMPILER_CUDA_TRY(cudaFree(nullptr));
  }

  /// Filters a fresh 0..999 int32 table through `code` and returns the passing row count.
  dbcompiler::SizeType filtered_row_count(FilterCodeContainer const& code)
  {
    constexpr dbcompiler::SizeType num_rows = 1000;
    std::vector<int32_t> col_data(num_rows);
    std::iota(col_data.begin(), col_data.end(), 0);
    std::vector<std::unique_ptr<dbcompiler::Column>> columns;
    columns.push_back(make_int32_column(col_data, stream()));
    auto table = std::make_unique<dbcompiler::Table>(num_rows, std::move(columns));

    dbcompiler::FilterOperator filter(&code);
    std::unique_ptr<dbcompiler::Table> result;
    filter.execute(std::move(table), result, stream(), mr());
    return result->num_rows();
  }
};

TEST_F(JitCompileServiceTest, BackToBackSubmissionsCompileAndRun)
{
  JitCompileService service;
  FilterCodeContainer above_100(make_predicate(make_threshold_predicate(">", 100)));
  FilterCodeContainer below_800(make_predicate(make_threshold_predicate("<", 800)));
  FilterCodeContainer all_pass(make_predicate("return true;"));

  JitCompileService::Handle const first  = service.submit({&above_100, &below_800});
  JitCompileService::Handle const second = service.submit({&all_pass});
  second.wait();
  first.wait();

  EXPECT_TRUE(first.is_ready());
  EXPECT_TRUE(second.is_ready());
  EXPECT_EQ(filtered_row_count(above_100), 899u);
  EXPECT_EQ(filtered_row_count(below_800), 800u);
  EXPECT_EQ(filtered_row_count(all_pass), 1000u);
}

TEST_F(JitCompileServiceTest, FailureStaysWithinItsSubmission)
{
  JitCompileService service;
  FilterCodeContainer bad(make_invalid_predicate());
  FilterCodeContainer good(make_predicate(make_threshold_predicate("<", 250)));

  JitCompileService::Handle const failing = service.submit({&bad});
  JitCompileService::Handle const passing = service.submit({&good});

  EXPECT_THROW(failing.wait(), CUDAError);
  EXPECT_THROW(failing.wait(), CUDAError);
  EXPECT_NO_THROW(passing.wait());
  EXPECT_EQ(bad.compile_state(), CompileState::failed);
  EXPECT_EQ(good.compile_state(), CompileState::compiled);
  EXPECT_EQ(filtered_row_count(good), 250u);
}

TEST_F(JitCompileServiceTest, FailureIsFinalForEveryUnfinishedContainer)
{
  // One worker runs the steps in submission order. The filters link the same kernel object, so
  // nothing reorders them. The first container links before the invalid source fails, and the
  // last container's step is skipped.
  JitCompileService service{1};
  FilterCodeContainer linked_first(make_predicate("return true;"));
  FilterCodeContainer bad(make_invalid_predicate());
  FilterCodeContainer skipped(make_predicate(make_threshold_predicate(">", 100)));

  JitCompileService::Handle const handle = service.submit({&linked_first, &bad, &skipped});
  EXPECT_THROW(handle.wait(), CUDAError);
  EXPECT_EQ(linked_first.compile_state(), CompileState::compiled);
  EXPECT_EQ(bad.compile_state(), CompileState::failed);
  EXPECT_EQ(skipped.compile_state(), CompileState::failed);
  EXPECT_EQ(filtered_row_count(linked_first), 1000u);

  // Failure is final, even for a container whose own step never ran.
  EXPECT_THROW((void)service.submit({&skipped}), LogicError);
  EXPECT_THROW((void)service.submit({&bad}), LogicError);
  EXPECT_EQ(skipped.compile_state(), CompileState::failed);
}

TEST_F(JitCompileServiceTest, StateTracksCompilationAndGuardsAccessors)
{
  JitCompileService service;
  FilterCodeContainer code(make_predicate(make_threshold_predicate("<", 800)));
  EXPECT_EQ(code.compile_state(), CompileState::not_compiled);
  EXPECT_THROW((void)code.jit_timings(), LogicError);
  EXPECT_THROW((void)code.unit_timings(), LogicError);
  EXPECT_THROW(code.prepare(dbcompiler::GPUDeviceId{0}), LogicError);

  JitCompileService::Handle const handle = service.submit({&code});
  // Reading the state while workers compile is safe. The submission may already be done.
  CompileState const in_flight = code.compile_state();
  EXPECT_TRUE(in_flight == CompileState::compiling || in_flight == CompileState::compiled);
  handle.wait();

  EXPECT_EQ(code.compile_state(), CompileState::compiled);
  EXPECT_TRUE(code.is_compiled());
  EXPECT_EQ(code.jit_timings().link_count, 1u);
  EXPECT_EQ(code.unit_timings().size(), 1u);
  EXPECT_EQ(filtered_row_count(code), 800u);
}

TEST_F(JitCompileServiceTest, OneWorkerLinksEveryUnitOfAMultiUnitContainer)
{
  // The worker that compiles a unit's last source links that unit itself. With one worker, the
  // links interleave with the remaining compiles instead of waiting for another thread.
  JitCompileService service{1};
  std::unique_ptr<dbcompiler::LocalGroupbyCodeContainer> code = make_six_unit_container();
  service.submit({code.get()}).wait();

  EXPECT_TRUE(code->is_compiled());
  std::vector<dbcompiler::JitTimings> const unit_timings = code->unit_timings();
  ASSERT_EQ(unit_timings.size(), 6u);
  for (dbcompiler::JitTimings const& timings : unit_timings) {
    EXPECT_EQ(timings.link_count, 1u);
    EXPECT_GT(timings.cubin_size, 0u);
  }
  EXPECT_EQ(code->jit_timings().link_count, 6u);
}

TEST_F(JitCompileServiceTest, DestructorFinishesSubmittedWork)
{
  FilterCodeContainer code(make_predicate(make_threshold_predicate("<", 800)));
  JitCompileService::Handle handle;
  {
    JitCompileService service;
    handle = service.submit({&code});
  }
  EXPECT_TRUE(handle.is_ready());
  EXPECT_NO_THROW(handle.wait());
  EXPECT_EQ(filtered_row_count(code), 800u);
}

TEST_F(JitCompileServiceTest, CreatingAServiceNeedsNoContext)
{
  // A new thread has no current CUDA context until it makes a CUDA runtime call, yet it can create
  // a service. Only submissions need a context.
  std::unique_ptr<JitCompileService> service;
  run_on_new_thread([&service] { service = std::make_unique<JitCompileService>(); });
  FilterCodeContainer code(make_predicate("return true;"));
  service->submit({&code}).wait();
  EXPECT_EQ(filtered_row_count(code), 1000u);
}

TEST_F(JitCompileServiceTest, SubmitRequiresACurrentContext)
{
  JitCompileService service;
  FilterCodeContainer code(make_predicate("return true;"));
  EXPECT_THROW(run_on_new_thread([&] { (void)service.submit({&code}); }), LogicError);
  // The rejected submit claimed nothing, so the container can still be submitted.
  EXPECT_EQ(code.compile_state(), CompileState::not_compiled);
  service.submit({&code}).wait();
  EXPECT_EQ(filtered_row_count(code), 1000u);
}

TEST_F(JitCompileServiceTest, WorkerSwitchesToEachSubmissionsContext)
{
  // One worker links a submission made under a second context on this GPU, then one made under
  // this thread's primary context. Each must link, and load its module, under its own context.
  JitCompileService service{1};
  CUdevice device{};
  DBCOMPILER_CU_TRY(cuDeviceGet(&device, 0));
  CUcontext primary_context = nullptr;
  DBCOMPILER_CU_TRY(cuCtxGetCurrent(&primary_context));
  CUcontext other_context = nullptr;
  {
    ContextRecordingContainer in_other_context;
    run_on_new_thread([&] {
      DBCOMPILER_CU_TRY(cuCtxCreate(&other_context, nullptr, 0, device));
      service.submit({&in_other_context}).wait();
    });
    ContextRecordingContainer in_primary_context;
    service.submit({&in_primary_context}).wait();

    EXPECT_NE(other_context, primary_context);
    EXPECT_EQ(in_other_context.linked_in(), other_context);
    EXPECT_EQ(in_primary_context.linked_in(), primary_context);
  }
  // The containers, and the module loaded into the second context, are gone before it is.
  DBCOMPILER_CU_TRY(cuCtxDestroy(other_context));
}

TEST_F(JitCompileServiceTest, RejectsContainersThatAreCompiledOrInFlight)
{
  JitCompileService service;
  FilterCodeContainer code(make_predicate("return true;"));
  FilterCodeContainer other(make_predicate(make_threshold_predicate(">", 100)));

  JitCompileService::Handle const handle = service.submit({&code});
  // Whether or not the first submission has finished, `code` is in flight or compiled.
  EXPECT_THROW((void)service.submit({&code}), LogicError);
  handle.wait();
  EXPECT_THROW((void)service.submit({&code}), LogicError);

  // A rejected submission queues nothing and returns the containers it claimed to not compiled.
  EXPECT_THROW((void)service.submit({&other, &code}), LogicError);
  EXPECT_THROW((void)service.submit({&other, &other}), LogicError);
  EXPECT_THROW((void)service.submit({&other, nullptr}), LogicError);
  EXPECT_EQ(other.compile_state(), CompileState::not_compiled);
  service.submit({&other}).wait();
  EXPECT_EQ(filtered_row_count(other), 899u);
}

TEST_F(JitCompileServiceTest, EmptySubmissionsAndHandles)
{
  JitCompileService service;
  JitCompileService::Handle const nothing = service.submit({});
  EXPECT_TRUE(nothing.is_ready());
  EXPECT_NO_THROW(nothing.wait());

  JitCompileService::Handle const empty;
  EXPECT_THROW((void)empty.is_ready(), LogicError);
  EXPECT_THROW(empty.wait(), LogicError);
}

}  // namespace
