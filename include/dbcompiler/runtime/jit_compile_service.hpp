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

#include <dbcompiler/types.hpp>

#include <exception>
#include <memory>
#include <vector>

namespace dbcompiler {

class CodeContainer;

/**
 * @brief Compiles code containers on a shared pool of host threads without blocking the caller.
 *
 * Compiling a container compiles every JIT source of each of its link units and then links every
 * unit. `submit` breaks the given containers into these steps, queues them, and returns at once. A
 * link runs on one thread and usually takes far longer than compiling a source, so one query keeps
 * only about as many threads busy as it has link units. Submitting several queries to one service
 * keeps more cores busy, and sharing one bounded pool keeps their threads from oversubscribing the
 * host.
 *
 * Within a submission, units with larger precompiled kernels start first, because their links take
 * longest. Submissions are served in the order they arrive. A unit is linked as soon as its last
 * source has compiled, without waiting for the rest of its submission. A source that appears in
 * several units is compiled separately for each of them. Nothing looks up a previous result by
 * source text, across units or across submissions. There is no fragment deduplication cache on
 * purpose since the LLVM compilation time is far shorter than the link time.
 *
 * A service owns no GPU. Each submission records the CUDA context that is current on the submitting
 * thread, and a worker switches to that context before running the submission's steps, so each
 * linked module is loaded on the submitter's GPU. One service can therefore compile for several
 * GPUs. Workers start when work arrives, up to the thread limit, and remain until the service is
 * destroyed.
 *
 * The handle only tracks the submission. The compiled result stays in the containers passed in,
 * which must remain alive until the submission is ready.
 */
class JitCompileService {
  struct Submission;

 public:
  /**
   * @brief Tracks the progress and outcome of one submission.
   *
   * Handles are cheap to copy. A handle stays usable after its service is destroyed, because the
   * service finishes all submitted work before it goes away. A default-constructed handle tracks
   * nothing, and calling its members throws `LogicError`.
   */
  class Handle {
   public:
    /**
     * @brief Creates an empty handle that tracks no submission.
     */
    Handle() = default;

    /**
     * @brief Returns whether the submission is ready.
     *
     * A submission is ready once every one of its steps has finished or has been skipped.
     *
     * @return `true` if the submission is ready.
     *
     * @throw LogicError if the handle is empty.
     */
    [[nodiscard]] bool is_ready() const;

    /**
     * @brief Blocks until the submission is ready and rethrows its first failure, if any.
     *
     * After a failure, the submission's steps that have not started are skipped. Every container
     * of the submission that did not finish compiling becomes `CompileState::failed`, which is
     * final. Other submissions are unaffected.
     *
     * @throw LogicError if the handle is empty.
     * @throw The first compilation or link failure of the submission, such as a `CUDAError`.
     */
    void wait() const;

   private:
    friend class JitCompileService;

    explicit Handle(std::shared_ptr<Submission> submission);

    std::shared_ptr<Submission> submission_;
  };

  /**
   * @brief Creates a service.
   *
   * Creating a service needs no CUDA context, and no thread starts until work is submitted.
   *
   * @param[in] num_threads Maximum number of worker threads. Zero uses
   *                        `std::thread::hardware_concurrency()`.
   */
  explicit JitCompileService(SizeType num_threads = 0);

  /**
   * @brief Finishes all submitted work, then stops the workers.
   *
   * Must not run concurrently with `submit`.
   */
  ~JitCompileService();

  JitCompileService(JitCompileService const&)            = delete;
  JitCompileService& operator=(JitCompileService const&) = delete;

  /**
   * @brief Queues the compilation of `containers` and returns without waiting for it.
   *
   * The submission records the calling thread's current CUDA context, and its linked modules are
   * loaded on that context's GPU. The containers must stay alive until the submission is ready. A
   * container can belong to only one unfinished submission at a time. Safe to call from several
   * threads at once.
   *
   * @param[in] containers Containers to compile. Each must be in `CompileState::not_compiled`.
   *
   * @return A handle for waiting on the submission and reading its outcome.
   *
   * @throw LogicError if the calling thread has no current CUDA context, or if a container is null,
   *        appears twice, or is not in `CompileState::not_compiled` because it is compiling,
   *        compiled, or failed. Nothing is queued in that case.
   * @throw NotImplementedError if the current GPU's architecture differs from the JIT target.
   */
  [[nodiscard]] Handle submit(std::vector<CodeContainer*> const& containers);

 private:
  struct Impl;

  // As members, these share this class's access to the private compile steps of LinkUnit and the
  // compile state of CodeContainer. run_task and finish run on workers.

  // Runs submission.tasks[task_idx], and links the unit if this was its last source.
  static void run_task(Submission& submission,
                       SizeType task_idx,
                       std::exception_ptr const& context_error);
  // Checks each container. If all of a container's link units linked, the container becomes
  // compiled. Otherwise it becomes failed.
  static void finish(Submission& submission);
  // Returns claimed containers to CompileState::not_compiled when a submit is rejected.
  static void release_claims(std::vector<CodeContainer*> const& containers);

  std::unique_ptr<Impl> impl_;
};

}  // namespace dbcompiler
