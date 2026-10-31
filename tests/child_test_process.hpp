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

#include <dbcompiler/error.hpp>

#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

extern char** environ;

namespace dbcompiler::test {

/**
 * @brief Runs this test executable again in a child process with only one test selected.
 *
 * Tests that need other processes re-execute their own binary instead of forking. A process that
 * has initialized CUDA must not fork, and re-executing lets ctest run every case with its own
 * children. The selected test in the child learns its role from environment variables and skips
 * itself when they are absent, so that it does nothing when ctest runs it directly.
 *
 * The child inherits this process's environment, with each `NAME=VALUE` entry of `environment`
 * replacing any variable of the same name, and every descriptor that is not close-on-exec. Its
 * output goes to this process's output.
 */
class ChildTestProcess {
 public:
  ChildTestProcess(std::string const& test_name, std::vector<std::string> const& environment)
  {
    std::string executable = std::filesystem::read_symlink("/proc/self/exe").string();
    std::string filter     = "--gtest_filter=" + test_name;
    std::vector<std::string> entries;
    for (char** entry = environ; *entry != nullptr; ++entry) {
      std::string_view const existing{*entry};
      bool const replaced =
        std::any_of(environment.begin(), environment.end(), [&](std::string const& replacement) {
          std::string_view const name =
            std::string_view{replacement}.substr(0, replacement.find('='));
          return existing.substr(0, existing.find('=')) == name;
        });
      if (!replaced) { entries.emplace_back(existing); }
    }
    entries.insert(entries.end(), environment.begin(), environment.end());
    std::vector<char*> environment_pointers;
    for (std::string& entry : entries) {
      environment_pointers.push_back(entry.data());
    }
    environment_pointers.push_back(nullptr);
    std::array<char*, 3> arguments{executable.data(), filter.data(), nullptr};

    pid_ = fork();
    if (pid_ == 0) {
      execve(executable.c_str(), arguments.data(), environment_pointers.data());
      _exit(127);
    }
    if (pid_ < 0) { throw SystemError{"cannot start a child test process"}; }
  }

  /// Kills the child if it is still running.
  ~ChildTestProcess()
  {
    if (pid_ > 0) {
      kill(pid_, SIGKILL);
      waitpid(pid_, nullptr, 0);
    }
  }

  ChildTestProcess(ChildTestProcess const&)            = delete;
  ChildTestProcess& operator=(ChildTestProcess const&) = delete;

  /**
   * @brief Waits for the child to exit.
   *
   * @return The exit status, or 128 plus the signal number if a signal ended the child. Nothing
   *         if the child did not exit within `timeout`, in which case it is killed.
   */
  std::optional<int> wait_for_exit(std::chrono::milliseconds timeout)
  {
    auto const deadline = std::chrono::steady_clock::now() + timeout;
    while (true) {
      int status        = 0;
      pid_t const ended = waitpid(pid_, &status, WNOHANG);
      if (ended == pid_) {
        pid_ = -1;
        if (WIFEXITED(status)) { return WEXITSTATUS(status); }
        return 128 + WTERMSIG(status);
      }
      if (ended < 0 || std::chrono::steady_clock::now() >= deadline) {
        kill(pid_, SIGKILL);
        waitpid(pid_, nullptr, 0);
        pid_ = -1;
        return std::nullopt;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds{10});
    }
  }

 private:
  pid_t pid_ = -1;
};

}  // namespace dbcompiler::test
