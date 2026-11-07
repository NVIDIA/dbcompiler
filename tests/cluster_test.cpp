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

// Most of these tests form a real cluster on this host. The test process starts one process per
// rank by running its own executable with only ClusterRank.Run selected, the launcher's variables
// in the environment, and a scenario name that tells each rank what to do. Each rank checks its
// own observations with gtest, so the test process only checks exit statuses.

#include "child_test_process.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/runtime/cluster_control_plane.hpp>

#include <gtest/gtest.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {
using namespace dbcompiler;
using namespace std::chrono_literals;

constexpr char const* scenario_variable = "DBCOMPILER_CLUSTER_TEST_SCENARIO";
/// The exit status of a rank that the "exit" scenario ends abruptly.
constexpr int abrupt_exit_status = 3;

std::span<std::byte const> as_bytes(std::string const& text)
{ return std::as_bytes(std::span{text.data(), text.size()}); }

/// Distinct blobs of different sizes, including an empty one for rank 1.
ClusterPayload blob_for(int rank)
{
  if (rank == 1) { return {}; }
  std::string const text = "blob of rank " + std::to_string(rank) + std::string(100 * rank, '*');
  std::span<std::byte const> const bytes = as_bytes(text);
  return {bytes.begin(), bytes.end()};
}

/**
 * The payload that `source` addresses to `destination` in barrier `barrier_number`. Most are
 * small, about one in five is empty, and every fiftieth barrier carries megabytes, which take many
 * reads and writes. The first bytes name the barrier, source, and destination, so a payload
 * delivered to the wrong rank or in the wrong barrier does not match.
 */
ClusterPayload payload_for(std::uint64_t barrier_number, int source, int destination)
{
  std::uint64_t const selector = barrier_number * 7 + static_cast<std::uint64_t>(source) * 3 +
                                 static_cast<std::uint64_t>(destination);
  if (selector % 5 == 0) { return {}; }
  std::array<std::uint64_t, 3> const identity{
    barrier_number, static_cast<std::uint64_t>(source), static_cast<std::uint64_t>(destination)};
  std::size_t const bytes =
    sizeof(identity) + (barrier_number % 50 == 25 ? (std::size_t{3} << 20) : 0) + selector % 300;
  ClusterPayload payload(bytes);
  std::memcpy(payload.data(), identity.data(), sizeof(identity));
  for (std::size_t byte_idx = sizeof(identity); byte_idx < bytes; ++byte_idx) {
    payload[byte_idx] = static_cast<std::byte>((selector * 131 + byte_idx) & 0xFF);
  }
  return payload;
}

ClusterControlPlaneOptions test_options()
{
  ClusterControlPlaneOptions options;
  options.bootstrap_timeout = 30s;
  // A bug fails the test instead of hanging it.
  options.barrier_timeout = 30s;
  return options;
}

std::unique_ptr<ClusterControlPlane> join(
  ClusterEnvironment const& environment, ClusterControlPlaneOptions const& options = test_options())
{ return ClusterControlPlane::connect(environment, blob_for(environment.rank), options); }

bool contains(std::string_view text, std::string_view expected)
{ return text.find(expected) != std::string_view::npos; }

/// Expects the next barrier to throw a ClusterError whose message contains every expected part.
void expect_barrier_fails(ClusterControlPlane& cluster,
                          std::vector<std::string> const& expected_parts)
{
  try {
    cluster.barrier();
    ADD_FAILURE() << "The barrier of rank " << cluster.rank() << " succeeded";
  } catch (ClusterError const& error) {
    for (std::string const& expected : expected_parts) {
      EXPECT_TRUE(contains(error.what(), expected))
        << "Rank " << cluster.rank() << " expected \"" << expected << "\" in: " << error.what();
    }
  }
}

/// Expects connect() to throw a ClusterError whose message contains every expected part.
void expect_join_fails(ClusterEnvironment const& environment,
                       ClusterControlPlaneOptions const& options,
                       std::vector<std::string> const& expected_parts)
{
  try {
    std::unique_ptr<ClusterControlPlane> const cluster = join(environment, options);
    ADD_FAILURE() << "Rank " << environment.rank << " joined";
  } catch (ClusterError const& error) {
    for (std::string const& expected : expected_parts) {
      EXPECT_TRUE(contains(error.what(), expected))
        << "Rank " << environment.rank << " expected \"" << expected << "\" in: " << error.what();
    }
  }
}

// The scenarios that each rank of a cluster runs.

void run_payloads(ClusterEnvironment const& environment)
{
  std::unique_ptr<ClusterControlPlane> const cluster = join(environment);
  int const rank                                     = cluster->rank();
  int const world_size                               = cluster->world_size();
  EXPECT_EQ(rank, environment.rank);
  EXPECT_EQ(world_size, environment.world_size);
  EXPECT_EQ(cluster->local_rank(), environment.local_rank);
  std::span<ClusterPayload const> const blobs = cluster->bootstrap_blobs();
  ASSERT_EQ(blobs.size(), static_cast<std::size_t>(world_size));
  for (int source = 0; source < world_size; ++source) {
    EXPECT_TRUE(blobs[static_cast<std::size_t>(source)] == blob_for(source))
      << "Rank " << rank << " holds the wrong blob for rank " << source;
  }

  constexpr std::uint64_t barrier_count = 200;
  for (std::uint64_t barrier_number = 1; barrier_number <= barrier_count; ++barrier_number) {
    if (barrier_number % 10 == 0) {
      cluster->barrier();
      continue;
    }
    std::vector<ClusterPayload> outgoing;
    for (int destination = 0; destination < world_size; ++destination) {
      outgoing.push_back(payload_for(barrier_number, rank, destination));
    }
    std::vector<ClusterPayload> const incoming = cluster->barrier(std::move(outgoing));
    ASSERT_EQ(incoming.size(), static_cast<std::size_t>(world_size));
    for (int source = 0; source < world_size; ++source) {
      ASSERT_TRUE(incoming[static_cast<std::size_t>(source)] ==
                  payload_for(barrier_number, source, rank))
        << "Rank " << rank << " received the wrong payload from rank " << source << " in barrier "
        << barrier_number;
    }
  }
  cluster->barrier();
  // The other ranks leave after the final barrier, which is not a failure.
  if (rank == 0) { std::this_thread::sleep_for(300ms); }
  EXPECT_FALSE(cluster->failure().has_value()) << *cluster->failure();
}

void run_abort(ClusterEnvironment const& environment, int aborting_rank)
{
  std::unique_ptr<ClusterControlPlane> const cluster = join(environment);
  for (int barrier_idx = 0; barrier_idx < 3; ++barrier_idx) {
    cluster->barrier();
  }
  std::string const expected =
    "rank " + std::to_string(aborting_rank) + " aborted: injected failure";
  // When rank 0 aborts, another of its threads does so while its main thread waits in the fourth
  // barrier. Rank 2 enters that barrier only after the abort, so that the barrier cannot complete
  // first. Otherwise every other rank is already waiting when the abort happens.
  if (aborting_rank == 0 && cluster->rank() == 2) { std::this_thread::sleep_for(1s); }
  if (cluster->rank() == aborting_rank) {
    auto abort_later = [&cluster] {
      std::this_thread::sleep_for(200ms);
      cluster->abort("injected failure");
    };
    if (aborting_rank == 0) {
      std::thread aborter{abort_later};
      expect_barrier_fails(*cluster, {expected});
      aborter.join();
    } else {
      abort_later();
      expect_barrier_fails(*cluster, {expected});
    }
    cluster->abort("a second failure");
  } else {
    expect_barrier_fails(*cluster, {expected});
  }
  expect_barrier_fails(*cluster, {expected});
  EXPECT_EQ(cluster->failure(), expected);
}

void run_exit(ClusterEnvironment const& environment, int exiting_rank)
{
  std::unique_ptr<ClusterControlPlane> const cluster = join(environment);
  cluster->barrier();
  cluster->barrier();
  if (cluster->rank() == exiting_rank) {
    std::this_thread::sleep_for(200ms);
    std::_Exit(abrupt_exit_status);
  }
  if (exiting_rank == 0) {
    expect_barrier_fails(*cluster, {"lost its control connection to rank 0"});
  } else {
    expect_barrier_fails(
      *cluster,
      {"rank " + std::to_string(exiting_rank) + " on host", "lost its control connection"});
  }
}

void run_leave(ClusterEnvironment const& environment, int leaving_rank)
{
  std::unique_ptr<ClusterControlPlane> cluster = join(environment);
  cluster->barrier();
  cluster->barrier();
  if (cluster->rank() == leaving_rank) {
    std::this_thread::sleep_for(200ms);
    cluster.reset();
    return;
  }
  expect_barrier_fails(
    *cluster, {"rank " + std::to_string(leaving_rank), "left the cluster before barrier 3"});
}

void run_timeout(ClusterEnvironment const& environment)
{
  ClusterControlPlaneOptions options                 = test_options();
  options.barrier_timeout                            = 500ms;
  std::unique_ptr<ClusterControlPlane> const cluster = join(environment, options);
  cluster->barrier();
  if (cluster->rank() == 1) { std::this_thread::sleep_for(1500ms); }
  // Rank 0 times out first and aborts, so rank 1 sees the same failure.
  expect_barrier_fails(*cluster, {"rank 0 aborted: barrier 2 timed out after 500 ms"});
}

void run_wrong_token(ClusterEnvironment environment)
{
  ClusterControlPlaneOptions options = test_options();
  if (environment.rank == 0) {
    options.bootstrap_timeout = 3s;
    expect_join_fails(environment, options, {"but rank 1 did not join"});
  } else {
    environment.job_token += "-of-another-job";
    expect_join_fails(environment, options, {"rejected rank 1", "the job token does not match"});
  }
}

void run_world_size_mismatch(ClusterEnvironment environment)
{
  char local_host_name[256] = {};
  ASSERT_EQ(gethostname(local_host_name, sizeof(local_host_name) - 1), 0);
  std::string const expected = "rank 1 on host " + std::string{local_host_name} +
                               " was started with world size 3, but rank 0 with world size 2";
  if (environment.rank == 0) {
    expect_join_fails(environment, test_options(), {expected});
  } else {
    environment.world_size = 3;
    expect_join_fails(environment, test_options(), {"rejected rank 1: " + expected});
  }
}

/// The process of one rank. The test is skipped unless ClusterTest started this process.
TEST(ClusterRank, Run)
{
  char const* const scenario_text = std::getenv(scenario_variable);
  if (scenario_text == nullptr) { GTEST_SKIP() << "Runs only as a rank started by ClusterTest"; }
  std::string_view const scenario{scenario_text};
  std::string_view const name = scenario.substr(0, scenario.find(':'));
  int const argument =
    name.size() < scenario.size() ? std::atoi(scenario_text + name.size() + 1) : 0;
  ClusterEnvironment const environment = ClusterEnvironment::from_environment();
  if (name == "payloads") {
    run_payloads(environment);
  } else if (name == "abort") {
    run_abort(environment, argument);
  } else if (name == "exit") {
    run_exit(environment, argument);
  } else if (name == "leave") {
    run_leave(environment, argument);
  } else if (name == "timeout") {
    run_timeout(environment);
  } else if (name == "wrong-token") {
    run_wrong_token(environment);
  } else if (name == "world-size-mismatch") {
    run_world_size_mismatch(environment);
  } else {
    FAIL() << "Unknown scenario " << scenario;
  }
}

/// A port that nothing listens on, outside the range the kernel picks source ports from.
std::uint16_t unused_port()
{
  std::mt19937 generator{std::random_device{}()};
  std::uniform_int_distribution<int> distribution{20000, 29999};
  for (int attempt = 0; attempt < 100; ++attempt) {
    auto const port = static_cast<std::uint16_t>(distribution(generator));
    int const fd    = socket(AF_INET6, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) { continue; }
    int const v6_only = 0;
    setsockopt(fd, IPPROTO_IPV6, IPV6_V6ONLY, &v6_only, sizeof(v6_only));
    sockaddr_in6 address{};
    address.sin6_family = AF_INET6;
    address.sin6_addr   = in6addr_any;
    address.sin6_port   = htons(port);
    bool const free = bind(fd, reinterpret_cast<sockaddr const*>(&address), sizeof(address)) == 0;
    close(fd);
    if (free) { return port; }
  }
  throw SystemError{"cluster test: no unused port"};
}

std::string random_token()
{
  std::random_device device;
  return std::to_string(device()) + "-" + std::to_string(device());
}

/// Starts one process per rank and returns their exit statuses. Ranks start in reverse order, so
/// that the others retry until rank 0 listens.
std::vector<std::optional<int>> run_cluster(int world_size, std::string const& scenario)
{
  std::string const port  = std::to_string(unused_port());
  std::string const token = random_token();
  std::vector<std::unique_ptr<test::ChildTestProcess>> ranks(static_cast<std::size_t>(world_size));
  for (int rank = world_size - 1; rank >= 0; --rank) {
    std::vector<std::string> const environment{"RANK=" + std::to_string(rank),
                                               "WORLD_SIZE=" + std::to_string(world_size),
                                               "LOCAL_RANK=" + std::to_string(rank),
                                               "MASTER_ADDR=localhost",
                                               "MASTER_PORT=" + port,
                                               "DBCOMPILER_JOB_TOKEN=" + token,
                                               std::string{scenario_variable} + "=" + scenario};
    ranks[static_cast<std::size_t>(rank)] =
      std::make_unique<test::ChildTestProcess>("ClusterRank.Run", environment);
  }
  std::vector<std::optional<int>> statuses;
  for (auto& rank : ranks) {
    statuses.push_back(rank->wait_for_exit(2min));
  }
  return statuses;
}

std::vector<std::optional<int>> successes(int world_size)
{ return std::vector<std::optional<int>>(static_cast<std::size_t>(world_size), 0); }

TEST(ClusterTest, BootstrapGathersBlobsAndBarriersDeliverPayloadsInOrder)
{ EXPECT_EQ(run_cluster(3, "payloads"), successes(3)); }

TEST(ClusterTest, AnAbortFailsTheBarriersOfEveryRank)
{
  for (int aborting_rank = 0; aborting_rank < 3; ++aborting_rank) {
    SCOPED_TRACE("rank " + std::to_string(aborting_rank) + " aborts");
    EXPECT_EQ(run_cluster(3, "abort:" + std::to_string(aborting_rank)), successes(3));
  }
}

TEST(ClusterTest, AClosedConnectionFailsTheBarriersOfTheOtherRanks)
{
  for (int exiting_rank : {0, 2}) {
    SCOPED_TRACE("rank " + std::to_string(exiting_rank) + " exits");
    std::vector<std::optional<int>> expected         = successes(3);
    expected[static_cast<std::size_t>(exiting_rank)] = abrupt_exit_status;
    EXPECT_EQ(run_cluster(3, "exit:" + std::to_string(exiting_rank)), expected);
  }
}

TEST(ClusterTest, LeavingBeforeABarrierFailsIt)
{
  for (int leaving_rank : {0, 1}) {
    SCOPED_TRACE("rank " + std::to_string(leaving_rank) + " leaves");
    EXPECT_EQ(run_cluster(3, "leave:" + std::to_string(leaving_rank)), successes(3));
  }
}

TEST(ClusterTest, ABarrierThatTimesOutAbortsTheCluster)
{ EXPECT_EQ(run_cluster(2, "timeout"), successes(2)); }

TEST(ClusterTest, RejectsARankOfAnotherJob)
{ EXPECT_EQ(run_cluster(2, "wrong-token"), successes(2)); }

TEST(ClusterTest, FailsWhenRanksDisagreeOnTheWorldSize)
{ EXPECT_EQ(run_cluster(2, "world-size-mismatch"), successes(2)); }

/// Sets environment variables for one test and restores them afterwards.
class ScopedEnvironment {
 public:
  ~ScopedEnvironment()
  {
    for (auto const& [name, value] : saved_) {
      if (value) {
        setenv(name.c_str(), value->c_str(), 1);
      } else {
        unsetenv(name.c_str());
      }
    }
  }

  void set(std::string const& name, std::optional<std::string> const& value)
  {
    if (std::none_of(
          saved_.begin(), saved_.end(), [&](auto const& entry) { return entry.first == name; })) {
      char const* const previous = std::getenv(name.c_str());
      saved_.emplace_back(name, previous ? std::optional<std::string>{previous} : std::nullopt);
    }
    if (value) {
      setenv(name.c_str(), value->c_str(), 1);
    } else {
      unsetenv(name.c_str());
    }
  }

 private:
  std::vector<std::pair<std::string, std::optional<std::string>>> saved_;
};

void set_launcher_variables(ScopedEnvironment& environment)
{
  environment.set("RANK", "2");
  environment.set("WORLD_SIZE", "4");
  environment.set("LOCAL_RANK", "1");
  environment.set("MASTER_ADDR", "node-0.example");
  environment.set("MASTER_PORT", "29600");
  environment.set("DBCOMPILER_JOB_TOKEN", "token");
}

TEST(ClusterEnvironmentTest, ReadsTheLauncherVariables)
{
  ScopedEnvironment variables;
  set_launcher_variables(variables);
  ClusterEnvironment const environment = ClusterEnvironment::from_environment();
  EXPECT_EQ(environment.rank, 2);
  EXPECT_EQ(environment.world_size, 4);
  EXPECT_EQ(environment.local_rank, 1);
  EXPECT_EQ(environment.master_address, "node-0.example");
  EXPECT_EQ(environment.master_port, 29600);
  EXPECT_EQ(environment.job_token, "token");
}

TEST(ClusterEnvironmentTest, RejectsMissingOrMalformedVariables)
{
  struct Case {
    char const* name;
    std::optional<std::string> value;
  };
  std::vector<Case> const cases{{"RANK", std::nullopt},
                                {"DBCOMPILER_JOB_TOKEN", ""},
                                {"RANK", "4"},
                                {"RANK", "-1"},
                                {"RANK", "1x"},
                                {"WORLD_SIZE", "0"},
                                {"LOCAL_RANK", "four"},
                                {"MASTER_PORT", "0"},
                                {"MASTER_PORT", "65536"}};
  for (Case const& bad : cases) {
    SCOPED_TRACE(std::string{bad.name} + "=" + bad.value.value_or("<unset>"));
    ScopedEnvironment variables;
    set_launcher_variables(variables);
    variables.set(bad.name, bad.value);
    try {
      (void)ClusterEnvironment::from_environment();
      ADD_FAILURE() << "The environment was accepted";
    } catch (ClusterError const& error) {
      EXPECT_TRUE(contains(error.what(), bad.name)) << error.what();
    }
  }
}

TEST(ClusterControlPlaneTest, SingleRankBarriersReturnTheirOwnPayloads)
{
  ClusterPayload const blob = blob_for(0);
  for (std::unique_ptr<ClusterControlPlane> const& cluster :
       {ClusterControlPlane::single_rank(blob), ClusterControlPlane::connect({}, blob)}) {
    EXPECT_EQ(cluster->rank(), 0);
    EXPECT_EQ(cluster->world_size(), 1);
    ASSERT_EQ(cluster->bootstrap_blobs().size(), 1);
    EXPECT_TRUE(cluster->bootstrap_blobs()[0] == blob);

    ClusterPayload const payload               = payload_for(1, 0, 0);
    std::vector<ClusterPayload> const incoming = cluster->barrier({payload});
    ASSERT_EQ(incoming.size(), 1);
    EXPECT_TRUE(incoming[0] == payload);
    EXPECT_THROW((void)cluster->barrier({payload, payload}), LogicError);

    cluster->abort("injected failure");
    EXPECT_EQ(cluster->failure(), "rank 0 aborted: injected failure");
    EXPECT_THROW(cluster->barrier(), ClusterError);
  }
}

TEST(ClusterControlPlaneTest, RejectsAnEnvironmentThatDescribesNoCluster)
{
  ClusterEnvironment environment{1, 2, 0, "localhost", unused_port(), "token"};
  for (auto [rank, world_size] : {std::pair{2, 2}, std::pair{-1, 2}, std::pair{0, 0}}) {
    environment.rank       = rank;
    environment.world_size = world_size;
    EXPECT_THROW((void)ClusterControlPlane::connect(environment, {}), ClusterError);
  }
  environment.rank       = 1;
  environment.world_size = 2;
  environment.job_token  = "";
  EXPECT_THROW((void)ClusterControlPlane::connect(environment, {}), ClusterError);
}

TEST(ClusterControlPlaneTest, AMemberGivesUpWhenRankZeroNeverListens)
{
  ClusterEnvironment const environment{1, 2, 0, "127.0.0.1", unused_port(), "token"};
  ClusterControlPlaneOptions options;
  options.bootstrap_timeout = 300ms;
  auto const start          = std::chrono::steady_clock::now();
  expect_join_fails(environment, options, {"could not connect to rank 0 at 127.0.0.1"});
  EXPECT_LT(std::chrono::steady_clock::now() - start, 5s);
}

TEST(ClusterControlPlaneTest, RankZeroReportsAPortInUse)
{
  std::uint16_t const port = unused_port();
  int const listener       = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
  ASSERT_GE(listener, 0);
  sockaddr_in address{};
  address.sin_family      = AF_INET;
  address.sin_addr.s_addr = htonl(INADDR_ANY);
  address.sin_port        = htons(port);
  ASSERT_EQ(bind(listener, reinterpret_cast<sockaddr const*>(&address), sizeof(address)), 0);
  ASSERT_EQ(listen(listener, 1), 0);
  ClusterEnvironment const environment{0, 2, 0, "localhost", port, "token"};
  expect_join_fails(environment, test_options(), {"another process uses it"});
  close(listener);
}

}  // namespace
