/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-NvidiaProprietary
 */

#include "test_utils.hpp"

#include <dbcompiler/primitive/global_dictionary.hpp>

#include <gtest/gtest.h>

namespace {
class StringIdMappingTest : public dbcompiler::test::TestWithRmm {};

TEST_F(StringIdMappingTest, RestoresOwningDictionaryAndPositions)
{
  for (std::vector<int32_t> const& ids :
       {std::vector<int32_t>{1, 0, 1, 1, 0}, std::vector<int32_t>{}}) {
    auto dictionary =
      dbcompiler::test::make_string_column({"short", "a longer string"}, stream(), mr());
    auto indices = dbcompiler::test::make_int32_column(ids, stream());
    auto output  = dbcompiler::ids_to_strings(*indices, *dictionary, stream(), mr());

    EXPECT_EQ(output->num_rows(), ids.size());
    EXPECT_EQ(output->data_size(), 2 * sizeof(uint64_t));
    ASSERT_NE(output->pos_list(), nullptr);
    EXPECT_EQ(output->pos_list()->size(), ids.size());
    EXPECT_EQ(output->pos_list()->spec().kind(), dbcompiler::CodecKind::plain);
    EXPECT_TRUE(output->data_sequence().slot(0).buffer.owns());
    if (!ids.empty()) { EXPECT_TRUE(output->pos_list()->sequence().slot(0).buffer.owns()); }
    EXPECT_NE(output->data(), dictionary->data());
    if (!ids.empty()) { EXPECT_NE(output->pos_list()->raw_data(), indices->data()); }

    // The result must remain usable after both source columns have been destroyed.
    indices.reset();
    dictionary.reset();
    std::vector<std::string> expected;
    for (int32_t id : ids) {
      expected.push_back(id == 0 ? "short" : "a longer string");
    }
    output->gather_varlen(stream(), mr());
    EXPECT_EQ(dbcompiler::test::read_strings(output.get(), ids.size(), stream(), mr()), expected);
  }
}
}  // namespace
