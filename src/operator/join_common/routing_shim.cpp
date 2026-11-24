/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "routing_shim.hpp"

#include <utility>

namespace dbcompiler::join_common {

NvrtcSource make_hash_routing_shim(char const* physical_name, char const* logical_name)
{
  constexpr char const* params =
    "(ColumnLayout const* cols, void const* shared_base, unsigned int local_idx, "
    "unsigned int global_idx)";
  std::string source;
  source += "#include <dbcompiler/nvrtc/table.hpp>\n";
  source += "using namespace dbcompiler;\n";
  source += "extern \"C\" __device__ unsigned int ";
  source += logical_name;
  source += params;
  source += ";\n";
  source += "extern \"C\" __device__ unsigned int ";
  source += physical_name;
  source += params;
  source += " { return ";
  source += logical_name;
  source += "(cols, shared_base, local_idx, global_idx); }\n";
  return NvrtcSource{std::move(source), std::string{physical_name} + "_shim.cu"};
}

}  // namespace dbcompiler::join_common
