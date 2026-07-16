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

NvrtcSource make_hash_routing_shim_legacy(char const* physical_name, char const* logical_name)
{
  std::string source;
  source += "extern \"C\" __device__ unsigned int ";
  source += logical_name;
  source += "(void const* const* columns, unsigned int row_idx);\n";
  source += "extern \"C\" __device__ unsigned int ";
  source += physical_name;
  source += "(void const* const* columns, unsigned int row_idx) { return ";
  source += logical_name;
  source += "(columns, row_idx); }\n";
  return NvrtcSource{std::move(source), std::string{physical_name} + "_shim.cu"};
}

}  // namespace dbcompiler::join_common
