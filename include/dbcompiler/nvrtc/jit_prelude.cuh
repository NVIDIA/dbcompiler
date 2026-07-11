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

// Shared prelude for runtime NVRTC JIT fragments. The JIT pipeline force-includes this header into
// each fragment (--pre-include) so all fragment translation units start with the same include
// sequence and share a single precompiled header family; see the PCH handling in
// src/ltoir_module.cpp. Fragments may still spell out their own includes after the prelude.
//
// When adding a new NVRTC helper header, include it here so it joins the PCH.

#include <dbcompiler/compression/for_bitpack_device.cuh>
#include <dbcompiler/nvrtc/datetime.cuh>
#include <dbcompiler/nvrtc/row_comparator.cuh>
#include <dbcompiler/nvrtc/row_hasher.cuh>
#include <dbcompiler/nvrtc/string_view.cuh>
#include <dbcompiler/nvrtc/table.cuh>
