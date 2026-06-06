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

// TODO (2 versions -> 1 version): Revise or delete this file (folds into reduce_kernel.cu) once
// unified to dual-index.
#define DBCOMPILER_REDUCE_WITH_FILTER  1
#define DBCOMPILER_REDUCE_WITH_PRELOAD 1
#include "reduce_kernel_impl.cuh"
