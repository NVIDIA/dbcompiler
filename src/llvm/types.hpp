/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dbcompiler/types.hpp>

namespace llvm {
class LLVMContext;
class Type;
}  // namespace llvm

namespace dbcompiler {

/**
 * @brief Returns the LLVM storage type for the fixed-width buffer of a DataType.
 */
[[nodiscard]] llvm::Type* fixed_width_llvm_type(llvm::LLVMContext& context, DataType type);

}  // namespace dbcompiler
