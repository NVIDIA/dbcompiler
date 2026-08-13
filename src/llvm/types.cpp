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

#include "types.hpp"

#include <dbcompiler/error.hpp>

#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Type.h>

namespace dbcompiler {

llvm::Type* fixed_width_llvm_type(llvm::LLVMContext& context, DataType type)
{
  switch (type.type_id()) {
    case DataType::INT32:
    case DataType::DATE: return llvm::Type::getInt32Ty(context);
    case DataType::INT64:
    case DataType::DECIMAL64:
    case DataType::STRING: return llvm::Type::getInt64Ty(context);
    case DataType::FLOAT32: return llvm::Type::getFloatTy(context);
    case DataType::FLOAT64: return llvm::Type::getDoubleTy(context);
    default: throw NotImplementedError{"fixed-width LLVM type is not supported for this DataType"};
  }
}

}  // namespace dbcompiler
