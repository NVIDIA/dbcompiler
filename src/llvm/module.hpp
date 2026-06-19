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

#include <memory>
#include <vector>

namespace llvm {
class LLVMContext;
class Module;
}  // namespace llvm

namespace dbcompiler {

/**
 * @brief Creates a fresh LLVM module configured for libNVVM ingestion.
 *
 * The returned module has the NVPTX64 target triple, NVPTX64 data layout, and NVVM IR version
 * metadata required by libNVVM.
 *
 * @param[in] name Module name used in the emitted LLVM IR.
 * @param[in] context LLVM context that owns the module and metadata.
 *
 * @return Newly allocated NVVM-compatible LLVM module.
 */
[[nodiscard]] std::unique_ptr<llvm::Module> create_nvvm_module(char const* name,
                                                               llvm::LLVMContext& context);

/**
 * @brief Serializes a module's LLVM IR to bitcode bytes.
 *
 * @param[in] module LLVM module to serialize.
 *
 * @return LLVM bitcode buffer ready to wrap as an NvvmSource.
 */
[[nodiscard]] std::vector<char> serialize_to_bitcode(llvm::Module const& module);

}  // namespace dbcompiler
