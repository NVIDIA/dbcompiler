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

#include <dbcompiler/ltoir_module.hpp>

#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>

#include <memory>
#include <string>
#include <utility>
#include <vector>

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

/**
 * @brief Emits and serializes one independently linkable NVVM symbol module.
 *
 * Callers emitting equivalent fragments should pass the same symbol name if they want the
 * serialized bitcode to be identical and eligible for `FragmentCache` reuse. Passing different
 * names produces different bitcode even when the emitted functions are otherwise identical.
 *
 * `preload_columns` is recorded in the returned source; the helper does not verify that it matches
 * the access routes emitted by `emit_function`. Callers should pass exactly the columns the
 * fragment reads from the staged shared-memory tile, or an empty vector if it reads none.
 *
 * @param[in] symbol_name Stable module identifier and exported-symbol name by convention.
 * @param[in] preload_columns Input columns read from the staged shared-memory tile.
 * @param[in] emit_function Callable that emits the module contents.
 *
 * @return Serialized LLVM bitcode and its derived libNVVM program name.
 */
template <typename EmitFunction>
[[nodiscard]] NvvmSource emit_symbol_module(char const* symbol_name,
                                            std::vector<SizeType> preload_columns,
                                            EmitFunction&& emit_function)
{
  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module = create_nvvm_module(symbol_name, context);
  emit_function(*module);
  return NvvmSource{
    serialize_to_bitcode(*module), std::string{symbol_name} + ".bc", std::move(preload_columns)};
}

}  // namespace dbcompiler
