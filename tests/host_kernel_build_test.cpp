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

// Checks the two forms that clang builds for each host kernel. The bitcode must leave the fragment
// as a declaration for the runtime to link in, and the object file must import it as an undefined
// symbol. Reading both with the runtime's LLVM also confirms that this LLVM accepts clang's
// bitcode, which holds only while clang and LLVM come from the same release.

#include <gtest/gtest.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/IR/Attributes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/Object/ObjectFile.h>
#include <llvm/Object/SymbolicFile.h>
#include <llvm/Support/Error.h>
#include <llvm/Support/MemoryBuffer.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

std::unique_ptr<llvm::Module> read_bitcode(char const* path, llvm::LLVMContext& context)
{
  llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> buffer = llvm::MemoryBuffer::getFile(path);
  if (!buffer) {
    ADD_FAILURE() << "cannot read " << path << ": " << buffer.getError().message();
    return nullptr;
  }
  llvm::Expected<std::unique_ptr<llvm::Module>> module =
    llvm::parseBitcodeFile(buffer.get()->getMemBufferRef(), context);
  if (!module) {
    ADD_FAILURE() << "cannot parse " << path << ": " << llvm::toString(module.takeError());
    return nullptr;
  }
  return std::move(*module);
}

TEST(HostKernelBuildTest, FilterBitcodeDeclaresPredicateAndDefinesKernel)
{
  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module = read_bitcode(FILTER_KERNEL_HOST_BITCODE_PATH, context);
  ASSERT_NE(module, nullptr);

  llvm::Function const* predicate = module->getFunction("filter_predicate");
  ASSERT_NE(predicate, nullptr);
  EXPECT_TRUE(predicate->isDeclaration());

  llvm::Function const* kernel = module->getFunction("host_filter_kernel");
  ASSERT_NE(kernel, nullptr);
  EXPECT_FALSE(kernel->isDeclaration());
  EXPECT_TRUE(kernel->hasExternalLinkage());

  for (llvm::Function const& function : *module) {
    if (function.isDeclaration()) { continue; }
    // `optnone` would stop the runtime pipeline from optimizing the kernel at all.
    EXPECT_FALSE(function.hasFnAttribute(llvm::Attribute::OptimizeNone))
      << function.getName().str();
    std::string const features =
      function.getFnAttribute("target-features").getValueAsString().str();
    EXPECT_EQ(features.find("+outline-atomics"), std::string::npos)
      << function.getName().str() << ": " << features;
  }
}

TEST(HostKernelBuildTest, FilterObjectDefinesKernelAndImportsPredicate)
{
  llvm::Expected<llvm::object::OwningBinary<llvm::object::ObjectFile>> binary =
    llvm::object::ObjectFile::createObjectFile(FILTER_KERNEL_HOST_OBJECT_PATH);
  ASSERT_TRUE(static_cast<bool>(binary)) << "cannot read " << FILTER_KERNEL_HOST_OBJECT_PATH << ": "
                                         << llvm::toString(binary.takeError());
  llvm::object::ObjectFile const& object = *binary->getBinary();

  bool defines_kernel    = false;
  bool imports_predicate = false;
  // Outline-atomic helpers live in libgcc and are hidden, so the JIT could not resolve them.
  std::vector<std::string> outline_atomic_helpers;
  for (llvm::object::SymbolRef const& symbol : object.symbols()) {
    llvm::Expected<llvm::StringRef> name = symbol.getName();
    llvm::Expected<std::uint32_t> flags  = symbol.getFlags();
    ASSERT_TRUE(static_cast<bool>(name)) << llvm::toString(name.takeError());
    ASSERT_TRUE(static_cast<bool>(flags)) << llvm::toString(flags.takeError());
    bool const is_undefined = (*flags & llvm::object::SymbolRef::SF_Undefined) != 0;
    bool const is_global    = (*flags & llvm::object::SymbolRef::SF_Global) != 0;
    if (*name == "host_filter_kernel" && !is_undefined && is_global) { defines_kernel = true; }
    if (*name == "filter_predicate" && is_undefined) { imports_predicate = true; }
    if (is_undefined && name->starts_with("__aarch64_")) {
      outline_atomic_helpers.push_back(name->str());
    }
  }
  EXPECT_TRUE(defines_kernel);
  EXPECT_TRUE(imports_predicate);
  EXPECT_EQ(outline_atomic_helpers, std::vector<std::string>{});
}

}  // namespace
