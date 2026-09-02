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

// Pins the LLVM backend's `ColumnLayout` mirror to the C++ definition kernels are actually launched
// with. The two are written independently -- one as a struct in `nvrtc/table.hpp`, one as an
// `llvm::StructType` in `llvm/column_access.cpp` -- and nothing in the build makes them agree. A
// disagreement is not a compile error: the emitted IR computes byte offsets from the mirror and
// applies them to the real layout, so the kernel silently reads the wrong buffer and the query
// returns a wrong answer. These tests turn that into a test failure.

#include <dbcompiler/compression/compression.hpp>
#include <dbcompiler/llvm/column_access.hpp>
#include <dbcompiler/nvrtc/table.hpp>

#include <gtest/gtest.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Type.h>

#include <cstddef>

namespace {

using dbcompiler::column_layout_max_slots;
using dbcompiler::ColumnLayout;
using dbcompiler::CompressionMetadata;

// The data layout `create_nvvm_module` gives every emitted module; the mirror's byte offsets are
// only meaningful under it.
constexpr char const* nvptx64_data_layout =
  "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-v16:"
  "16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64";

// Field indices the emitter's GEPs hard-code. Naming them here is what makes the offset
// comparisons below readable as "this field, not merely some field at that offset".
constexpr unsigned int buffer_ptr_field    = 0;
constexpr unsigned int shared_offset_field = 1;
constexpr unsigned int comp_metadata_field = 2;
constexpr unsigned int num_slots_field     = 3;

// `CompressionMetadata` is a union; the mirror models its max-size layout as
// {i64, i32, i32, i64}, so the two FOR-bitpack fields the emitter reads must sit where that says
// they do. The trailing i64 exists only because LINEAR needs a slope with nowhere to alias.
static_assert(sizeof(CompressionMetadata) == 24,
              "the mirror models CompressionMetadata as a 24-byte {i64, i32, i32, i64}");
static_assert(offsetof(CompressionMetadata, packed.min_val) == 0,
              "the mirror reads packed.min_val as {i64, i32, i32, i64} field 0");
static_assert(offsetof(CompressionMetadata, packed.bit_width) == 8,
              "the mirror reads packed.bit_width as {i64, i32, i32, i64} field 1");

// DELTA_BITPACK shares the reference and bit-width offsets of fixed-width metadata.
static_assert(offsetof(CompressionMetadata, delta_bitpack.base_value_bits) == 0,
              "delta_bitpack.base_value_bits must cover the mirror's field 0");
static_assert(offsetof(CompressionMetadata, delta_bitpack.bit_width) ==
                offsetof(CompressionMetadata, packed.bit_width),
              "delta_bitpack.bit_width must alias packed.bit_width");
static_assert(offsetof(CompressionMetadata, delta_bitpack.num_values) ==
                offsetof(CompressionMetadata, linear.slope),
              "delta_bitpack.num_values must sit in the mirror's field 3");

// RLE's two counts share field 0, with the run count in the half read by probe kernels.
static_assert(offsetof(CompressionMetadata, rle.num_runs) == 0,
              "the probe kernels read rle.num_runs as field 0's low half");
static_assert(offsetof(CompressionMetadata, rle.num_physical_rows) == 4,
              "rle.num_physical_rows must sit in field 0's high half");

// LINEAR shares the reference and bit-width offsets. Its slope occupies the trailing i64.
static_assert(offsetof(CompressionMetadata, linear.intercept) ==
                offsetof(CompressionMetadata, packed.min_val),
              "linear.intercept must cover the mirror's field 0");
static_assert(offsetof(CompressionMetadata, linear.bit_width) ==
                offsetof(CompressionMetadata, packed.bit_width),
              "linear.bit_width must alias packed.bit_width");
static_assert(offsetof(CompressionMetadata, linear.slope) == 16,
              "the mirror reads linear.slope as {i64, i32, i32, i64} field 3");

TEST(LayoutContractTest, MirrorFieldsMatchTheStructsOwnOffsets)
{
  llvm::LLVMContext context;
  llvm::StructType* mirror = dbcompiler::column_layout_struct_type(context);
  llvm::DataLayout const data_layout{nvptx64_data_layout};
  llvm::StructLayout const* mirror_layout = data_layout.getStructLayout(mirror);

  ASSERT_EQ(mirror->getNumElements(), 4u);
  EXPECT_EQ(mirror_layout->getElementOffset(buffer_ptr_field), offsetof(ColumnLayout, buffer_ptr));
  EXPECT_EQ(mirror_layout->getElementOffset(shared_offset_field),
            offsetof(ColumnLayout, shared_offset));
  EXPECT_EQ(mirror_layout->getElementOffset(comp_metadata_field),
            offsetof(ColumnLayout, comp_metadata));
  EXPECT_EQ(mirror_layout->getElementOffset(num_slots_field), offsetof(ColumnLayout, num_slots));
  // Sizes agreeing on top of offsets rules out a mirror that got every field right but sized its
  // last array wrong, which would only misread past the fields checked above.
  EXPECT_EQ(data_layout.getTypeAllocSize(mirror), sizeof(ColumnLayout));
}

TEST(LayoutContractTest, MirrorArraysAreAsLongAsTheLayoutsOwn)
{
  llvm::LLVMContext context;
  llvm::StructType* mirror = dbcompiler::column_layout_struct_type(context);
  ASSERT_EQ(mirror->getNumElements(), 4u);

  for (unsigned int field : {buffer_ptr_field, shared_offset_field, comp_metadata_field}) {
    auto* array_ty = llvm::dyn_cast<llvm::ArrayType>(mirror->getElementType(field));
    ASSERT_NE(array_ty, nullptr) << "mirror field " << field << " is not an array";
    EXPECT_EQ(array_ty->getNumElements(), column_layout_max_slots)
      << "mirror field " << field << " does not span every slot";
  }
}

}  // namespace
