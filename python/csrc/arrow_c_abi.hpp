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

#include <cstdint>

// Complete Arrow C Data and C Device Data Interface types used by the Python capsule bridge.
// cudf/interop.hpp only forward-declares these types, but the capsule destructors must inspect
// their release callbacks. Arrow defines the structs as a frozen ABI and permits consumers to copy
// their definitions. The standard guard names let this copy coexist with another conforming
// definition in the same translation unit. See
// https://arrow.apache.org/docs/format/CDataInterface.html.
//
// When converting a DBCompiler's table into cudf.DataFrame, we use the following steps:
// 1. DBCompiler's table buffers are moved into a cudf::table.
// 2. They cross into Python through Arrow C Device capsules.
// 3. pylibcudf.Table.from_arrow() consumes the capsules.
// 4. cudf.DataFrame.from_pylibcudf() creates the returned DataFrame.

#ifndef ARROW_C_DATA_INTERFACE
#define ARROW_C_DATA_INTERFACE

#define ARROW_FLAG_DICTIONARY_ORDERED 1
#define ARROW_FLAG_NULLABLE           2
#define ARROW_FLAG_MAP_KEYS_SORTED    4

struct ArrowSchema {
  // Array type description
  const char* format;
  const char* name;
  const char* metadata;
  int64_t flags;
  int64_t n_children;
  struct ArrowSchema** children;
  struct ArrowSchema* dictionary;

  // Release callback
  void (*release)(struct ArrowSchema*);
  // Opaque producer-specific data
  void* private_data;
};

struct ArrowArray {
  // Array data description
  int64_t length;
  int64_t null_count;
  int64_t offset;
  int64_t n_buffers;
  int64_t n_children;
  const void** buffers;
  struct ArrowArray** children;
  struct ArrowArray* dictionary;

  // Release callback
  void (*release)(struct ArrowArray*);
  // Opaque producer-specific data
  void* private_data;
};

#endif  // ARROW_C_DATA_INTERFACE

#ifndef ARROW_C_DEVICE_DATA_INTERFACE
#define ARROW_C_DEVICE_DATA_INTERFACE

// Device type for the allocated memory
typedef int32_t ArrowDeviceType;

// CPU device, same as using ArrowArray directly
#define ARROW_DEVICE_CPU 1
// CUDA GPU Device
#define ARROW_DEVICE_CUDA 2

struct ArrowDeviceArray {
  // the Allocated Array
  struct ArrowArray array;
  // device id
  int64_t device_id;
  // device type
  ArrowDeviceType device_type;
  // sync event (CUevent/cudaEvent_t for CUDA), may be null
  void* sync_event;
  // reserved bytes for future expansion
  int64_t reserved[3];
};

#endif  // ARROW_C_DEVICE_DATA_INTERFACE
