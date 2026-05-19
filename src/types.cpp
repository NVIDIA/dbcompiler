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

#include <dbcompiler/error.hpp>
#include <dbcompiler/types.hpp>

namespace dbcompiler {

DataType::DataType(TypeId type_id, int32_t scale, bool nullable)
  : type_id_(type_id), nullable_(nullable), scale_(scale)
{ DBCOMPILER_EXPECTS(type_id == DECIMAL64, "DataType: only decimal types may carry a scale"); }

std::size_t fixed_element_size(DataType::TypeId type_id)
{
  switch (type_id) {
    case DataType::BOOL: return 1;
    case DataType::INT32:
    case DataType::FLOAT32:
    case DataType::DATE: return 4;
    case DataType::INT64:
    case DataType::FLOAT64:
    case DataType::DECIMAL64:
    case DataType::STRING: return 8;
  }
  return 0;
}

}  // namespace dbcompiler
