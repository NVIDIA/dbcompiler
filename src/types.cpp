/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <dbcompiler/error.hpp>
#include <dbcompiler/types.hpp>

namespace dbcompiler {

DataType::DataType(TypeId type_id, int32_t scale, bool nullable)
  : type_id_(type_id), nullable_(nullable), scale_(scale)
{
  DBCOMPILER_EXPECTS(type_id == DECIMAL64 || type_id == DECIMAL128,
                     "DataType: only decimal types may carry a scale");
}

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
    case DataType::DECIMAL128: return 16;
  }
  return 0;
}

}  // namespace dbcompiler
