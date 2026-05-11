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
#include <dbcompiler/table/column.hpp>

#include <limits>
#include <utility>

namespace dbcompiler {

namespace {

void check_buffer_invariants(DataType type,
                             SizeType num_rows,
                             Buffer const& data,
                             Buffer const& varlen,
                             Buffer const& validity,
                             std::shared_ptr<rmm::device_uvector<SizeType>> const& dict_indices)
{
  DBCOMPILER_EXPECTS(!data.empty(), "Column data buffer must not be empty");
  DBCOMPILER_EXPECTS(varlen.data() != nullptr || varlen.size() == 0,
                     "varlen size must be zero when varlen is empty");
  DBCOMPILER_EXPECTS(type.type_id() == DataType::STRING || varlen.empty(),
                     "non-string columns must not set varlen");

  auto const elem_size       = fixed_element_size(type);
  bool const is_dict_encoded = dict_indices != nullptr;

  // dict_indices, when present, indexes the physical data buffer once per logical row.
  if (is_dict_encoded) {
    DBCOMPILER_EXPECTS(dict_indices->size() == static_cast<std::size_t>(num_rows),
                       "Column dict_indices size must equal num_rows");
  } else {
    // For non-dict columns the data buffer must hold one element per row.
    DBCOMPILER_EXPECTS(data.size() >= static_cast<std::size_t>(num_rows) * elem_size,
                       "Column data buffer is smaller than num_rows * element_size");
  }

  // Validity is 1 byte per row. For dict-encoded columns it applies to the physical entries in
  // `data`; for non-dict columns it applies to `num_rows`.
  if (!validity.empty()) {
    auto const physical_rows =
      is_dict_encoded ? data.size() / elem_size : static_cast<std::size_t>(num_rows);
    DBCOMPILER_EXPECTS(validity.size() >= physical_rows,
                       "Column validity buffer is smaller than the row count it covers");
  }
}

}  // namespace

Column::Column(DataType type,
               SizeType num_rows,
               Buffer data,
               Buffer validity,
               Buffer varlen,
               std::shared_ptr<rmm::device_uvector<SizeType>> dict_indices)
  : type_(type),
    num_rows_(num_rows),
    data_(std::move(data)),
    varlen_(std::move(varlen)),
    validity_(std::move(validity)),
    dict_indices_(std::move(dict_indices))
{ check_buffer_invariants(type_, num_rows_, data_, varlen_, validity_, dict_indices_); }

Column::Column(ColumnContents contents)
  : type_(contents.type),
    num_rows_(contents.num_rows),
    data_(std::move(contents.data)),
    varlen_(std::move(contents.varlen)),
    validity_(std::move(contents.validity)),
    dict_indices_(std::move(contents.dict_indices))
{ check_buffer_invariants(type_, num_rows_, data_, varlen_, validity_, dict_indices_); }

void* Column::mutable_data()
{
  DBCOMPILER_EXPECTS(data_.owns(), "mutable_data() requires an owning column");
  return data_.mutable_data();
}

void Column::reindex(std::shared_ptr<rmm::device_uvector<SizeType>> dict_indices)
{
  DBCOMPILER_EXPECTS(dict_indices != nullptr, "reindex: dict_indices must not be null");
  DBCOMPILER_EXPECTS(
    dict_indices->size() <= static_cast<std::size_t>(std::numeric_limits<SizeType>::max()),
    "reindex: dict_indices size exceeds SizeType range");
  num_rows_     = static_cast<SizeType>(dict_indices->size());
  dict_indices_ = std::move(dict_indices);
}

ColumnContents Column::release()
{
  return {type_,
          num_rows_,
          std::move(data_),
          std::move(varlen_),
          std::move(dict_indices_),
          std::move(validity_)};
}

}  // namespace dbcompiler
