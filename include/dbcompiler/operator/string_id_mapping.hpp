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

#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/table/table.hpp>

#include <memory>
#include <vector>

namespace dbcompiler {
/**
 * @brief Converts selected columns between dictionary-encoded strings and INT32 dictionary IDs.
 *
 * A dictionary string column stores each distinct string once as a dictionary entry and records,
 * for every row, the ID of that row's entry. Converting such a column to its IDs lets joins,
 * grouping, and shuffles work on fixed-width integers instead of strings. Converting the IDs back
 * restores dictionary strings before string predicates, sorting, or output, without expanding the
 * strings per row.
 *
 * IDs are meaningful only relative to the dictionary that assigned them. They are comparable across
 * partitions only when those partitions share the same mapping. A global dictionary guarantees that
 * every partition of the catalog column has identical entries and IDs. The numeric order of IDs
 * does not necessarily follow the lexical order of the strings.
 *
 * Unselected columns and the row count pass through unchanged. Every converted column owns its
 * storage. Once conversion completes on the supplied stream, it remains valid independently of the
 * input table and source dictionaries. Selected columns must be non-nullable. Null validity masks
 * are not preserved.
 */
class StringIdMappingOperator : public Operator {
 public:
  /**
   * @brief Constructs an operator that converts `columns` in the direction chosen by `to_string`.
   *
   * @param[in] columns Distinct, valid indices of the input columns to convert.
   * @param[in] dictionaries For each element of `columns`, in the same order, the string column
   * whose dictionary assigned the IDs. Only its uncompressed dictionary entries are read, not its
   * position list. Used only when `to_string` is true. The columns are borrowed and must remain
   * valid and unchanged for the operator's lifetime and until its queued GPU reads complete.
   * @param[in] to_string True to convert INT32 IDs to strings, false to convert strings to IDs.
   */
  StringIdMappingOperator(std::vector<SizeType> columns,
                          std::vector<Column const*> dictionaries,
                          bool to_string);

  /**
   * @brief Converts the selected columns of one input table.
   *
   * String-to-ID conversion produces dense INT32 columns. ID-to-string conversion produces string
   * columns backed by owning dictionaries and plain position lists. IDs must refer to the supplied
   * dictionary. Bounds checks cannot detect a wrong dictionary when the IDs happen to be in range.
   *
   * @param[in] input Input table, consumed by the call.
   * @param[out] output The input rows with the selected columns replaced by converted columns.
   * @param[in] stream CUDA stream on which all work is launched. The call may synchronize this
   * stream to validate IDs and may return with output work still queued.
   * @param[in] mr Device memory resource for the converted columns and temporary buffers.
   * @return Always returns `OperatorState::finished` on success.
   *
   * @throw LogicError if a selected STRING column has no position list, or if an ID is negative or
   * not less than the number of entries in its dictionary.
   * @throw NotImplementedError if a selected STRING column stores its IDs with a codec other than
   * plain or FOR-bitpack, or if materializing a selected INT32 column requires unsupported
   * decoding.
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;

 private:
  std::vector<SizeType> columns_;
  bool to_string_;
  std::vector<Column const*> dictionaries_;
};
}  // namespace dbcompiler
