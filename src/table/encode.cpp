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
#include <dbcompiler/table/encode.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

namespace dbcompiler {

std::unique_ptr<Table> apply_encoding(std::vector<CatalogColumnSchema> const& schema,
                                      std::unique_ptr<Table> table,
                                      rmm::cuda_stream_view stream,
                                      rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(schema.size() == table->num_columns(), "Schema must be consistent");

  for (size_t i = 0; i < schema.size(); ++i) {
    if (schema[i].is_dict_encoded) {
      Column* col = table->column(i);
      build_dict(col, stream, mr);
      // temporarily materialize back, just to exercise dict encoding functionality.
      // tablescan doesn't support position lists, so without this things will crash.
      col->materialize(stream, mr);
    }
  }
  return std::move(table);
}

}  // namespace dbcompiler
