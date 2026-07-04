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

#include "tpch_common.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/utilities/parquet_loader.hpp>

#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dbcompiler::queries {
namespace {

std::unordered_map<std::string, DataType> lineitem_schema(DataType::TypeId identifier_type)
{
  DBCOMPILER_EXPECTS(identifier_type == DataType::INT32 || identifier_type == DataType::INT64,
                     "register_and_load_tpch: identifier_type must be INT32 or INT64");
  return {
    {"l_orderkey", DataType{identifier_type}},
    {"l_partkey", DataType{identifier_type}},
    {"l_suppkey", DataType{identifier_type}},
    {"l_linenumber", DataType{DataType::INT32}},
    {"l_quantity", DataType{DataType::DECIMAL64, /*scale=*/2}},
    {"l_extendedprice", DataType{DataType::DECIMAL64, /*scale=*/2}},
    {"l_discount", DataType{DataType::DECIMAL64, /*scale=*/2}},
    {"l_tax", DataType{DataType::DECIMAL64, /*scale=*/2}},
    {"l_returnflag", DataType{DataType::STRING}},
    {"l_linestatus", DataType{DataType::STRING}},
    {"l_shipdate", DataType{DataType::DATE}},
    {"l_commitdate", DataType{DataType::DATE}},
    {"l_receiptdate", DataType{DataType::DATE}},
    {"l_shipinstruct", DataType{DataType::STRING}},
    {"l_shipmode", DataType{DataType::STRING}},
    {"l_comment", DataType{DataType::STRING}},
  };
}

std::unordered_map<std::string, DataType> orders_schema(DataType::TypeId identifier_type)
{
  DBCOMPILER_EXPECTS(identifier_type == DataType::INT32 || identifier_type == DataType::INT64,
                     "register_and_load_tpch: identifier_type must be INT32 or INT64");
  return {
    {"o_orderkey", DataType{identifier_type}},
    {"o_custkey", DataType{identifier_type}},
    {"o_orderstatus", DataType{DataType::STRING}},
    {"o_totalprice", DataType{DataType::DECIMAL64, /*scale=*/2}},
    {"o_orderdate", DataType{DataType::DATE}},
    {"o_orderpriority", DataType{DataType::STRING}},
    {"o_clerk", DataType{DataType::STRING}},
    {"o_shippriority", DataType{DataType::INT32}},
    {"o_comment", DataType{DataType::STRING}},
  };
}

std::unordered_map<std::string, DataType> part_schema(DataType::TypeId identifier_type)
{
  DBCOMPILER_EXPECTS(identifier_type == DataType::INT32 || identifier_type == DataType::INT64,
                     "register_and_load_tpch: identifier_type must be INT32 or INT64");
  return {
    {"p_partkey", DataType{identifier_type}},
    {"p_name", DataType{DataType::STRING}},
    {"p_mfgr", DataType{DataType::STRING}},
    {"p_brand", DataType{DataType::STRING}},
    {"p_type", DataType{DataType::STRING}},
    {"p_size", DataType{DataType::INT32}},
    {"p_container", DataType{DataType::STRING}},
    {"p_retailprice", DataType{DataType::DECIMAL64, /*scale=*/2}},
    {"p_comment", DataType{DataType::STRING}},
  };
}

std::unordered_map<std::string, DataType> partsupp_schema(DataType::TypeId identifier_type)
{
  DBCOMPILER_EXPECTS(identifier_type == DataType::INT32 || identifier_type == DataType::INT64,
                     "register_and_load_tpch: identifier_type must be INT32 or INT64");
  return {
    {"ps_partkey", DataType{identifier_type}},
    {"ps_suppkey", DataType{identifier_type}},
    {"ps_availqty", DataType{DataType::INT32}},
    {"ps_supplycost", DataType{DataType::DECIMAL64, /*scale=*/2}},
    {"ps_comment", DataType{DataType::STRING}},
  };
}

std::unordered_map<std::string, DataType> supplier_schema(DataType::TypeId identifier_type)
{
  DBCOMPILER_EXPECTS(identifier_type == DataType::INT32 || identifier_type == DataType::INT64,
                     "register_and_load_tpch: identifier_type must be INT32 or INT64");
  return {
    {"s_suppkey", DataType{identifier_type}},
    {"s_name", DataType{DataType::STRING}},
    {"s_address", DataType{DataType::STRING}},
    {"s_nationkey", DataType{identifier_type}},
    {"s_phone", DataType{DataType::STRING}},
    {"s_acctbal", DataType{DataType::DECIMAL64, /*scale=*/2}},
    {"s_comment", DataType{DataType::STRING}},
  };
}

std::unordered_map<std::string, DataType> nation_schema(DataType::TypeId identifier_type)
{
  DBCOMPILER_EXPECTS(identifier_type == DataType::INT32 || identifier_type == DataType::INT64,
                     "register_and_load_tpch: identifier_type must be INT32 or INT64");
  return {
    {"n_nationkey", DataType{identifier_type}},
    {"n_name", DataType{DataType::STRING}},
    {"n_regionkey", DataType{identifier_type}},
    {"n_comment", DataType{DataType::STRING}},
  };
}

std::unordered_map<std::string, DataType> schema_for_table(std::string const& table_name,
                                                           DataType::TypeId identifier_type)
{
  if (table_name == "lineitem") { return lineitem_schema(identifier_type); }
  if (table_name == "orders") { return orders_schema(identifier_type); }
  if (table_name == "part") { return part_schema(identifier_type); }
  if (table_name == "partsupp") { return partsupp_schema(identifier_type); }
  if (table_name == "supplier") { return supplier_schema(identifier_type); }
  if (table_name == "nation") { return nation_schema(identifier_type); }
  throw LogicError{"register_and_load_tpch: unsupported TPC-H table '" + table_name + "'"};
}

}  // namespace

void register_and_load_tpch(Catalog* catalog,
                            std::string const& table_name,
                            std::vector<std::string> const& column_names,
                            std::vector<std::string> const& parquet_paths,
                            std::vector<Compression> const& compression_formats,
                            std::size_t soft_row_limit,
                            DataType::TypeId identifier_type,
                            rmm::cuda_stream_view stream,
                            rmm::device_async_resource_ref scratch_mr,
                            rmm::device_async_resource_ref storage_mr)
{
  DBCOMPILER_EXPECTS(catalog != nullptr, "register_and_load_tpch: catalog must not be null");
  DBCOMPILER_EXPECTS(!column_names.empty(),
                     "register_and_load_tpch: column_names must not be empty");
  DBCOMPILER_EXPECTS(compression_formats.size() == column_names.size(),
                     "register_and_load_tpch: compression_formats must have one entry per column");

  std::unordered_map<std::string, DataType> const table_schema =
    schema_for_table(table_name, identifier_type);

  std::vector<CatalogColumnSchema> catalog_schema;
  catalog_schema.reserve(column_names.size());
  for (std::size_t col_idx = 0; col_idx < column_names.size(); ++col_idx) {
    auto const& col_name = column_names[col_idx];
    auto const it        = table_schema.find(col_name);
    DBCOMPILER_EXPECTS(it != table_schema.end(),
                       "register_and_load_tpch: column name is not part of the TPC-H table");
    catalog_schema.push_back({col_name, it->second, compression_formats[col_idx]});
  }

  catalog->register_table(table_name, std::move(catalog_schema));
  load_parquet_to_catalog(*catalog,
                          table_name,
                          parquet_paths,
                          column_names,
                          soft_row_limit,
                          stream,
                          scratch_mr,
                          storage_mr);
}

}  // namespace dbcompiler::queries
