/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// Converts the thrift structs generated from parquet.thrift (footers, page headers, offset indexes)
// to and from the compact-protocol bytes that Parquet stores. Only sources built with the generated
// thrift types (DBCOMPILER_ENABLE_PARQUET) include this.

#include <thrift/protocol/TCompactProtocol.h>
#include <thrift/transport/TBufferTransports.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace dbcompiler::io::detail {

// Deserializes one thrift compact-protocol struct from `buffer` into `obj` and returns the consumed
// length.
template <typename ThriftStruct>
std::uint32_t deserialize_compact(ThriftStruct& obj,
                                  std::uint8_t const* buffer,
                                  std::size_t buffer_size)
{
  namespace thrift_transport = apache::thrift::transport;
  namespace thrift_protocol  = apache::thrift::protocol;
  // TMemoryBuffer's OBSERVE mode reads the caller's buffer without taking ownership. The const_cast
  // is safe because no write ever happens through it.
  auto transport = std::make_shared<thrift_transport::TMemoryBuffer>(
    const_cast<std::uint8_t*>(buffer),
    static_cast<std::uint32_t>(std::min<std::size_t>(buffer_size, UINT32_MAX)),
    thrift_transport::TMemoryBuffer::OBSERVE);
  thrift_protocol::TCompactProtocolT<thrift_transport::TMemoryBuffer> protocol{transport};
  return obj.read(&protocol);
}

// Serializes `obj` with the thrift compact protocol and returns the bytes.
template <typename ThriftStruct>
std::string serialize_compact(ThriftStruct const& obj)
{
  namespace thrift_transport = apache::thrift::transport;
  namespace thrift_protocol  = apache::thrift::protocol;

  auto transport = std::make_shared<thrift_transport::TMemoryBuffer>();
  thrift_protocol::TCompactProtocolT<thrift_transport::TMemoryBuffer> protocol{transport};
  obj.write(&protocol);
  std::uint8_t* buffer     = nullptr;
  std::uint32_t buffer_len = 0;
  transport->getBuffer(&buffer, &buffer_len);
  return std::string(reinterpret_cast<char const*>(buffer), buffer_len);
}

}  // namespace dbcompiler::io::detail
