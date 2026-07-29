# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Factory helpers for :class:`dbcompiler.DataType` schema entries."""

from dbcompiler._dbcompiler import DataType, make_data_type

TypeId = DataType.TypeId


def bool_(nullable: bool = False) -> DataType:
    return make_data_type(TypeId.BOOL, nullable=nullable)


def int32(nullable: bool = False) -> DataType:
    return make_data_type(TypeId.INT32, nullable=nullable)


def int64(nullable: bool = False) -> DataType:
    return make_data_type(TypeId.INT64, nullable=nullable)


def float32(nullable: bool = False) -> DataType:
    return make_data_type(TypeId.FLOAT32, nullable=nullable)


def float64(nullable: bool = False) -> DataType:
    return make_data_type(TypeId.FLOAT64, nullable=nullable)


def date(nullable: bool = False) -> DataType:
    """Calendar date, stored as int32 days since the Unix epoch (1970-01-01)."""
    return make_data_type(TypeId.DATE, nullable=nullable)


def decimal64(scale: int, nullable: bool = False) -> DataType:
    """Fixed-point decimal stored as int64; the value is ``underlying * 10**-scale``."""
    return make_data_type(TypeId.DECIMAL64, scale=scale, nullable=nullable)


def string(nullable: bool = False) -> DataType:
    return make_data_type(TypeId.STRING, nullable=nullable)
