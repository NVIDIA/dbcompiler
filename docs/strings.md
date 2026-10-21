# String Representation

DBCompiler stores strings in a two-buffer layout designed for GPU-friendly fixed-width scans with string lengths up to 65,535 bytes.

## Per-row layout

Every row in a string column occupies exactly **8 bytes** in the fixed-width data buffer.

### Short strings (length <= 6)

```
 0    1  2         7
+------+-----------+
| len  | chars (6) |
+------+-----------+
```

The string bytes are stored inline. No secondary buffer access is needed.

### Long strings (length > 6)

```
 0    1  2              7
+------+----------------+
| len  | offset (6B LE) |
+------+----------------+
```

| Field    | Size | Description                                              |
|----------|------|----------------------------------------------------------|
| `len`    | 2 B  | Total string length in bytes (max 65535).                |
| `offset` | 6 B  | Little-endian byte offset into the column's **varlen buffer**. |

The varlen buffer stores the full string. It is a contiguous per-column device buffer accessed through `Column::varlen()`.

## Varlen buffer alignment

Each long string in the varlen buffer is guaranteed to start at a **4-byte aligned** offset. Producers reserve `(length + 3) & ~3` bytes per string and zero-fill the padding tail, so consecutive strings remain aligned. This lets the JIT load string bodies with aligned 32-bit (or wider) loads without slow misaligned-access fallbacks. Code that mutates varlen in place must preserve this invariant.

## Limitations

- Maximum string length is 65535 bytes (uint16_t length field).

## Global dictionaries

A dictionary string column stores dictionary entries in its data and varlen buffers, plus a position list containing one dictionary ID per row. A local dictionary assigns IDs independently in each partition. A global dictionary uses identical entries and ID assignments across all partitions of the same catalog column, including partitions on different GPUs in the session. Each partition still owns its dictionary and position list. The catalog marks the column with `dict_is_global`.

Call `session.maintain_dictionaries()` after loading and before the first `compile` or `compile_async`. Maintenance automatically merges eligible local dictionaries and remaps their row IDs. It preserves host/device placement and plain or FOR-bitpack code storage. It does not dictionary-encode plain string columns.

Eligible columns must be non-nullable dictionary strings with uncompressed dictionary entries and plain or FOR-bitpack codes. The union of dictionary values must contain at most `max_cardinality` entries (default 65,536). Already-global columns, empty tables, file-backed tables, and unsupported columns are skipped.

Appending data resets the table's global flags. Maintenance can run again only before compilation starts; even a failed compilation closes this phase. Compiled mapping plans reject execution if their dictionary has been invalidated or replaced.

## Explicit string/ID mapping

Insert these operators explicitly in the plan:

- `StringToIdNode(input, table_name, columns)` reads the selected columns' dictionary IDs into ordinary non-nullable INT32 columns. It supports a scan followed by filters or column-selection projections. The compiler checks that the columns come from the named global dictionaries. No dictionary metadata follows the integer columns.
- `IdToStringNode(input, table_name, columns)` uses the named catalog dictionaries to restore STRING columns as **dictionary + plain position list**. It copies the dictionaries and current IDs, without expanding strings per row. It checks ID bounds, but cannot detect a wrong dictionary when IDs happen to be in range.

Between these operators, joins, grouping, and shuffles use integers. Preserve ID values and use the same dictionary when restoring strings. IDs from different dictionaries are not interchangeable, and their numeric order does not guarantee string order. Restore strings before string predicates, lexical sorting, or string output.

```python
# After loading, before compiling any query:
session.maintain_dictionaries()

encoded = dbc.StringToIdNode(filtered_parts, "part", ["p_brand", "p_type"])
# Build joins, grouping, and shuffles from encoded to produce supplier_counts.
decoded = dbc.IdToStringNode(supplier_counts, "part", ["p_brand", "p_type"])
```

Both Q16 plan builders insert these operators after the part filter and before final sorting for `compressed` inputs. They require maintenance before compilation. With `plain` inputs, Q16 keeps its original string plan and needs no maintenance.
