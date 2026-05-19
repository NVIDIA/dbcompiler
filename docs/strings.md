# String Representation

DBCompiler stores strings in a two-buffer layout designed for GPU-friendly fixed-width scans while still supporting arbitrarily long values.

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
