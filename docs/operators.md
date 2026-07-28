# Operators

DBCompiler operators use runtime code generation either in part or in whole.
- Combine precompiled GPU kernels with runtime JIT-compiled fragments (e.g., predicates, hashers, comparators, and aggregations) using nvJitLink.
- Fuse multiple operators into a single GPU kernel compiled at runtime (future work).

See [JIT Compilation](jit.md) for details.

## Execution model

There are three kinds of operators: **source** operators start a pipeline (no input), **streaming** operators consume an input table and emit an output table, and **sink** operators end a pipeline (no output). All three share a single abstract base in `include/dbcompiler/operator/base.hpp`:

```cpp
OperatorState execute(std::unique_ptr<Table> input,
                      std::unique_ptr<Table>& output,
                      rmm::cuda_stream_view stream,
                      rmm::device_async_resource_ref mr);
```

The role is conveyed by which side is `nullptr`. A source operator is called with `input == nullptr` and writes a fresh table into `output`. A streaming operator consumes a non-null `input` and writes the result into `output`. A sink operator consumes a non-null `input` and leaves `output` null. `OperatorState::has_more_output` signals that the operator has more output to emit on subsequent calls; `OperatorState::finished` signals that the operator has finished processing the current input. All asynchronous work is launched on `stream`, and any device allocations owned by the output table come from `mr`.

Source and sink operators must be parallel-aware because multiple worker threads may call `execute()` simultaneously. Streaming operators do not require the same coordination because they do not maintain shared state.

`execute()` is synchronous to the calling thread.

## Column pointer passing

There are two column-addressing ABIs, and they index differently. The dual-index kernels take a `ColumnLayout` by value, whose arrays are indexed by **slot**: a column contributes only the slots it needs, so there is no stride to multiply by and the host resolves every index through `make_slot_map` (see [JIT](jit.md)). Everything below is the other ABI, the interleaved pointer array, which is unaffected by that and stays four entries per column.

The single-index kernels receive column data through a `void const* const* columns` parameter. `Table::column_device_ptrs()` builds this array on the device with **4N** entries for N columns:

| Index       | Content                                                                    |
|-------------|----------------------------------------------------------------------------|
| `4 * i`     | Data pointer (`Column::data()`)                                            |
| `4 * i + 1` | Varlen pointer (`Column::varlen()`, nullptr for fixed-width)               |
| `4 * i + 2` | Position list pointer (`Column::pos_list()`, nullptr if rows index `data` directly) |
| `4 * i + 3` | Validity pointer (`Column::validity()`, nullptr if no validity mask is materialized) |

This interleaved layout lets JIT code access fixed-width data, variable-length string buffers, position lists, and validity masks without changing any kernel signatures. JIT code that consumes the output of a filter (or any operator that emits a position list) reads slot `4*i+2` to resolve logical row indices to physical row indices in the underlying data buffer. The validity mask (slot `4*i+3`) is a byte-per-row array where `1` = valid and `0` = NULL. For columns indirected through a position list, validity has the same number of entries as the underlying data, not the logical row count. See [String Representation](strings.md) for details on the string-specific layout.

`Table::mutable_column_device_ptrs()` returns the same layout with mutable pointers for kernels that write into an output table. Output columns never carry a position list, so slot `4*i+2` is always `nullptr` in the mutable view.

## NULL handling

Columns can be nullable. `DataType` carries a `nullable` flag alongside the `TypeId`, and columns with a materialized validity mask expose it via `Column::validity()`. NULL handling in the operator kernels is the **JIT's responsibility**: the precompiled kernel infrastructure does not skip or special-case NULL rows. Note that a column may have `type().nullable() == true` and still report `has_validity_mask() == false` when no mask is materialized (e.g. all rows are valid).

**Sentinel invariant:** When `validity[i] == 0`, the fixed-width data value at row `i` is set to a type-specific sentinel. This invariant is maintained globally by all operators and by `from_cudf` when ingesting nullable cuDF columns. The sentinel constants are defined in `include/dbcompiler/types.hpp`.

| Type      | Sentinel                                  | Constant                  |
|-----------|-------------------------------------------|---------------------------|
| INT32     | `INT32_MIN` (`0x80000000`)                | `int32_null_sentinel`     |
| INT64     | `INT64_MIN` (`0x8000000000000000`)        | `int64_null_sentinel`     |
| FLOAT32   | quiet NaN                                 | `float32_null_sentinel`   |
| FLOAT64   | quiet NaN                                 | `float64_null_sentinel`   |
| DATE      | `INT32_MIN` (DATE is stored as int32)     | `date_null_sentinel`      |
| DECIMAL64 | `INT64_MIN` (DECIMAL64 is stored as int64) | `decimal64_null_sentinel` |
| STRING    | zeroed 8-byte StringView                  | n/a                       |

For columns indirected through a position list, validity is indexed by the **physical** row, not the logical row. Filter and similar reindexing operators therefore do not need to gather validity -- the output column shares the input's physical validity buffer.
