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

OperatorState drain(std::unique_ptr<Table>& output,
                    rmm::cuda_stream_view stream,
                    rmm::device_async_resource_ref mr);
```

During `execute()`, the null side conveys the operator's role. A source receives `input == nullptr` and writes a table to `output`; a streaming operator consumes a non-null input and writes an output; a sink consumes a non-null input and leaves output null. Sources may return `has_more_output` to request another pull, while current drivers require every non-source execute call to return `finished`. During `drain()`, `has_more_output` requests another drain call and `finished` ends the sequence. All asynchronous work is launched on `stream`, and output-owned device allocations come from `mr`.

After the source is exhausted, the driver visits operators from source to sink. It drains each operator to completion, passes every emitted table through only the remaining pipeline suffix, then calls that operator's `finalize()` once. The default drain emits nothing. This lets a streaming operator send rows that become knowable only at end of input while downstream sinks remain open. The final sink is also drained, but it must not emit a table because it has no downstream consumer.

Every operator's `execute()` must tolerate the concurrency with which its pipeline is driven. Multi-thread execution may call source, streaming, and sink operators concurrently on distinct streams. After all worker streams complete, `drain()` and `finalize()` run serially on the main stream. Each method is synchronous to its calling thread.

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
