# Groupby Operators

`LocalGroupbyOperator` groups one input chunk and emits a partial table. `GlobalGroupbyOperator` stores one or more chunks and merges them during `finalize()`. Either groupby operator can be used directly, but a typical pipeline is `LocalGroupbyOperator -> GlobalGroupbyOperator` for low-cardinality groupby, and `GlobalGroupbyOperator` for high cardinality groupby.

Both operators are driven by stub fragments supplied by the caller. The fragments use a dual-index column-addressing ABI (see [TMA Preload](#tma-preload)): each receives a `ColumnLayout const* cols` descriptor, a `shared_base` tile pointer, and two row indices, `local_idx` for the row's position in the staged shared tile and `global_idx` for its absolute position in the column. A preloaded column is read from the tile at `local_idx`. Every other column is read from global memory at `global_idx`. The representative rows are not preloaded.

```cpp
extern "C" __device__ uint32_t row_hash(ColumnLayout const* cols, void const* shared_base,
                                        SizeType local_idx, SizeType global_idx);
extern "C" __device__ bool row_equal(ColumnLayout const* lhs_cols, void const* shared_base,
                                     SizeType lhs_local_idx, SizeType lhs_global_idx,
                                     ColumnLayout const* rhs_cols, SizeType rhs_global_idx);
extern "C" __device__ void aggregate_init(void* state);
extern "C" __device__ void aggregate_update(void* state, ColumnLayout const* cols,
                                            void const* shared_base, SizeType local_idx,
                                            SizeType global_idx);
extern "C" __device__ void aggregate_extract(ColumnLayout const* input_cols,
                                             SizeType input_global_idx, void const* state,
                                             void** output_columns, SizeType output_row_idx,
                                             uint16_t chunk_idx);
```

The output schema is `key_column_types ++ output_agg_column_types`. The fragments decide which input values form the key, and `aggregate_extract` materializes those key values into the first output columns.

## Key Source Mapping

Both operators require `key_input_column_indices`, where `key_input_column_indices[i]` is the input column that backs output key column `i`. The mapped input column type must match `key_column_types[i]`.

This mapping is especially important for `STRING` keys. A string column stores fixed-width string views plus a separate varlen byte buffer for strings longer than six bytes. The extract fragment writes the output string view, but the operator must later attach, compact, or gather the backing long-string bytes. Without the source mapping, the operator can only guess that output key column `i` came from input column `i`, which could be wrong when keys are projected or reordered.

For example, this input layout groups by a string key in input column 1 and writes it as output key column 0:

```text
input column 0: payload
input column 1: customer_name STRING
input column 2: payload

output key column 0: customer_name
```

The operator must be constructed with:

```cpp
std::vector<SizeType> key_input_column_indices = {1};
std::vector<DataType> key_column_types = {DataType{DataType::STRING}};
```

For local groupby, the mapping tells the varlen fixup path which input column owns the source string bytes. For global groupby, `aggregate_extract` writes a temporary `(chunk_idx, row_idx)` reference into the output string view, and the mapping tells the gather kernel which column in that source chunk contains the string bytes.

For fixed-width keys the mapping is still required so the API has one consistent contract, even though no varlen repair is needed.

## Partial Aggregates

`LocalGroupbyOperator` does not impose a final aggregate representation, but emits a partial schema that `GlobalGroupbyOperator` can consume. For example, AVG should usually be represented as `(sum, count)` in the local output, then the global update fragment merges those partials and the global extract fragment computes the final average.

## Preaggregation

`LocalGroupbyCodeContainer` can be constructed with `use_preagg=true`. The preaggregation path groups low-cardinality keys inside the shared memory and may emit multiple rows for the same key. Feed preaggregated local output into `GlobalGroupbyOperator` when unique final keys are required.

The preaggregation kernels use the dual-index ABI but read every column from global memory. TMA preload is a future work. Currently, the preaggregation fast path is automatically disabled when `preload_columns` is non-empty

## TMA Preload

The accumulate kernels can preload slices of the input columns using TMA into shared memory before the probe-and-aggregate loops reads them.

### Dual-index addressing

The kernels process the input one tile of rows at a time. Before folding a tile, each *preloaded* column's slice of that tile is bulk-copied into a shared-memory buffer while the other columns stay in global memory. Every row is then addressed by two indices: `local_idx`, its position within the current shared-memory tile, and `global_idx`, its absolute position in the column. A fragment reads a preloaded column from the shared tile at `local_idx` and every other column from global memory at `global_idx`.

Which columns are staged is fixed when the fragments are generated, so the set the operator stages must match the set the fragments were built for.

Each operator exposes two knobs: the input columns to stage (`preload_columns`) and the number of rows in each processing tile (`tile_rows`, a multiple of 128). Currently, variable-length (string), dictionary-encoded, and nullable columns cannot be staged and are always read from global memory.

### Compression

Staging is independent of how a column is encoded. The kernel copies a column's packed bytes and never decodes, and the JIT-fragments decode as they read.

### Representative rows

Grouping compares each incoming row against a stored *representative* row for its hash-table slot, and the final extract reads each surviving group's representative to emit the group's key. A representative is generally not in the tile currently being staged. In global groupby it can belong to an entirely different chunk. So, representatives are always read from global memory.
