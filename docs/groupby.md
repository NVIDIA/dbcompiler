# Groupby Operators

`LocalGroupbyOperator` groups one input chunk and emits a partial table. `GlobalGroupbyOperator` merges one or more chunks into one device-wide hash table and extracts the final groups in `finalize()`. Either groupby operator can be used directly, but a typical pipeline is `LocalGroupbyOperator -> GlobalGroupbyOperator` for low-cardinality groupby, and `GlobalGroupbyOperator` for high cardinality groupby.

Both operators are driven by stub fragments supplied by the caller. The fragments use a dual-index column-addressing ABI (see [TMA Preload](#tma-preload)): each receives a `ColumnLayout const* cols` descriptor, a `shared_base` tile pointer, and two row indices, `local_idx` for the row's position in the staged shared tile and `global_idx` for its absolute position in the column. A preloaded column is read from the tile at `local_idx`. Every other column is read from global memory at `global_idx`. The representative rows are not preloaded.

```cpp
extern "C" __device__ uint32_t row_hash(ColumnLayout const* cols, void const* shared_base,
                                        SizeType local_idx, SizeType global_idx);
extern "C" __device__ uint32_t row_equal(ColumnLayout const* lhs_cols, void const* shared_base,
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

`row_equal` returns zero for unequal keys and nonzero for equal keys. Its 32-bit result is an external JIT-fragment ABI requirement; generated LLVM comparison and short-circuit values remain `i1` inside the fragment.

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

## Packed Keys

When every key column is fixed-width and the keys together fit in 64 bits, the code generator emits `row_pack`, which packs a row's key into one `uint64_t`, and `row_unpack`, which writes it back into the output key columns. `GlobalGroupbyCodeContainer` then links the key/value-together kernels, where each slot stores the packed key followed by its aggregate state. A probe compares 64-bit keys instead of calling `row_equal` against a representative row, so this saves a random access, and extraction unpacks the slot's key instead of reading the input. Since no stored chunk is read again, this layout allows us to release chunks as soon as they are accumulated, which is more memory-efficient.

## Preaggregation

`LocalGroupbyCodeContainer` can be constructed with `use_preagg=true`. The preaggregation path groups low-cardinality keys inside the shared memory and may emit multiple rows for the same key. Feed preaggregated local output into `GlobalGroupbyOperator` when unique final keys are required.

The preaggregation path is two kernels that walk the input in tiles and stage preloaded columns just like the standard accumulate kernel (see [TMA Preload](#tma-preload)). A mapping kernel builds a block-local shared-memory hash table and assigns each row a block-local group id; an aggregate kernel folds each row into block-local aggregate states and emits one partial row per state per block. Both kernels use the same grid and tile walk, so a block sees the same rows in both phases and the block-local group ids stay valid across them.

Preload is configured per phase. The mapping kernel stages the key and filter columns (`mapping_preload_columns`); the aggregate kernel stages the measure columns (`aggregate_preload_columns`). In each kernel the staged tile shares the shared-memory budget with the block-local structure -- the hash table in the mapping kernel, the aggregate-state copies in the aggregate kernel -- so the per-block cardinality threshold and state capacity are solved per `execute()` from the actual (possibly bit-packed) tile size. If the tile leaves no room for a viable threshold, or any block exceeds it, the operator falls back to the standard accumulate path with hash map in the global memory, which stages the union of the two preload sets.

## TMA Preload

The accumulate kernels can preload slices of the input columns using TMA into shared memory before the probe-and-aggregate loops reads them.

### Dual-index addressing

The kernels process the input one tile of rows at a time. Before folding a tile, each *preloaded* column's slice of that tile is bulk-copied into a shared-memory buffer while the other columns stay in global memory. Staging is per buffer: a plain column stages its fixed-width data while a dictionary-encoded column stages its position list but not the dictionary itself. Every row is then addressed by two indices: `local_idx`, its position within the current shared-memory tile, and `global_idx`, its absolute position in the column. A fragment reads a preloaded column's staged buffer from the shared tile at `local_idx` and every other column from global memory at `global_idx`.

Which columns are staged is fixed when the fragments are generated, and it flows from there: the emitters record the set on each fragment's source, the code container adopts it, and the operator stages exactly what its container records. The set is therefore chosen once: `emit_global_groupby` takes a single `preload_columns` and `emit_local_groupby` takes `mapping_preload_columns` and `aggregate_preload_columns` (staged per phase, see [Preaggregation](#preaggregation)).

A plan supplies these sets through `AggregationNode::Tuning::mapping_preload_columns` and `aggregate_preload_columns`. Two-phase group-by stages them in their separate local kernels; keyless reduce and global-only group-by stage their union because one kernel reads both sets.

Each operator exposes knobs for the number of rows in each processing tile and, for `LocalGroupbyOperator`, an `occupancy_floor` (an absolute SM occupancy target clamped to what the kernel can achieve) that trades resident blocks for a larger staged tile and cardinality threshold. Plans set the tile size with `AggregationNode::Tuning::preload_tile_rows`, a positive multiple of 128.

### Compression

The kernel copies packed bytes and JIT fragments decode them while reading. Only the row-addressable shapes listed in [Compression](compression.md) can be staged.

### Representative rows

Grouping compares each incoming row against a stored *representative* row for its hash-table slot, and the final extract reads each surviving group's representative to emit the group's key. A representative is generally not in the tile currently being staged. In global groupby it can belong to an entirely different chunk. So, representatives are always read from global memory.
