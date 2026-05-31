# Groupby Operators

`LocalGroupbyOperator` groups one input chunk and emits a partial table. `GlobalGroupbyOperator` stores one or more chunks and merges them during `finalize()`. Either groupby operator can be used directly, but a typical pipeline is `LocalGroupbyOperator -> GlobalGroupbyOperator` for low-cardinality groupby, and `GlobalGroupbyOperator` for high cardinality groupby.

Both operators are driven by stub fragments supplied by the caller:

```cpp
extern "C" __device__ uint32_t row_hash(void const* const* columns, SizeType row_idx);
extern "C" __device__ bool row_equal(void const* const* lhs_columns,
                                     SizeType lhs_row_idx,
                                     void const* const* rhs_columns,
                                     SizeType rhs_row_idx);
extern "C" __device__ void aggregate_init(void* state);
extern "C" __device__ void aggregate_update(void* state,
                                            void const* const* columns,
                                            SizeType row_idx);
extern "C" __device__ void aggregate_extract(void const* const* input_columns,
                                             SizeType input_row_idx,
                                             void const* state,
                                             void** output_columns,
                                             SizeType output_row_idx,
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
