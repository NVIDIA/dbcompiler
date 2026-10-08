# Compression

DBCompiler describes compression as a tree of codecs rather than as a single format tag. The tree captures how a logical sequence is represented, while the encoded buffers and their data-dependent parameters are stored separately. This gives the catalog, the in-memory column representation, the kernel layout, and both code-generation backends the same structural model.

The current implementation supports plain sequences, frame-of-reference bit packing, and run-length encoding as codec-tree nodes. It also supports dictionary encoding as a composition of a distinct-value stream and a position list of dictionary codes rather than as another node kind. The tree representation can describe cascades, but the executable combinations are intentionally narrower and are summarized in [Current implementation boundaries](#current-implementation-boundaries).

## Why a codec tree?

A single format tag can describe one encoding, but it cannot describe an encoding whose own streams are encoded differently. RLE makes this concrete: its run values and run boundaries are independent sequences with different access patterns, so treating the whole result as one opaque payload prevents either child from being compressed on its own. Adding a new tag for every combination would turn the format list into a cross product.

A codec tree makes that structure explicit. It also separates stable shape from runtime measurements: generated code needs to know that a leaf is FOR-bitpacked, but its minimum and bit width vary per column and belong with the data. The same distinction lets a catalog describe an encoding before buffers exist and lets a compiled fragment serve different instances of the same shape.

## A column is a bundle of streams

A codec tree describes one logical sequence. A column contains several parallel streams with different meanings and lifetimes:

- The fixed-width value stream is an `EncodedSequence` and may use a multi-node codec tree.
- A string column also has a plain variable-length byte heap. Its fixed-width values are `StringView` words that refer into this heap.
- A column may have a `PositionList` that maps logical rows to physical value entries. Its indices have their own encoding, independent of the values.
- A nullable column may have a plain validity stream with one byte per physical value entry. The mask can be absent at runtime when all values are valid even though the schema remains nullable.

Keeping these streams separate is important. A position list changes how rows reach values, but it is not an encoding stage of those values. Likewise, a validity mask describes values in parallel rather than transforming them. When a position list is materialized, DBCompiler gathers both the fixed-width values and validity through the same indices. For strings it gathers only the `StringView` words; their offsets still refer to the unchanged byte heap.

## Encoding shape and encoded data

Compression is split between two representations: `CodecSpec` describes the shape of an encoding, and `EncodedSequence` describes one instance of that shape in memory.

### `CodecSpec`: the immutable shape

A `CodecSpec` contains only information that changes generated code: the codec at each node and the named children of an interior node. The implemented node kinds are:

- `plain`: a dense, directly indexable sequence.
- `for_bitpack`: frame-of-reference bit packing.
- `linear`: a per-row linear reference plus a bit-packed residual.
- `delta_bitpack`: whole-sequence adjacent-delta bit packing.
- `rle`: an interior node with a `run_values` child and a `run_ends` child.

RLE children are named because their roles are different. `run_values` holds one value per run, while `run_ends` holds the boundaries used to find a row's run. Modeling them as independent sequences allows the tree to represent shapes such as `rle(for_bitpack,plain)`; the executable shapes are listed in [Current implementation boundaries](#current-implementation-boundaries), and generic access supports none of them.

Specs are immutable and shared. Data-dependent facts such as a reference value, bit width, or run count do not belong in the spec, so columns with the same codec shape can use the same generated kernel. `CodecSpec::serialize()` provides a canonical name for the shape, such as `rle(plain,plain)`.

Each codec spec computes an `AccessClass`, from cheapest to most expensive:

- `plain` means a bare indexed load suffices. Only a plain leaf is plain.
- `random` means a row can be reached in constant time, but with decode arithmetic. FOR and LINEAR leaves are random-access.
- `searchable` means a row can be reached with a search. RLE is searchable when its run ends are random-access and reaching its run values is no more expensive than a search.
- `sequential` means the preceding values must be processed before an arbitrary row can be reached.

The classification composes through codec trees and across the value and position-list streams: `ColumnEncoding::codec_access_class()` reports the more expensive codec access of the two. Merely having a plain position list does not change that class, because indirection is a row-layout property rather than compression. `MaterializationTarget` therefore carries two independent requirements: `codec_access` says which encoded streams the consumer can read, while `row_layout` names the exact output shape. A `positioned` result has a position list and a `dense` result does not.

### `EncodedSequence`: the runtime instance

An `EncodedSequence` holds a shared spec and a flat vector of `EncodedSlot`s. There is exactly one slot per codec-tree node, ordered by depth-first pre-order. Each slot's buffer retains the usual owning-or-borrowed semantics, so a sequence can also represent a view. The runtime representation is deliberately flat because the spec already owns the tree structure; mirroring that structure beside the buffers would duplicate information that could drift.

Each `EncodedSlot` contains a `Buffer` and `CompressionMetadata`. A leaf normally carries payload bytes. An interior node may have no bytes and carry only node-level metadata. For example, an RLE root stores `num_runs` in its metadata while its two children own the run-values and run-ends buffers.

The pre-order layout also makes a subtree a contiguous slice of slots. `EncodedSequence::release_subtree()` uses that property to move a subtree into a standalone sequence without copying its payload. The current RLE materialization path uses this operation to peel out the run-values stream after mapping logical rows to run indices.

`EncodedSequence::replace_subtree()` is the inverse: it swaps one subtree for another sequence of any shape and node count, renumbers the spec around it with `CodecSpec::replace_subtree()`, and leaves every other slot untouched. This is how one stream of a column is re-encoded in place, which is what decoding a `delta_bitpack` leaf back to a plain one amounts to. Neither operation copies a sibling's payload.

## Implemented encodings

### Plain

A plain sequence has one node and one dense payload buffer. Constructing an `EncodedSequence` from a `Buffer` creates this form implicitly, so unencoded columns use the same interfaces and layout machinery as encoded columns.

Plain nodes have no codec-specific metadata. When a plain buffer is staged into shared memory, the layout builder supplies its element width so the staging path can size the transfer.

### Frame-of-reference bit packing

FOR bit packing stores each value as an unsigned delta from the column minimum and packs those deltas at the smallest width that covers the column's range. The encoded sequence is a single `for_bitpack` leaf. Its payload contains packed words, while `min_val` and `bit_width` live in the slot metadata. A width of zero represents a constant column and needs no payload bits.

The encoder supports `INT32`, `DATE`, `INT64`, and `DECIMAL64`. At ingest, a whole-column FOR-encoded value stream must be non-nullable and have no position list. Operators may later attach a dense position list, and materialization then decodes and gathers only the selected rows; without one it decodes the whole column. Generated LLVM and NVRTC readers can decode a direct FOR leaf from global or staged memory.

Position-list codes may independently use FOR bit packing. This is how dictionary codes are compressed without introducing a separate combined codec.

### LINEAR

LINEAR and FOR are separate codecs that share the same bit-packed residual layout. FOR applies one column minimum as its reference; LINEAR applies `slope * row + intercept`. The LINEAR payload stores only unsigned residuals, while `slope`, `intercept`, and `bit_width` live in slot metadata.

Generated LLVM and NVRTC readers decode `linear` values from global or staged memory. For a staged slice, the residual uses the tile-local index while the reference uses the global row.

### Whole-sequence delta bit packing

`delta_bitpack` stores the first element as a base and bit-packs the differences between adjacent elements. A bit width of zero represents a constant sequence or a single element.

Because each value depends on all preceding differences, the codec supports only whole-sequence decoding, not random access. It can encode column values and position lists, which `Column::materialize()` restores when needed. The metadata records how many elements the payload holds, because a row count stops describing that once a position list is layered over the stream, and a decode that walks from the first element still needs its length.

### Run-length encoding

The RLE encoder currently supports non-nullable `INT64` columns. It always produces `rle(plain,plain)`; encoding one of the two streams further is a separate step the caller takes on the result, which is how the Parquet loader reaches `rle(linear,delta_bitpack)` when a column's schema asks for it. A child codec covers one entry per run, so it is sized against the run count rather than the row count. RLE uses three slots:

| Pre-order offset | Node | Payload | Metadata |
|---|---|---|---|
| 0 | RLE root | none | number of runs, and the number of rows those runs cover |
| 1 | run values | one `INT64` value per run, plain, FOR-bitpacked, LINEAR, or delta-bitpacked | the leaf's codec parameters |
| 2 | run ends | `num_runs + 1` boundaries, plain `SizeType` or delta-bitpacked | the leaf's codec parameters |

The final run-end entry is the total row count, which acts as a sentinel for binary search. The two leaf buffers are separate allocations, so the streams can be addressed and moved independently.

The root's metadata repeats that row count on the host, because a caller weighing a whole-column decode needs it before any launch and `Column::num_rows()` reports the rows a position list names rather than the rows the runs cover.

Generic generated column reads do not directly decode RLE. Run-oriented operators consume its three slots explicitly. Materialization restores run ends when needed for search and restores run values that cannot be read by run index while preserving the runs.

`decode_rle()` is the other way out of an RLE tree: it writes each run's value across the rows the run covers, in a single pass with no index array in between. Both run streams have to be plain, because the pass does not decode as it goes.

### Dictionary representation

Dictionary encoding is represented as a composition of column streams rather than as a codec-tree node. `encode_dictionary()` returns independently owned dictionary values, optional varlen data, one `SizeType` code per source row, and the cardinality. `build_dict()` is the consuming compatibility wrapper: it calls that encoder and replaces the input column with the dictionary buffers and a position list. `ColumnDescriptor::has_pos_list` records this indirection, and `pos_list_spec` describes the codes.

The dictionary values are currently plain. The codes may be plain, FOR-bitpacked or delta-bitpacked. Generated column access resolves the first two as a gather through the position list; delta-bitpacked codes are restored before the gather rather than read by it. This makes “dictionary with bit-packed codes” the combination of a plain value stream, a position list, and a position-list spec rather than a special compression format.

## Materializing to a target

`Column::materialize(stream, mr, target)` applies only the rewrite needed to meet both dimensions of `target`. `plan_materialization(type, encoding, target, context)` supplies the exact result, an ordered codec recipe, and whether a dense gather follows:

1. The planner builds an ordered codec-preparation recipe. `execute_codec_recipe` runs those steps, including the runtime RLE strategy where needed.
2. A positioned-to-dense change executes its preparation recipe first, then `gather_to_dense` only gathers the prepared random-access streams into plain dense values.
3. A dense-to-positioned change is rejected because materialization does not create position lists.

Lowering plans before code generation because kernels need the exact result shape, and runtime applies the same plan.

### Planner and runtime flow

```text
Column::materialize(target)
│
├─ plan_materialization
│  ├─ target already satisfied ───────────────→ return unchanged
│  ├─ current and target layouts match
│  │  └─ plan_codec_access
│  │     ├─ RLE tree ─────────────────────────→ plan_rle_access
│  │     └─ ordinary value stream ────────────→ plan_value_stream_access
│  ├─ positioned → dense ─────────────────────→ plan_gather_to_dense
│  └─ dense → positioned ─────────────────────→ reject
│
├─ MaterializationPlan
│  ├─ codec_recipe
│  ├─ gather_to_dense
│  └─ result
│
├─ execute_codec_recipe
│  ├─ decode_run_ends ────────────────────────→ decode_rle_run_ends
│  ├─ decode_run_values ──────────────────────→ decode_rle_run_values
│  ├─ decode_position_list ───────────────────→ PositionList::decode_indices
│  ├─ decode_value_stream ────────────────────→ Column::decode_value_stream
│  └─ dispatch_rle_strategy
│     ├─ no position list ─────────────────────→ direct_decode_rle
│     └─ position list
│        ├─ named rows below 40% ──────────────→ binary_search_rle
│        └─ named rows at or above 40% ────────→ direct_decode_rle
│
├─ gather_to_dense == true ───────────────────→ Column::gather_to_dense
└─ verify encoding() == plan.result
```

### RLE materialization

When codec access or a layout change requires removing RLE, runtime uses `dispatch_rle_strategy`, followed by `gather_to_dense` when a positioned column must become dense:

- **Whole column, random or plain dense target**: restore one plain value per run and call `decode_rle()` directly. A whole column names 100% of the physical rows, so building a full-length run-index position list first adds work and indirection without preserving any selectivity. This is the Q18 groupby-key path.
- **Random or plain positioned target**: the input must already have a position list. Run values become plain if needed, then the runtime selectivity choice applies independently of their original codec: below `rle_direct_decode_row_share_percent`, map only named rows to runs; at or above it, directly decode all physical rows and preserve the existing position list. Both choices leave plain values behind a plain position list, so code generation sees one stable shape. The filtered case is used by Q3, Q7, and Q10.
- **Position list, dense layout required**: `dispatch_rle_strategy` uses the same selectivity threshold before the gather. Below it, the binary-search path maps only named rows to runs and the gather reads those runs into one dense buffer. At or above it, the direct path expands all physical rows and the gather reads the named rows through the original position list. The highly selective Q21 path uses binary search.

The 40% threshold applies whenever `dispatch_rle_strategy` runs on an RLE column with a position list, regardless of the target layout or run-values codec. The dense direct path performs an additional gather after expansion, so this shared threshold is provisional and should be retuned from benchmark results.

### Dense gather

`gather_to_dense` is the only positioned-to-dense operation. The materialization planner records both the codec-preparation recipe and the final gather, and runtime executes them in that order.

The gather composes one value reader with one position reader. Plain, FOR-bitpacked, and LINEAR readers can be combined in one kernel. Its inputs are already random-access: the recipe restores sequential codecs and resolves RLE by binary search or direct decode before the gather starts.

## From schema to device memory

`CatalogColumnSchema` pairs a column's name and type with a `ColumnEncoding`: the value spec, whether dictionary indirection is present, and the position-list spec. The eager parquet loader first builds the dictionary when requested, then encodes the value stream, and finally encodes the dictionary codes. Compression happens on the GPU after dense parquet data is loaded.

The catalog rejects malformed encodings and partitions whose type or encoding differs from the registered schema.

The NVCOMP-Parquet writer compresses every integer stream with nvCOMP 6.0 Cascaded in asymmetric mode at compression level 7, favoring compression ratio because the files are written once and scanned repeatedly. This covers plain fixed-width columns (`INT32`, `DATE`, `INT64`, and `INT64`-backed decimals), fixed-width dictionary values, string end offsets, and UInt32 dictionary codes. Floating-point values are compressed as unsigned integers of the same width, preserving their raw bits, and string characters use Snappy. The writer considers dictionary encoding independently for each nonempty column chunk. The file scan decodes the dictionary and codes into an ordinary position-list-backed column, then gathers it before returning, so its observable output remains dense and code generation does not need to predict the writer's heuristic.

Query assembly may select an encoding based on input residency. The compressed TPC-H queries keep device-resident RLE run ends plain and delta-bitpack host-resident run ends, which are restored to device memory before search. This policy is resolved to one `ColumnEncoding` before table registration, so the catalog, loader, and code generation remain residency-agnostic.

Plan compilation combines a projected scan column's registered type and encoding into a `ColumnDescriptor`, which is what code generation consumes.

An in-memory scan cannot row-slice compressed values or position lists, so a projection containing either makes the scan emit each partition as one chunk.

## Compact kernel layout

Recursive host objects are not passed to kernels. `make_slot_map()` flattens a table into a compact `ColumnLayout`, assigning only the slots each column needs. Slots are ordered by column, and within each column as:

1. One value slot per codec-tree node, in depth-first pre-order.
2. A varlen slot for a string column.
3. A position-list slot when the column has one.
4. A validity slot when the schema type is nullable.

The value slots are consecutive, so a codec node's device slot is `data_base + preorder_offset`. A position list currently occupies exactly one slot, while varlen and validity remain plain single-buffer streams.

Slot existence depends on the schema and codec shape, not on incidental runtime state. In particular, a nullable column always receives a validity slot; if no mask is materialized, that slot contains a null pointer. This keeps every later slot stable for a compiled kernel.

`ColumnLayout` holds parallel arrays of buffer pointers, shared-memory offsets, and per-slot compression metadata. It has capacity for 128 slots, preserving the roughly 3.5 KB kernel-parameter footprint of the previous fixed four-slots-per-column layout. A plain, non-nullable fixed-width column now costs one slot instead of four, while a three-node RLE value costs three.

## Generated column access

`AccessPlan` is the shared routing decision for the LLVM and NVRTC backends. Given a `ColumnDescriptor`, its assigned slots, and the fragment's preload set, it records whether a read is direct or gathered through a position list, which slot supplies the row index, which codec that slot uses, and whether it is read from shared or global memory.

`FragmentBuilder` uses the same routing core to generate typed, decode-aware CUDA reads for runtime fragments. Query code binds a column by logical column index and works with a named local; it does not hard-code layout slots, casts, preload routing, or bit-unpacking calls. LLVM's `DualIndexAccess` consumes the equivalent `AccessPlan`, so both code-generation paths agree with the layout builder.

The generated access path currently supports plain, FOR-bitpacked, and LINEAR leaves for direct reads, including when those leaves hold a position list. The Parquet loader only produces plain, FOR-bitpacked, or delta-bitpacked position lists; manually constructed LINEAR position lists remain readable. RLE is handled by run-oriented kernels or by materialization rather than by the generic reader.

A `sequential` codec has no generated read. A column may still declare and carry one, but emitting a read for it requires materialization first. A nested `delta_bitpack` leaf remains valid because its owner restores it before use.

Shared-memory staging copies row-addressable payload bytes without decoding them. A column reached through a position list stages its indices; otherwise it stages fixed-width values of at most eight bytes. Nullable columns, RLE position lists, RLE or delta-bitpacked value streams, and variable-length values without a position list cannot be staged.

## Where decoding is placed

For each consumer, lowering compares both fields of its `MaterializationTarget` with the current column. `materialize_if_needed` inserts a `MaterializeBlueprint` only when either the codec-access or row-layout requirement is unmet, then updates the descriptor to the planned result.

- Generated expressions ask for `random` codec access with the input's exact current layout, escalating to dense plain values when `is_directly_readable` rejects the planned shape.
- Consumers of raw buffers ask for dense plain values. Sort keeps an existing position list only when its values are already plain and merely decodes the position-list codec; otherwise it asks for dense plain values. An RLE semi-join asks for searchable codecs with dense layout because its run-oriented input has no position list.
- Row-selecting operators preserve carried value encodings but require each retained position list to support composition.

A column-reference collector limits generated-expression demands to referenced columns, so columns merely carried through those operators keep their encoding. An explicit `MaterializeNode` requests dense plain values for its materialization selection.

## The run-oriented semi/anti join

Plan compilation uses the run-oriented probe for a build-left semi or anti join with one non-nullable `INT64` RLE probe key, no probe position list, plain or delta-bitpacked run ends, and supported run values. It materializes the key to `searchable`; other shapes use the generic probe.

The build and probe keys may be in any column.

## Worked example

Consider an `INT64` column with one million rows and 40,000 runs. The RLE encoder produces the spec `rle(plain,plain)` and an `EncodedSequence` with three slots: an empty root carrying `num_runs = 40000`, a dense 40,000-entry run-values buffer, and a 40,001-entry run-ends buffer.

If this is the first column in a table, those nodes occupy layout slots 0, 1, and 2. A following plain `INT64` column begins at slot 3; no fixed per-column stride is involved. A run-oriented kernel reads the run count from slot 0, values from slot 1, and boundaries from slot 2.

If a filter later selects rows from the RLE column, its position list names rows in the original one-million-row space. The binary-search strategy searches slot 2 to convert those rows to run indices and releases the subtree at pre-order offset 1 as a standalone value sequence. A dense target then gathers through the new run-index position list. The run-values payload is reused rather than copied during the subtree peel.

## Current implementation boundaries

The data model is more general than the combinations currently executed:

- Value specs can represent nested codec trees, but ingest currently produces only plain leaves, the FOR leaf, `linear`, `delta_bitpack`, and RLE whose run values are plain, `for_bitpack`, `linear`, or `delta_bitpack` and whose run ends are plain or `delta_bitpack`.
- Dictionary encoding is supported outside the value tree as plain distinct values plus a plain, FOR-bitpacked or delta-bitpacked position list of codes.
- Position lists are encoded sequences but are restricted to one node; plain, FOR-bitpacked, LINEAR, and delta-bitpacked indices are supported and encoded indices can be restored to plain.
- Varlen heaps and validity masks are plain buffers.
- Generic generated reads support plain, FOR-bitpacked, and LINEAR values, plus dictionary-style gathers into plain values. Neither RLE nor `delta_bitpack` is decoded by the generic reader.
- RLE encoding produces `rle(plain,plain)` and refuses a column it cannot shrink. Materialization supports non-nullable `INT64` with plain, FOR-bitpacked, LINEAR, or delta-bitpacked run values, and plain or delta-bitpacked run ends. Nested children are not supported.
- `delta_bitpack` is restored whole before use rather than read in place, and only where a consumer needs the elements.
- Generated and final position-list gathers read plain, FOR-bitpacked, or LINEAR indices directly. Sequential indices are restored first.
- Some assembly paths construct descriptors explicitly; all emitters still use descriptors and the shared access resolver.
