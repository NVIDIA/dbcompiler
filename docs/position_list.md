# Position Lists

A `PositionList` maps a column's logical rows to physical entries in the column data buffer. Operators such as filters, joins, and sorts can emit a new logical row order by attaching or composing position lists (late materialization) instead of gathering every column immediately (early materialization).

## Ownership Model

Columns store position lists as `std::shared_ptr<PositionList>` because multiple columns may reference the same position-list object. This matters most when the `PositionList` owns its inner `Buffer`: sharing the object lets those columns share one device index buffer and keeps that buffer alive until the last referencing column is gone.

The `Buffer` inside `PositionList` decides whether the index bytes are owned or borrowed. An owning position list owns device storage, while a non-owning position list is just a view over externally owned index bytes. The caller that creates a non-owning position list must ensure the referenced bytes outlive all columns that use it.

Creating a non-owning view with `PositionList::borrow()` returns a new `std::shared_ptr<PositionList>` wrapper. Different columns may therefore hold different `shared_ptr` objects even when they view the same underlying index bytes. That is fine: `shared_ptr` identity is about lifetime of the wrapper and, for owning lists, the owned buffer. It is not used to determine whether two position lists should be composed together.

## Compose Cache

`compose_table_pos_list()` caches composed position lists by the raw index pointer returned from `PositionList::data()`, not by `std::shared_ptr` identity and not by whether the inner `Buffer` owns its bytes. If two columns reference position lists whose `data()` pointers are the same, the composed result is computed once and reused across those columns.

This means non-owning borrowed views work with the cache naturally. For example, a row-sliced table view over a position-list-backed column can create a borrowed position-list view over `original->data() + start_idx`. If several projected columns borrow that same slice, they may hold different `shared_ptr<PositionList>` wrappers, but they share the same `data()` pointer and therefore hit the same compose-cache entry. Different slice starts produce different `data()` pointers, so they intentionally compose separately.
