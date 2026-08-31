/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights
 * reserved. SPDX-License-Identifier: LicenseRef-NvidiaProprietary
 *
 * NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
 * property and proprietary rights in and to this material, related
 * documentation and any modifications thereto. Any use, reproduction,
 * disclosure or distribution of this material and related documentation
 * without an express license agreement from NVIDIA CORPORATION or
 * its affiliates is strictly prohibited.
 */

#pragma once

#include <dbcompiler/codegen/access_plan.hpp>
#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/plan/column_descriptor.hpp>
#include <dbcompiler/types.hpp>

#include <array>
#include <string>
#include <vector>

namespace dbcompiler {

/**
 * @brief The entry point a fragment defines.
 *
 * Selects the emitted `extern "C" __device__` signature and, with it, the row-index context each
 * side's column reads use: which `ColumnLayout` parameter they address, whether a shared-memory
 * base is in scope (so the side can read staged tiles), and which row index applies.
 */
enum class FragmentKind {
  filter_predicate,           ///< `unsigned int (cols, shared_base, local_idx, global_idx)`
  row_hash,                   ///< `unsigned int (cols, shared_base, local_idx, global_idx)`
  row_pack,                   ///< `uint64_t (cols, shared_base, local_idx, global_idx)`
  row_equal,                  ///< `unsigned int (lhs_cols, shared_base, lhs_*, rhs_cols, rhs_idx)`
  groupby_aggregate_update,   ///< `void (state, cols, shared_base, local_idx, global_idx)`
  reduce_aggregate_update,    ///< `void (cols, shared_base, local_idx, global_idx, aggregate)`
  groupby_aggregate_extract,  ///< `void (input_cols, input_global_idx, state, output_columns, ...)`
  row_unpack,                 ///< `void (packed_key, output_columns, output_row_idx)`
  join_row_predicate,  ///< `unsigned int (probe_cols, probe_shared, probe_*, build_cols, ...)`
  rle_probe_residual,  ///< `bool (build_cols, build_row, probe_cols, probe_row, probe_key)`
};

/// Which input table a bound column belongs to. Single-table fragment kinds use `primary` only.
/// Both kinds that pair a probe table with a build table -- `join_row_predicate` and
/// `rle_probe_residual` -- put the probe side on `primary` and the build side on `secondary`,
/// whichever order the kernel takes its parameters in.
enum class FragmentSide {
  primary,    ///< `cols` / `lhs_cols` / `probe_cols`. The only side that can read a staged tile.
  secondary,  ///< `rhs_cols` / `build_cols`. Always read at a global row index.
};

/**
 * @brief Assembles the NVRTC source of one JIT fragment from column descriptors and a body.
 *
 * The builder owns everything that depends on how columns are physically laid out: it emits the
 * `extern "C"` wrapper, the includes, and one typed local per bound column whose initializer
 * resolves the column's slot, staging, and codec through the shared `AccessPlan` core. The body
 * the caller supplies is verbatim CUDA over those locals, so query authors write business logic
 * and never spell out slot arithmetic, element casts, or decode calls.
 *
 * A bound fixed-width column yields one local named after the binding. A bound STRING column
 * yields two: the 8-byte StringView word under the binding name, and its varlen byte base under
 * `<name>_chars`, which is what the string hashing and comparison helpers take.
 *
 * Reading a column is one concept with three placements, in decreasing order of automation. Step
 * down a rung only when the one above cannot express what the fragment needs:
 *
 * - `bind` -- the builder places the read in the fragment's prologue. The default, and the only
 *   form that leaves the body free of replacement fields.
 * - `declare` -- the body places the same typed declaration itself, for when *when* the read
 *   happens matters.
 * - `value_expression` -- the body places a bare expression, for when the value feeds a larger
 *   expression instead of being named directly.
 *
 * Writes to a fragment's output columns are not the builder's concern; those go through the
 * interleaved `void**` array and stay verbatim in the body.
 *
 * Example:
 * @code
 * FragmentBuilder builder{FragmentKind::filter_predicate};
 * builder.set_columns(FragmentSide::primary, descriptors, preload_columns)
 *   .bind("shipdate", 6)
 *   .set_body("return shipdate <= 10471;");
 * NvrtcSource source = builder.render("filter_predicate.cu");
 * @endcode
 */
class FragmentBuilder {
 public:
  /**
   * @brief Constructs a builder for a fragment of `kind`.
   *
   * @param[in] kind Entry point the fragment defines.
   */
  explicit FragmentBuilder(FragmentKind kind);

  /**
   * @brief Overrides the emitted entry-point name, which defaults to the kind's canonical name.
   *
   * Use this where an operator expects a distinct symbol per side, such as a join's separate
   * build and probe hashers.
   *
   * @param[in] entry_name Name of the emitted `extern "C" __device__` function.
   */
  FragmentBuilder& set_entry_name(std::string entry_name);

  /**
   * @brief Sets the columns of one input side.
   *
   * @throw LogicError if the kind has no such side, `preload_columns` is non-empty for the
   *        secondary side, or that side has no shared-memory base in scope.
   *
   * @param[in] side            Input side the columns belong to.
   * @param[in] descriptors     One descriptor per column, in column order.
   * @param[in] preload_columns Indices of columns the fragment reads from the staged shared-memory
   *                            tile instead of global memory. This is the only place a preload set
   *                            is chosen: render() records it on the returned source, and the code
   *                            container built from that source hands it to the operators that
   *                            stage the tile.
   */
  FragmentBuilder& set_columns(FragmentSide side,
                               std::vector<ColumnDescriptor> descriptors,
                               std::vector<SizeType> preload_columns = {});

  /**
   * @brief Binds `name` to the value of column `column_idx` at `side`'s current row.
   *
   * @param[in] name       Identifier the body reads the value through.
   * @param[in] column_idx Index of the column within `side`'s table.
   * @param[in] side       Input side the column belongs to.
   */
  FragmentBuilder& bind(std::string name,
                        SizeType column_idx,
                        FragmentSide side = FragmentSide::primary);

  /**
   * @brief Returns the declaration `bind` would hoist, for the body to place itself.
   *
   * Same guarantees as `bind` -- the local's type comes from the descriptor, and a STRING column
   * yields its `<name>_chars` companion too -- but the body decides *where* the read happens. Use
   * it where placement is load-bearing: a predicate whose conjuncts short-circuit
   * most-selective-first should read its later columns only for the rows the earlier ones kept,
   * which a hoisted binding would defeat.
   *
   * The returned text is one or more complete statements, each newline-terminated, so it splices
   * directly into a body as a `{}` replacement field.
   *
   * Requires `set_columns` for `side` to have been called already.
   *
   * @throw LogicError if `column_idx` has no descriptor on `side`.
   *
   * @param[in] name       Identifier the body reads the value through.
   * @param[in] column_idx Index of the column within `side`'s table.
   * @param[in] side       Input side the column belongs to.
   */
  [[nodiscard]] std::string declare(std::string const& name,
                                    SizeType column_idx,
                                    FragmentSide side = FragmentSide::primary) const;

  /**
   * @brief Returns the CUDA expression reading column `column_idx`'s value at `side`'s current row.
   *
   * This is the least automated of the three column-read forms; reach for it only when the value
   * feeds a larger expression before being named, so there is no column-typed local to declare.
   * For example, comparing extracted years reads a DATE column through a conversion:
   * `int const lhs_year = year_from_epoch_days(<value_expression>);` -- the local's type describes
   * the conversion's result, not the column, so `declare` cannot express it. When you are simply
   * naming the column's own value, prefer `bind` (hoisted) or `declare` (placed), which derive the
   * type for you.
   *
   * Requires `set_columns` for `side` to have been called already.
   *
   * @throw LogicError if `column_idx` has no descriptor on `side`.
   *
   * @param[in] column_idx Index of the column within `side`'s table.
   * @param[in] side       Input side the column belongs to.
   */
  [[nodiscard]] std::string value_expression(SizeType column_idx,
                                             FragmentSide side = FragmentSide::primary) const;

  /**
   * @brief Returns the CUDA expression for the varlen byte base of a STRING column on `side`.
   *
   * Pairs with `value_expression` for string columns the body reads without binding, and is what
   * the string hashing and comparison helpers take as their varlen argument.
   *
   * @throw LogicError if `column_idx` has no descriptor on `side` or is not a STRING column.
   *
   * @param[in] column_idx Index of the column within `side`'s table.
   * @param[in] side       Input side the column belongs to.
   */
  [[nodiscard]] std::string varlen_expression(SizeType column_idx,
                                              FragmentSide side = FragmentSide::primary) const;

  /**
   * @brief Sets the columns of the output table the fragment writes.
   *
   * Only fragment kinds that write an output table need to call this. Without set_output_columns(),
   * calling output_expression(column_idx) throws LogicError.
   *
   * @throw LogicError if this fragment kind writes no output table.
   *
   * @param[in] descriptors One descriptor per output column, in output column order.
   */
  FragmentBuilder& set_output_columns(std::vector<ColumnDescriptor> descriptors);

  /**
   * @brief Returns the assignable CUDA expression for output column `column_idx` at the fragment's
   * current output row.
   *
   * The write-side counterpart of `value_expression`: it resolves the output slot so a body never
   * writes slot arithmetic of its own, which is what keeps a hand-written extract from drifting out
   * of agreement with the slot map when the output's shape changes. The result is an lvalue, so it
   * is used as the left side of an assignment.
   *
   * Requires `set_output_columns` to have been called already.
   *
   * @throw LogicError if this kind writes no output table, or `column_idx` has no descriptor.
   *
   * @param[in] column_idx Index of the column within the output table.
   */
  [[nodiscard]] std::string output_expression(SizeType column_idx) const;

  /**
   * @brief Adds an include emitted above the fragment.
   *
   * The table accessors, and the codec and string helpers implied by the bound columns, are
   * included automatically; use this only for headers the body itself needs.
   *
   * @param[in] header_path Include argument, for example `<dbcompiler/nvrtc/row_hasher.cuh>`.
   */
  FragmentBuilder& add_include(std::string header_path);

  /**
   * @brief Adds verbatim declarations emitted between the includes and the entry point.
   *
   * @param[in] declarations CUDA source, for example a shared aggregate-state struct.
   */
  FragmentBuilder& add_preamble(std::string declarations);

  /**
   * @brief Sets the fragment body: verbatim CUDA over the bound locals.
   *
   * @param[in] body Statements placed inside the emitted entry point.
   */
  FragmentBuilder& set_body(std::string body);

  /**
   * @brief Renders the assembled CUDA source.
   *
   * @throw LogicError if a binding names a column with no descriptor, or the body is unset.
   */
  [[nodiscard]] std::string render_source() const;

  /**
   * @brief Renders the fragment as an NVRTC source ready to hand to a code container.
   *
   * The returned source carries the primary side's preload set in its `preload_columns`. Prefer
   * this over wrapping render_source() text by hand.
   *
   * @param[in] program_name Name passed to nvrtcCreateProgram, for example `filter_predicate.cu`.
   */
  [[nodiscard]] NvrtcSource render(std::string program_name) const;

 private:
  /// One input side's columns, their layout slots, and the operator's staging choice for them.
  /// Routing is resolved per read rather than stored, so a column no fragment reads never has to be
  /// readable. The slot assignment is not per-read: it depends on every column of the side, so it
  /// is computed once when the side is set.
  struct SideColumns {
    std::vector<ColumnDescriptor> descriptors;
    std::vector<SizeType> preload_columns;
    SlotMap slots;
  };

  /// The output table's columns and their layout slots. An output is plain by construction, so
  /// unlike an input side there is no routing, staging, or codec state to resolve -- only where
  /// each column's buffer lives.
  struct OutputColumns {
    std::vector<ColumnDescriptor> descriptors;
    SlotMap slots;
  };

  /// A column bound to a body-visible identifier.
  struct Binding {
    std::string name;
    SizeType column_idx = 0;
    FragmentSide side   = FragmentSide::primary;
  };

  [[nodiscard]] SideColumns const& side_columns(FragmentSide side) const;

  /// Resolves how column `column_idx` of `side` is read. Throws if its encoding is one no read can
  /// be emitted for, which is why this is deferred to the columns a fragment actually reads.
  [[nodiscard]] AccessPlan plan_for(SizeType column_idx, FragmentSide side) const;

  /// Emits the declarations a binding contributes to the entry point's prologue.
  [[nodiscard]] std::string emit_binding(Binding const& binding) const;

  FragmentKind kind_;
  std::string entry_name_;
  std::array<SideColumns, 2> sides_;
  OutputColumns output_;
  std::vector<Binding> bindings_;
  std::vector<std::string> includes_;
  std::vector<std::string> preamble_;
  std::string body_;
  bool body_set_ = false;
};

}  // namespace dbcompiler
