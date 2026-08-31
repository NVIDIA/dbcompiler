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

#include <dbcompiler/codegen/fragment_builder.hpp>
#include <dbcompiler/error.hpp>

#include <algorithm>
#include <format>
#include <string>
#include <utility>
#include <vector>

namespace dbcompiler {

namespace {

/// The row-index context one input side's column reads use. A null `cols_param` means the
/// fragment kind has no such side; a null `shared_param` means no shared-memory base is in scope,
/// so that side cannot read staged tiles.
struct SideContext {
  char const* cols_param   = nullptr;
  char const* shared_param = nullptr;
  char const* local_idx    = nullptr;
  char const* global_idx   = nullptr;
};

/// The output table one fragment kind writes. A null `cols_param` means the kind writes none.
struct OutputContext {
  char const* cols_param = nullptr;
  char const* row_idx    = nullptr;
};

/// The emitted entry point of one fragment kind.
struct FragmentSpec {
  char const* entry_name;
  char const* return_type;
  char const* parameters;
  SideContext primary;
  SideContext secondary;
  OutputContext output = {};
};

FragmentSpec const& fragment_spec(FragmentKind kind)
{
  // Parameter lists are wrapped to keep the emitted source readable when dumped.
  static constexpr SideContext dual_index{"cols", "shared_base", "local_idx", "global_idx"};

  static constexpr FragmentSpec filter_predicate{
    .entry_name  = "filter_predicate",
    .return_type = "unsigned int",
    .parameters =
      "ColumnLayout const* cols,\n"
      "                                            void const* shared_base,\n"
      "                                            unsigned int local_idx,\n"
      "                                            unsigned int global_idx",
    .primary   = dual_index,
    .secondary = {}};

  static constexpr FragmentSpec row_hash{
    .entry_name  = "row_hash",
    .return_type = "unsigned int",
    .parameters =
      "ColumnLayout const* cols,\n"
      "                                            void const* shared_base,\n"
      "                                            unsigned int local_idx,\n"
      "                                            unsigned int global_idx",
    .primary   = dual_index,
    .secondary = {}};

  static constexpr FragmentSpec row_pack{
    .entry_name  = "row_pack",
    .return_type = "unsigned long long",
    .parameters =
      "ColumnLayout const* cols,\n"
      "                                            void const* shared_base,\n"
      "                                            unsigned int local_idx,\n"
      "                                            unsigned int global_idx",
    .primary   = dual_index,
    .secondary = {}};

  static constexpr FragmentSpec row_equal{
    .entry_name  = "row_equal",
    .return_type = "unsigned int",
    .parameters =
      "ColumnLayout const* lhs_cols,\n"
      "                                     void const* shared_base,\n"
      "                                     unsigned int lhs_local_idx,\n"
      "                                     unsigned int lhs_global_idx,\n"
      "                                     ColumnLayout const* rhs_cols,\n"
      "                                     unsigned int rhs_global_idx",
    .primary   = {"lhs_cols", "shared_base", "lhs_local_idx", "lhs_global_idx"},
    .secondary = {"rhs_cols", nullptr, nullptr, "rhs_global_idx"}};

  static constexpr FragmentSpec groupby_aggregate_update{
    .entry_name  = "aggregate_update",
    .return_type = "void",
    .parameters =
      "void* state,\n"
      "                                            ColumnLayout const* cols,\n"
      "                                            void const* shared_base,\n"
      "                                            unsigned int local_idx,\n"
      "                                            unsigned int global_idx",
    .primary   = dual_index,
    .secondary = {}};

  static constexpr FragmentSpec reduce_aggregate_update{
    .entry_name  = "aggregate_update",
    .return_type = "void",
    .parameters =
      "ColumnLayout const* cols,\n"
      "                                            void const* shared_base,\n"
      "                                            unsigned int local_idx,\n"
      "                                            unsigned int global_idx,\n"
      "                                            void* aggregate",
    .primary   = dual_index,
    .secondary = {}};

  static constexpr FragmentSpec groupby_aggregate_extract{
    .entry_name  = "aggregate_extract",
    .return_type = "void",
    .parameters =
      "ColumnLayout const* input_cols,\n"
      "                                             unsigned int input_global_idx,\n"
      "                                             void const* state,\n"
      "                                             void* const* output_cols,\n"
      "                                             unsigned int output_row_idx,\n"
      "                                             unsigned short chunk_idx",
    // Extract runs after the staged tile is gone, so its reads are global only.
    .primary   = {"input_cols", nullptr, nullptr, "input_global_idx"},
    .secondary = {},
    .output    = {"output_cols", "output_row_idx"}};

  static constexpr FragmentSpec row_unpack{
    .entry_name  = "row_unpack",
    .return_type = "void",
    .parameters =
      "unsigned long long packed_key,\n"
      "                                             void* const* output_cols,\n"
      "                                             unsigned int output_row_idx",
    .primary   = {},
    .secondary = {},
    .output    = {"output_cols", "output_row_idx"}};

  static constexpr FragmentSpec join_row_predicate{
    .entry_name  = "row_predicate",
    .return_type = "unsigned int",
    .parameters =
      "ColumnLayout const* probe_cols,\n"
      "                                         void const* probe_shared,\n"
      "                                         unsigned int probe_local_idx,\n"
      "                                         unsigned int probe_global_idx,\n"
      "                                         ColumnLayout const* build_cols,\n"
      "                                         unsigned int build_row_idx",
    .primary   = {"probe_cols", "probe_shared", "probe_local_idx", "probe_global_idx"},
    .secondary = {"build_cols", nullptr, nullptr, "build_row_idx"}};

  static constexpr FragmentSpec rle_probe_residual{
    .entry_name  = "rle_probe_residual",
    .return_type = "bool",
    .parameters =
      "ColumnLayout const* build_cols,\n"
      "                                              unsigned int build_row,\n"
      "                                              ColumnLayout const* probe_cols,\n"
      "                                              unsigned int probe_row,\n"
      "                                              long long probe_key",
    .primary   = {"probe_cols", nullptr, nullptr, "probe_row"},
    .secondary = {"build_cols", nullptr, nullptr, "build_row"}};

  switch (kind) {
    case FragmentKind::filter_predicate: return filter_predicate;
    case FragmentKind::row_hash: return row_hash;
    case FragmentKind::row_pack: return row_pack;
    case FragmentKind::row_equal: return row_equal;
    case FragmentKind::groupby_aggregate_update: return groupby_aggregate_update;
    case FragmentKind::reduce_aggregate_update: return reduce_aggregate_update;
    case FragmentKind::groupby_aggregate_extract: return groupby_aggregate_extract;
    case FragmentKind::row_unpack: return row_unpack;
    case FragmentKind::join_row_predicate: return join_row_predicate;
    case FragmentKind::rle_probe_residual: return rle_probe_residual;
  }
  throw LogicError{"fragment_spec: unknown FragmentKind"};
}

SideContext const& side_context(FragmentKind kind, FragmentSide side)
{
  FragmentSpec const& spec = fragment_spec(kind);
  return side == FragmentSide::primary ? spec.primary : spec.secondary;
}

/// The CUDA type a column's fixed-width value is read as. STRING reads its 8-byte StringView word.
char const* cuda_value_type(DataType type)
{
  switch (type.type_id()) {
    case DataType::BOOL: return "unsigned char";
    case DataType::INT32:
    case DataType::DATE: return "int";
    case DataType::INT64:
    case DataType::DECIMAL64: return "long long";
    case DataType::FLOAT32: return "float";
    case DataType::FLOAT64: return "double";
    case DataType::STRING: return "unsigned long long";
  }
  throw NotImplementedError{"FragmentBuilder: unsupported column type"};
}

/// Emits the expression reading the element `slot_access` addresses at `context`'s current row.
std::string emit_slot_expr(SlotAccess const& slot_access,
                           SideContext const& context,
                           std::string const& value_type)
{
  std::string base;
  std::string row;
  if (slot_access.preloaded) {
    base = std::format("preload_slot_ptr({}, {}, {}u)",
                       context.cols_param,
                       context.shared_param,
                       slot_access.slot_idx);
    row  = context.local_idx;
  } else {
    base = std::format("slot_ptr({}, {}u)", context.cols_param, slot_access.slot_idx);
    row  = context.global_idx;
  }

  if (slot_access.codec == CodecKind::plain) {
    return std::format("static_cast<{} const*>({})[{}]", value_type, base, row);
  }

  // FOR and LINEAR decoders support only 32-bit and 64-bit values.
  DBCOMPILER_EXPECTS(value_type == "int" || value_type == "long long",
                     "FragmentBuilder: FOR and LINEAR decode supports only 32-bit and 64-bit "
                     "element types",
                     NotImplementedError);
  bool const is_32_bit = value_type == "int";
  if (slot_access.codec == CodecKind::for_bitpack) {
    char const* decoder = is_32_bit ? "decode_for_bitpack_slot_i32" : "decode_for_bitpack_slot_i64";
    return std::format(
      "{}({}, {}, {}u, {})", decoder, context.cols_param, base, slot_access.slot_idx, row);
  }

  if (slot_access.codec == CodecKind::linear) {
    char const* decoder = is_32_bit ? "decode_linear_slot_i32" : "decode_linear_slot_i64";
    // `base` and `row` locate the residual in either the complete global payload or the staged
    // slice. The line is always evaluated at the column's global row.
    return std::format("{}({}, {}, {}u, {}, {})",
                       decoder,
                       context.cols_param,
                       base,
                       slot_access.slot_idx,
                       row,
                       context.global_idx);
  }

  throw NotImplementedError{"FragmentBuilder: unsupported slot codec"};
}

}  // namespace

FragmentBuilder::FragmentBuilder(FragmentKind kind)
  : kind_{kind}, entry_name_{fragment_spec(kind).entry_name}
{
}

FragmentBuilder& FragmentBuilder::set_entry_name(std::string entry_name)
{
  DBCOMPILER_EXPECTS(!entry_name.empty(), "FragmentBuilder: entry name must not be empty");
  entry_name_ = std::move(entry_name);
  return *this;
}

FragmentBuilder& FragmentBuilder::set_columns(FragmentSide side,
                                              std::vector<ColumnDescriptor> descriptors,
                                              std::vector<SizeType> preload_columns)
{
  SideContext const& context = side_context(kind_, side);
  DBCOMPILER_EXPECTS(context.cols_param != nullptr,
                     "FragmentBuilder: this fragment kind has no such input side");
  DBCOMPILER_EXPECTS(side == FragmentSide::primary || preload_columns.empty(),
                     "FragmentBuilder: only the primary input side can preload columns");
  DBCOMPILER_EXPECTS(preload_columns.empty() || context.shared_param != nullptr,
                     "FragmentBuilder: this input side has no shared-memory base in scope, so its "
                     "columns cannot be staged");

  validate_column_descriptors(descriptors, preload_columns);
  // A stream reachable only from its start has no generated read to emit, so it is not a shape a
  // kernel can be built around at all. Refused over every column rather than only the ones a
  // binding goes on to read, so the mistake surfaces where the shape is declared, and the refusal
  // names the way out because the fix is a pipeline change and not a fragment change.
  for (ColumnDescriptor const& descriptor : descriptors) {
    DBCOMPILER_EXPECTS(descriptor.value_spec->kind() != CodecKind::delta_bitpack &&
                         descriptor.pos_list_spec->kind() != CodecKind::delta_bitpack,
                       "FragmentBuilder: generated code cannot read a delta-bitpacked stream at a "
                       "row; restore the column with a MaterializeOperator before this fragment "
                       "and describe it as what that leaves behind",
                       NotImplementedError);
  }
  SideColumns& columns = sides_[static_cast<std::size_t>(side)];
  // Slot assignment spans the whole side, so it is fixed here rather than per read. It is also
  // what makes a descriptor list a contract: getting one column's shape wrong shifts every later
  // column's slots, not just its own.
  columns.slots           = make_slot_map(descriptors);
  columns.descriptors     = std::move(descriptors);
  columns.preload_columns = std::move(preload_columns);
  return *this;
}

FragmentBuilder& FragmentBuilder::set_output_columns(std::vector<ColumnDescriptor> descriptors)
{
  DBCOMPILER_EXPECTS(fragment_spec(kind_).output.cols_param != nullptr,
                     "FragmentBuilder: this fragment kind writes no output table");
  validate_column_descriptors(descriptors, /*preload_columns=*/{});
  // An output table is plain by construction, and `Table::mutable_column_layout` refuses to build a
  // descriptor for one that is not. Refuse the same shapes here rather than assigning slots for a
  // table that cannot exist.
  for (ColumnDescriptor const& descriptor : descriptors) {
    DBCOMPILER_EXPECTS(!descriptor.has_pos_list,
                       "FragmentBuilder: an output column must not indirect through a position "
                       "list");
    DBCOMPILER_EXPECTS(descriptor.value_spec->is_plain(),
                       "FragmentBuilder: writing a compressed output column is not supported",
                       NotImplementedError);
  }
  // Assignment spans the whole output table, so it is fixed here rather than per write: getting one
  // column's shape wrong shifts every later column's slots, not just its own.
  output_.slots       = make_slot_map(descriptors);
  output_.descriptors = std::move(descriptors);
  return *this;
}

std::string FragmentBuilder::output_expression(SizeType column_idx) const
{
  OutputContext const& context = fragment_spec(kind_).output;
  DBCOMPILER_EXPECTS(context.cols_param != nullptr,
                     "FragmentBuilder: this fragment kind writes no output table");
  DBCOMPILER_EXPECTS(column_idx < output_.descriptors.size(),
                     "FragmentBuilder: output column index has no descriptor");

  ColumnDescriptor const& descriptor = output_.descriptors[column_idx];
  // An output column is written as its own storage type. A STRING column's word is written here;
  // its varlen bytes are filled by a later pass, so there is no varlen write form.
  std::string const value_type = cuda_value_type(descriptor.type);
  return std::format("static_cast<{}*>({}[{}u])[{}]",
                     value_type,
                     context.cols_param,
                     output_.slots.columns[column_idx].data,
                     context.row_idx);
}

FragmentBuilder& FragmentBuilder::bind(std::string name, SizeType column_idx, FragmentSide side)
{
  DBCOMPILER_EXPECTS(!name.empty(), "FragmentBuilder: binding name must not be empty");
  bool const duplicate =
    std::any_of(bindings_.begin(), bindings_.end(), [&name](Binding const& binding) {
      return binding.name == name;
    });
  DBCOMPILER_EXPECTS(!duplicate, "FragmentBuilder: binding name is already used");
  bindings_.push_back(Binding{.name = std::move(name), .column_idx = column_idx, .side = side});
  return *this;
}

FragmentBuilder& FragmentBuilder::add_include(std::string header_path)
{
  includes_.push_back(std::move(header_path));
  return *this;
}

FragmentBuilder& FragmentBuilder::add_preamble(std::string declarations)
{
  preamble_.push_back(std::move(declarations));
  return *this;
}

FragmentBuilder& FragmentBuilder::set_body(std::string body)
{
  body_     = std::move(body);
  body_set_ = true;
  return *this;
}

FragmentBuilder::SideColumns const& FragmentBuilder::side_columns(FragmentSide side) const
{ return sides_[static_cast<std::size_t>(side)]; }

AccessPlan FragmentBuilder::plan_for(SizeType column_idx, FragmentSide side) const
{
  SideColumns const& columns = side_columns(side);
  DBCOMPILER_EXPECTS(column_idx < columns.descriptors.size(),
                     "FragmentBuilder: column index has no descriptor on its input side");
  bool const preloaded =
    std::find(columns.preload_columns.begin(), columns.preload_columns.end(), column_idx) !=
    columns.preload_columns.end();
  // Routing failures name a codec but not which column carries it, and by here we are deep inside
  // a body build with nothing else in the message to locate it. Add the column and side.
  std::string const context = std::format("FragmentBuilder: reading column {} of the {} side: ",
                                          column_idx,
                                          side == FragmentSide::primary ? "primary" : "secondary");
  // Every binding form emits the value alone. A nullable column's value is a sentinel wherever the
  // mask says NULL, so a fragment reading one without its validity would silently compare, hash, or
  // aggregate the sentinel as if it were data. No binding form can express (value, validity) yet,
  // so refuse rather than emit something quietly wrong. `DualIndexAccess::emit_column_data` refuses
  // the same case, which keeps the two backends over this shared routing core in agreement.
  if (columns.descriptors[column_idx].type.nullable()) {
    throw NotImplementedError{context +
                              "reading a nullable column is not supported; the emitted local would "
                              "hold the NULL sentinel with nothing to test it against"};
  }
  try {
    return resolve_access(
      columns.descriptors[column_idx], columns.slots.columns[column_idx], preloaded);
  } catch (NotImplementedError const& error) {
    throw NotImplementedError{context + error.what()};
  } catch (LogicError const& error) {
    throw LogicError{context + error.what()};
  }
}

std::string FragmentBuilder::value_expression(SizeType column_idx, FragmentSide side) const
{
  SideContext const& context         = side_context(kind_, side);
  AccessPlan const plan              = plan_for(column_idx, side);
  ColumnDescriptor const& descriptor = side_columns(side).descriptors[column_idx];
  std::string const value_type       = cuda_value_type(descriptor.type);

  if (plan.route == AccessRoute::direct) {
    return emit_slot_expr(plan.row_slot, context, value_type);
  }
  // Position-list entries are unsigned; the FOR decoder yields a signed 32-bit value.
  std::string const index_expr =
    plan.row_slot.codec == CodecKind::plain
      ? emit_slot_expr(plan.row_slot, context, "unsigned int")
      : std::format("static_cast<unsigned int>({})", emit_slot_expr(plan.row_slot, context, "int"));
  return std::format("static_cast<{} const*>(slot_ptr({}, {}u))[{}]",
                     value_type,
                     context.cols_param,
                     plan.data_slot,
                     index_expr);
}

std::string FragmentBuilder::varlen_expression(SizeType column_idx, FragmentSide side) const
{
  SideContext const& context = side_context(kind_, side);
  AccessPlan const plan      = plan_for(column_idx, side);
  DBCOMPILER_EXPECTS(side_columns(side).descriptors[column_idx].type.type_id() == DataType::STRING,
                     "FragmentBuilder: varlen base requested for a non-STRING column");
  return std::format(
    "static_cast<char const*>(slot_ptr({}, {}u))", context.cols_param, plan.varlen_slot);
}

std::string FragmentBuilder::emit_binding(Binding const& binding) const
{ return declare(binding.name, binding.column_idx, binding.side); }

std::string FragmentBuilder::declare(std::string const& name,
                                     SizeType column_idx,
                                     FragmentSide side) const
{
  SideContext const& context         = side_context(kind_, side);
  AccessPlan const plan              = plan_for(column_idx, side);
  ColumnDescriptor const& descriptor = side_columns(side).descriptors[column_idx];
  std::string const value_type       = cuda_value_type(descriptor.type);

  std::string declarations;
  if (plan.route == AccessRoute::gather_pos_list) {
    // Position-list entries are unsigned; the FOR decoder yields a signed 32-bit value.
    std::string const index_expr = plan.row_slot.codec == CodecKind::plain
                                     ? emit_slot_expr(plan.row_slot, context, "unsigned int")
                                     : std::format("static_cast<unsigned int>({})",
                                                   emit_slot_expr(plan.row_slot, context, "int"));
    declarations += std::format("  unsigned int const {}_index = {};\n", name, index_expr);
    declarations +=
      std::format("  {} const {} = static_cast<{} const*>(slot_ptr({}, {}u))[{}_index];\n",
                  value_type,
                  name,
                  value_type,
                  context.cols_param,
                  plan.data_slot,
                  name);
  } else {
    declarations += std::format("  {} const {} = {};\n",
                                value_type,
                                name,
                                emit_slot_expr(plan.row_slot, context, value_type));
  }

  if (descriptor.type.type_id() == DataType::STRING) {
    // The varlen base the string helpers resolve long strings through.
    declarations +=
      std::format("  char const* const {}_chars = static_cast<char const*>(slot_ptr({}, {}u));\n",
                  name,
                  context.cols_param,
                  plan.varlen_slot);
  }
  return declarations;
}

std::string FragmentBuilder::render_source() const
{
  DBCOMPILER_EXPECTS(body_set_, "FragmentBuilder: fragment body was never set");

  // The table accessors are always needed; the codec and string helpers follow from the columns
  // themselves, so a fragment never has to declare what its own column reads imply. This covers
  // every column of every side, not just the bound ones, because a body may read a column through
  // `value_expression` instead of binding it.
  std::vector<std::string> includes{"<dbcompiler/nvrtc/table.cuh>"};
  bool any_bitpacked = false;
  bool any_linear    = false;
  bool any_string    = false;
  for (SideColumns const& columns : sides_) {
    for (ColumnDescriptor const& descriptor : columns.descriptors) {
      for (CodecKind const kind :
           {descriptor.value_spec->kind(), descriptor.pos_list_spec->kind()}) {
        any_bitpacked = any_bitpacked || kind == CodecKind::for_bitpack;
        any_linear    = any_linear || kind == CodecKind::linear;
      }
      any_string = any_string || descriptor.type.type_id() == DataType::STRING;
    }
  }
  if (any_bitpacked) { includes.emplace_back("<dbcompiler/compression/for_bitpack_device.cuh>"); }
  if (any_linear) { includes.emplace_back("<dbcompiler/compression/linear_device.cuh>"); }
  if (any_string) { includes.emplace_back("<dbcompiler/nvrtc/string_view.cuh>"); }
  for (std::string const& header_path : includes_) {
    includes.push_back(header_path);
  }
  std::sort(includes.begin(), includes.end());
  includes.erase(std::unique(includes.begin(), includes.end()), includes.end());

  std::string source = "\n";
  for (std::string const& header_path : includes) {
    source += std::format("#include {}\n", header_path);
  }
  source += "\nusing namespace dbcompiler;\n";
  for (std::string const& declarations : preamble_) {
    source += std::format("\n{}\n", declarations);
  }

  FragmentSpec const& spec = fragment_spec(kind_);
  source += std::format(
    "\nextern \"C\" __device__ {} {}({}) {{\n", spec.return_type, entry_name_, spec.parameters);
  for (Binding const& binding : bindings_) {
    source += emit_binding(binding);
  }
  source += body_;
  if (!body_.empty() && body_.back() != '\n') { source += "\n"; }
  source += "}\n";
  return source;
}

NvrtcSource FragmentBuilder::render(std::string program_name) const
{
  // Only the primary side can have preload columns, so its set is the fragment's complete record.
  return NvrtcSource{
    render_source(), std::move(program_name), side_columns(FragmentSide::primary).preload_columns};
}

}  // namespace dbcompiler
