/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <dbcompiler/error.hpp>
#include <dbcompiler/llvm/column_access.hpp>
#include <dbcompiler/llvm/filter.hpp>
#include <dbcompiler/llvm/groupby.hpp>
#include <dbcompiler/llvm/join.hpp>
#include <dbcompiler/llvm/project.hpp>
#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/plan/column_descriptor.hpp>
#include <dbcompiler/plan/expression.hpp>

#include <gtest/gtest.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/InlineAsm.h>
#include <llvm/IR/InstrTypes.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/Casting.h>
#include <llvm/Support/Error.h>
#include <llvm/Support/MemoryBufferRef.h>
#include <llvm/Support/raw_ostream.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace {

/// Parses a libNVVM bitcode buffer back into a Module so tests can inspect the emitted IR.
/// The groupby emitter's llvm::Module builders are internal to groupby.cpp; tests drive the public
/// bitcode API (emit_filter_bitcode) and re-parse the result.
std::unique_ptr<llvm::Module> parse_bitcode(std::vector<char> const& bitcode,
                                            llvm::LLVMContext& context)
{
  llvm::MemoryBufferRef buffer{llvm::StringRef{bitcode.data(), bitcode.size()}, "emitted"};
  return llvm::cantFail(llvm::parseBitcodeFile(buffer, context));
}

llvm::BasicBlock const* find_block(llvm::Function const& function, llvm::StringRef block_name)
{
  for (llvm::BasicBlock const& block : function) {
    if (block.getName() == block_name) { return &block; }
  }
  return nullptr;
}

std::size_t count_load_instructions(llvm::BasicBlock const& block)
{
  std::size_t load_count = 0;
  for (llvm::Instruction const& instruction : block) {
    if (llvm::isa<llvm::LoadInst>(instruction)) { ++load_count; }
  }
  return load_count;
}

std::size_t count_boolean_and_instructions(llvm::Function const& function)
{
  std::size_t and_count = 0;
  for (llvm::BasicBlock const& block : function) {
    for (llvm::Instruction const& instruction : block) {
      if (instruction.getOpcode() == llvm::Instruction::And &&
          instruction.getType()->isIntegerTy(1)) {
        ++and_count;
      }
    }
  }
  return and_count;
}

/// All-dense (global, uncompressed, no position list) descriptors covering any column index the
/// test predicates reference. Fixed-width and non-nullable, so each column costs exactly one slot
/// and a column's index is also its slot -- what the predicates below assume when they name a
/// column.
std::vector<dbcompiler::ColumnDescriptor> dense_column_descriptors()
{
  return std::vector<dbcompiler::ColumnDescriptor>(
    8, dbcompiler::ColumnDescriptor{.type = dbcompiler::DataType{dbcompiler::DataType::INT64}});
}

/// The same all-dense descriptors over nullable columns, so a column owns a validity slot next to
/// its data slot. A predicate that reads validity has to be lowered against this schema: the slot
/// exists only when the table column is nullable, and without it there is no mask to test.
std::vector<dbcompiler::ColumnDescriptor> nullable_column_descriptors()
{
  return std::vector<dbcompiler::ColumnDescriptor>(
    8,
    dbcompiler::ColumnDescriptor{
      .type = dbcompiler::DataType{dbcompiler::DataType::INT64, /*nullable=*/true}});
}

std::vector<dbcompiler::ColumnDescriptor> string_column_descriptors()
{
  return {dbcompiler::ColumnDescriptor{.type = dbcompiler::DataType{dbcompiler::DataType::STRING}}};
}

std::vector<dbcompiler::ColumnDescriptor> int32_string_column_descriptors()
{
  return {dbcompiler::ColumnDescriptor{.type = dbcompiler::DataType{dbcompiler::DataType::INT32}},
          dbcompiler::ColumnDescriptor{.type = dbcompiler::DataType{dbcompiler::DataType::STRING}}};
}

std::vector<dbcompiler::ColumnDescriptor> date_column_descriptors()
{ return {dbcompiler::ColumnDescriptor{.type = dbcompiler::DataType{dbcompiler::DataType::DATE}}}; }

/// Exercises DualIndexAccess's varlen-plan validation in a minimal function. Tests that expect an
/// exception never serialize the unfinished module.
void emit_varlen_slot_access_for_test(
  dbcompiler::ColumnRefExpression const& column_ref,
  std::vector<std::optional<dbcompiler::AccessPlan>> const& access_info)
{
  llvm::LLVMContext context;
  llvm::Module module{"varlen_access_test", context};
  auto* void_ty = llvm::Type::getVoidTy(context);
  auto* func_ty = llvm::FunctionType::get(void_ty, /*isVarArg=*/false);
  auto* func =
    llvm::Function::Create(func_ty, llvm::Function::ExternalLinkage, "varlen_access_test", module);
  auto* entry = llvm::BasicBlock::Create(context, "entry", func);
  llvm::IRBuilder<> builder{entry};

  auto* ptr_ty   = llvm::PointerType::get(context, /*AddrSpace=*/0);
  auto* i32_ty   = llvm::Type::getInt32Ty(context);
  auto* null_ptr = llvm::ConstantPointerNull::get(ptr_ty);
  auto* zero     = llvm::ConstantInt::get(i32_ty, 0);
  dbcompiler::DualIndexAccess access{null_ptr, null_ptr, zero, zero, access_info};
  llvm::Value* varlen_slot_ptr = access.emit_column_varlen_slot_ptr(builder, column_ref);
  static_cast<void>(varlen_slot_ptr);
  builder.CreateRetVoid();
}

/// Emits the predicate IR for `root` and returns it as text.
std::string emit_text(
  dbcompiler::Expression const& root,
  std::vector<dbcompiler::ColumnDescriptor> const& input_columns = dense_column_descriptors())
{
  llvm::LLVMContext context;
  auto module =
    parse_bitcode(dbcompiler::emit_filter_bitcode(root, input_columns).bitcode, context);
  std::string text;
  llvm::raw_string_ostream stream{text};
  module->print(stream, /*AAW=*/nullptr);
  return text;
}

/// Emits and runs llvm::verifyModule. Returns true when the module is well-formed.
/// LLVM's verifyModule has the unusual convention of returning true on FAILURE.
bool emit_and_verify(
  dbcompiler::Expression const& root,
  std::vector<dbcompiler::ColumnDescriptor> const& input_columns = dense_column_descriptors())
{
  llvm::LLVMContext context;
  auto module =
    parse_bitcode(dbcompiler::emit_filter_bitcode(root, input_columns).bitcode, context);
  return !llvm::verifyModule(*module, &llvm::errs());
}

dbcompiler::BinaryExpression make_true_predicate()
{
  auto left  = std::make_shared<dbcompiler::LiteralExpression>(1);
  auto right = std::make_shared<dbcompiler::LiteralExpression>(1);
  return dbcompiler::BinaryExpression{dbcompiler::BinaryOperator::EQUAL, left, right};
}

TEST(LlvmEmitterTest, ProjectStoresMultipleFixedWidthExpressions)
{
  using namespace dbcompiler;

  DataType const int32_type{DataType::INT32};
  auto left    = std::make_shared<ColumnRefExpression>(0u, int32_type);
  auto right   = std::make_shared<ColumnRefExpression>(1u, int32_type);
  auto sum     = std::make_shared<BinaryExpression>(BinaryOperator::ADD, left, right);
  auto greater = std::make_shared<BinaryExpression>(BinaryOperator::GREATER, left, right);
  std::vector<ColumnDescriptor> const input_columns(2, ColumnDescriptor{.type = int32_type});

  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module =
    parse_bitcode(emit_project_bitcode({sum, greater}, input_columns).bitcode, context);
  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
  llvm::Function const* function = module->getFunction("project_row");
  ASSERT_NE(function, nullptr);

  std::size_t input_value_loads = 0;
  std::size_t store_count       = 0;
  bool found_bool_extension     = false;
  for (llvm::BasicBlock const& block : *function) {
    for (llvm::Instruction const& instruction : block) {
      if (llvm::isa<llvm::LoadInst>(instruction) && instruction.getType()->isIntegerTy(32)) {
        ++input_value_loads;
      }
      if (llvm::isa<llvm::StoreInst>(instruction)) { ++store_count; }
      if (llvm::ZExtInst const* extension = llvm::dyn_cast<llvm::ZExtInst>(&instruction)) {
        found_bool_extension = found_bool_extension || (extension->getSrcTy()->isIntegerTy(1) &&
                                                        extension->getDestTy()->isIntegerTy(8));
      }
    }
  }
  EXPECT_EQ(input_value_loads, 2u);  // Both projections read the same two input columns.
  EXPECT_EQ(store_count, 2u);
  EXPECT_TRUE(found_bool_extension);
}

TEST(LlvmEmitterTest, RewindingBuilderDefinesColumnValueBeforeUse)
{
  using namespace dbcompiler;
  llvm::LLVMContext context;
  llvm::Module module{"rewind", context};
  llvm::IRBuilder<> builder{context};
  llvm::FunctionType* function_type =
    llvm::FunctionType::get(builder.getInt32Ty(), {builder.getPtrTy()}, false);
  llvm::Function* function =
    llvm::Function::Create(function_type, llvm::Function::ExternalLinkage, "read_row", module);
  llvm::BasicBlock* entry = llvm::BasicBlock::Create(context, "entry", function);
  builder.SetInsertPoint(entry);

  DataType const type{DataType::INT32};
  ColumnRefExpression const column{0u, type};
  DualIndexAccess const access{function->getArg(0),
                               llvm::ConstantPointerNull::get(builder.getPtrTy()),
                               builder.getInt32(0),
                               builder.getInt32(0),
                               make_access_plans({ColumnDescriptor{type}}, {})};
  llvm::Value* later_value = access.emit_column_data(builder, column);
  builder.SetInsertPoint(entry, entry->begin());
  llvm::Value* earlier_value = access.emit_column_data(builder, column);
  llvm::Value* incremented   = builder.CreateAdd(earlier_value, builder.getInt32(1));
  builder.SetInsertPoint(entry);
  builder.CreateRet(builder.CreateAdd(incremented, later_value));

  EXPECT_NE(earlier_value, later_value);
  EXPECT_FALSE(llvm::verifyModule(module, &llvm::errs()));
}

dbcompiler::AggregationNode::Aggregate make_sum(dbcompiler::SizeType column_idx, int32_t scale)
{
  using namespace dbcompiler;
  return AggregationNode::Aggregate{
    std::make_shared<ColumnRefExpression>(column_idx, DataType{DataType::DECIMAL64, scale}),
    AggregationNode::AggregateFunction::SUM};
}

dbcompiler::AggregationNode::Aggregate make_avg(dbcompiler::SizeType column_idx, int32_t scale)
{
  using namespace dbcompiler;
  return AggregationNode::Aggregate{
    std::make_shared<ColumnRefExpression>(column_idx, DataType{DataType::DECIMAL64, scale}),
    AggregationNode::AggregateFunction::AVG};
}

dbcompiler::AggregationNode::Aggregate make_count_star()
{
  return dbcompiler::AggregationNode::Aggregate{
    nullptr, dbcompiler::AggregationNode::AggregateFunction::COUNT};
}

void expect_decimal(dbcompiler::DataType type, int32_t expected_scale)
{
  EXPECT_EQ(type.type_id(), dbcompiler::DataType::DECIMAL64);
  EXPECT_EQ(type.scale(), expected_scale);
}

namespace {
// Two string keys + a SUM/AVG/COUNT mix: partials = {sum(c2), sum(c3), count, sum(c4)} = 4;
// outputs = {sum, sum, avg, avg, count} = 5; AVGs = 2.
// The scan schema the local phase reads: two STRING keys (each owning a varlen slot too) followed
// by DECIMAL64(2) measures.
std::vector<dbcompiler::ColumnDescriptor> extract_input_columns()
{
  using namespace dbcompiler;
  auto const decimal2 = DataType{DataType::DECIMAL64, /*scale=*/2};
  return {ColumnDescriptor{.type = DataType{DataType::STRING}},
          ColumnDescriptor{.type = DataType{DataType::STRING}},
          ColumnDescriptor{.type = decimal2},
          ColumnDescriptor{.type = decimal2},
          ColumnDescriptor{.type = decimal2}};
}
// The local output the global phase reads: the two STRING keys followed by the four partials.
std::vector<dbcompiler::ColumnDescriptor> extract_partial_columns()
{
  using namespace dbcompiler;
  auto const decimal2 = DataType{DataType::DECIMAL64, /*scale=*/2};
  return {ColumnDescriptor{.type = DataType{DataType::STRING}},
          ColumnDescriptor{.type = DataType{DataType::STRING}},
          ColumnDescriptor{.type = decimal2},
          ColumnDescriptor{.type = decimal2},
          ColumnDescriptor{.type = DataType{DataType::INT64}},
          ColumnDescriptor{.type = decimal2}};
}
std::vector<std::shared_ptr<dbcompiler::Expression const>> extract_keys()
{
  using namespace dbcompiler;
  return {std::make_shared<ColumnRefExpression>(0u, DataType{DataType::STRING}),
          std::make_shared<ColumnRefExpression>(1u, DataType{DataType::STRING})};
}
std::vector<dbcompiler::AggregationNode::Aggregate> extract_aggregates()
{ return {make_sum(2, 2), make_sum(3, 2), make_avg(2, 2), make_avg(4, 2), make_count_star()}; }
}  // namespace

// ===== Groupby assembly metadata =====

TEST(LlvmEmitterTest, LocalGroupbyReusesDecodedColumnsAcrossSumPartials)
{
  using namespace dbcompiler;
  using Function = AggregationNode::AggregateFunction;
  DataType const type{DataType::INT64};
  auto key    = std::make_shared<ColumnRefExpression>(0u, type);
  auto first  = std::make_shared<ColumnRefExpression>(1u, type);
  auto second = std::make_shared<ColumnRefExpression>(2u, type);
  // Independent AST nodes for the same two logical inputs to the third SUM.
  auto sum = std::make_shared<BinaryExpression>(BinaryOperator::ADD,
                                                std::make_shared<ColumnRefExpression>(1u, type),
                                                std::make_shared<ColumnRefExpression>(2u, type));
  ColumnDescriptor const packed{.type = type, .value_spec = for_bitpack_spec()};
  auto bitcode =
    emit_local_groupby(nullptr,
                       {key},
                       {{first, Function::SUM}, {second, Function::SUM}, {sum, Function::SUM}},
                       {ColumnDescriptor{.type = type}, packed, packed},
                       {},
                       {1u, 2u});
  llvm::LLVMContext context;
  auto module = parse_bitcode(bitcode.update_source.bitcode, context);
  ASSERT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
  auto const* update = module->getFunction("aggregate_update");
  ASSERT_NE(update, nullptr);
  std::vector<llvm::Value const*> contributions;
  for (llvm::BasicBlock const& block : *update) {
    for (llvm::Instruction const& instruction : block) {
      if (auto const* atomic = llvm::dyn_cast<llvm::AtomicRMWInst>(&instruction)) {
        contributions.push_back(atomic->getValOperand());
      }
    }
  }
  ASSERT_EQ(contributions.size(), 3u);
  EXPECT_NE(contributions[0], contributions[1]);
  auto const* addition = llvm::dyn_cast<llvm::BinaryOperator>(contributions[2]);
  ASSERT_NE(addition, nullptr);
  ASSERT_EQ(addition->getOpcode(), llvm::Instruction::Add);
  EXPECT_EQ(addition->getOperand(0), contributions[0]);
  EXPECT_EQ(addition->getOperand(1), contributions[1]);
}

TEST(LlvmEmitterTest, LocalGroupbyKeepsConditionalColumnReadInsideBranch)
{
  using namespace dbcompiler;
  using Function = AggregationNode::AggregateFunction;
  DataType const type{DataType::INT64};
  auto key       = std::make_shared<ColumnRefExpression>(0u, type);
  auto value     = std::make_shared<ColumnRefExpression>(1u, type);
  auto zero      = std::make_shared<LiteralExpression>(LiteralExpression::int64(0));
  auto condition = std::make_shared<BinaryExpression>(BinaryOperator::GREATER, key, zero);
  auto select    = std::make_shared<IfThenElseExpression>(condition, value, zero);
  // The first aggregate needs value only on its true branch. The second also needs it on
  // rows that took the false branch, where the first decode's result is unavailable.
  auto bitcode =
    emit_local_groupby(nullptr,
                       {key},
                       {{select, Function::SUM}, {value, Function::SUM}},
                       {ColumnDescriptor{.type = type},
                        ColumnDescriptor{.type = type, .value_spec = for_bitpack_spec()}},
                       {},
                       {});
  llvm::LLVMContext context;
  auto module = parse_bitcode(bitcode.update_source.bitcode, context);
  ASSERT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
  auto const* update = module->getFunction("aggregate_update");
  ASSERT_NE(update, nullptr);
  auto const* then_block = find_block(*update, "if_then");
  auto const* else_block = find_block(*update, "if_else");
  ASSERT_NE(then_block, nullptr);
  ASSERT_NE(else_block, nullptr);
  EXPECT_GT(count_load_instructions(*then_block), 0u);
  EXPECT_EQ(count_load_instructions(*else_block), 0u);
}

// Threads replace a 128-bit extremum with a single compare-and-swap, which needs a 16-byte aligned
// address. A 64-bit atomic here would mean the value is updated one word at a time, which cannot
// be made safe without a lock.
TEST(LlvmEmitterTest, WideExtremaUseAlignedCompareAndSwap)
{
  using namespace dbcompiler;
  using Function = AggregationNode::AggregateFunction;
  DataType const key_type{DataType::INT64};
  DataType const narrow_type{DataType::DECIMAL64, /*scale=*/2};
  auto key    = std::make_shared<ColumnRefExpression>(0u, key_type);
  auto amount = std::make_shared<CastExpression>(
    std::make_shared<ColumnRefExpression>(1u, narrow_type), DataType{DataType::DECIMAL128, 2});
  auto bitcode =
    emit_local_groupby(nullptr,
                       {key},
                       {{amount, Function::MIN}, {amount, Function::MAX}},
                       {ColumnDescriptor{.type = key_type}, ColumnDescriptor{.type = narrow_type}},
                       {},
                       {});
  // The operator learns from the bitcode that it must place every state on a 16-byte boundary.
  EXPECT_EQ(bitcode.state_alignment, 16u);
  EXPECT_EQ(bitcode.state_size % 16, 0u);

  llvm::LLVMContext context;
  auto module = parse_bitcode(bitcode.update_source.bitcode, context);
  ASSERT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
  auto const* update = module->getFunction("aggregate_update");
  ASSERT_NE(update, nullptr);

  int num_exchanges  = 0;
  int num_wide_reads = 0;
  for (llvm::BasicBlock const& block : *update) {
    for (llvm::Instruction const& instruction : block) {
      EXPECT_FALSE(llvm::isa<llvm::AtomicRMWInst>(instruction));
      // The value sits at a fixed offset of the state. Nothing inspects the address at run time.
      EXPECT_FALSE(llvm::isa<llvm::PtrToIntInst>(instruction));
      if (auto const* exchange = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&instruction)) {
        ++num_exchanges;
        EXPECT_TRUE(exchange->getNewValOperand()->getType()->isIntegerTy(128));
        EXPECT_EQ(exchange->getAlign().value(), 16u);
      }
      auto const* call = llvm::dyn_cast<llvm::CallInst>(&instruction);
      if (call != nullptr && call->isInlineAsm()) {
        auto const* read = llvm::cast<llvm::InlineAsm>(call->getCalledOperand());
        EXPECT_TRUE(llvm::StringRef{read->getAsmString()}.contains("ld.relaxed.gpu.b128"));
        ++num_wide_reads;
      }
    }
  }
  // One read and one compare-and-swap for the minimum, and the same for the maximum.
  EXPECT_EQ(num_exchanges, 2);
  EXPECT_EQ(num_wide_reads, 2);
}

// Threads read a shared 64-bit extremum before they write it. The atomic update writes the slot
// even when the stored value stays the same, so it must run only for a row that improves on the
// value read.
TEST(LlvmEmitterTest, NarrowExtremaReadBeforeTheyWrite)
{
  using namespace dbcompiler;
  using Function = AggregationNode::AggregateFunction;
  DataType const key_type{DataType::INT64};
  DataType const amount_type{DataType::DECIMAL64, /*scale=*/2};
  auto key    = std::make_shared<ColumnRefExpression>(0u, key_type);
  auto amount = std::make_shared<ColumnRefExpression>(1u, amount_type);
  auto bitcode =
    emit_local_groupby(nullptr,
                       {key},
                       {{amount, Function::MIN}, {amount, Function::MAX}},
                       {ColumnDescriptor{.type = key_type}, ColumnDescriptor{.type = amount_type}},
                       {},
                       {});

  llvm::LLVMContext context;
  auto module = parse_bitcode(bitcode.update_source.bitcode, context);
  ASSERT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
  auto const* update = module->getFunction("aggregate_update");
  ASSERT_NE(update, nullptr);

  int num_minimum_updates = 0;
  int num_maximum_updates = 0;
  for (llvm::BasicBlock const& block : *update) {
    for (llvm::Instruction const& instruction : block) {
      auto const* atomic = llvm::dyn_cast<llvm::AtomicRMWInst>(&instruction);
      if (atomic == nullptr) { continue; }
      bool const is_minimum = atomic->getOperation() == llvm::AtomicRMWInst::Min;
      if (is_minimum) {
        ++num_minimum_updates;
      } else {
        EXPECT_EQ(atomic->getOperation(), llvm::AtomicRMWInst::Max);
        ++num_maximum_updates;
      }
      // The only way into the update's block is a branch that compares the row's value with a
      // read of the same slot.
      auto const* guard_block = block.getSinglePredecessor();
      ASSERT_NE(guard_block, nullptr);
      auto const* branch = llvm::dyn_cast<llvm::BranchInst>(guard_block->getTerminator());
      ASSERT_NE(branch, nullptr);
      ASSERT_TRUE(branch->isConditional());
      EXPECT_EQ(branch->getSuccessor(0), &block);
      auto const* comparison = llvm::dyn_cast<llvm::ICmpInst>(branch->getCondition());
      ASSERT_NE(comparison, nullptr);
      EXPECT_EQ(comparison->getPredicate(),
                is_minimum ? llvm::CmpInst::ICMP_SLT : llvm::CmpInst::ICMP_SGT);
      EXPECT_EQ(comparison->getOperand(0), atomic->getValOperand());
      // Other threads update the slot with atomics at the same time, so an ordinary load would
      // race with them.
      auto const* read = llvm::dyn_cast<llvm::CallInst>(comparison->getOperand(1));
      ASSERT_NE(read, nullptr);
      ASSERT_TRUE(read->isInlineAsm());
      auto const* read_code = llvm::cast<llvm::InlineAsm>(read->getCalledOperand());
      EXPECT_TRUE(llvm::StringRef{read_code->getAsmString()}.contains("ld.relaxed.gpu.b64"));
      EXPECT_EQ(read->getArgOperand(0), atomic->getPointerOperand());
    }
  }
  EXPECT_EQ(num_minimum_updates, 1);
  EXPECT_EQ(num_maximum_updates, 1);
}

// Local assembly reports the operator metadata: state size, key mapping/types, partial columns,
// and a fused filter when a predicate is given.
TEST(LlvmEmitterTest, GroupbyLocalAssemblyMetadata)
{
  using namespace dbcompiler;
  auto predicate    = make_true_predicate();
  auto const result = emit_local_groupby(
    &predicate, extract_keys(), extract_aggregates(), extract_input_columns(), {}, {});

  EXPECT_TRUE(result.has_filter);
  EXPECT_FALSE(result.filter_source.bitcode.empty());
  EXPECT_FALSE(result.hasher_source.bitcode.empty());
  EXPECT_FALSE(result.comparator_source.bitcode.empty());
  EXPECT_FALSE(result.init_source.bitcode.empty());
  EXPECT_FALSE(result.update_source.bitcode.empty());
  EXPECT_FALSE(result.extract_source.bitcode.empty());
  EXPECT_EQ(result.state_size, static_cast<SizeType>(4 * sizeof(int64_t)));  // 4 partials
  EXPECT_EQ(result.key_input_column_indices, (std::vector<SizeType>{0u, 1u}));
  ASSERT_EQ(result.key_column_types.size(), 2u);
  EXPECT_EQ(result.key_column_types[0].type_id(), DataType::STRING);
  EXPECT_EQ(result.key_column_types[1].type_id(), DataType::STRING);

  // Partials = {sum(c2:dec2), sum(c3:dec2), count(i64), sum(c4:dec2)} in layout order.
  ASSERT_EQ(result.partial_column_types.size(), 4u);
  expect_decimal(result.partial_column_types[0], 2);
  expect_decimal(result.partial_column_types[1], 2);
  EXPECT_EQ(result.partial_column_types[2].type_id(), DataType::INT64);
  expect_decimal(result.partial_column_types[3], 2);

  // No predicate -> no fused filter.
  auto const unfiltered = emit_local_groupby(
    nullptr, extract_keys(), extract_aggregates(), extract_input_columns(), {}, {});
  EXPECT_FALSE(unfiltered.has_filter);
}

// Global assembly reports the final output columns (one per output aggregate) and key metadata.
TEST(LlvmEmitterTest, GroupbyGlobalAssemblyMetadata)
{
  using namespace dbcompiler;
  // The global input is the local output: 2 keys ++ 4 partials.
  auto const result = emit_global_groupby(extract_keys(),
                                          extract_aggregates(),
                                          extract_partial_columns(),
                                          {},
                                          GlobalGroupbyInputMode::merge_partials);

  EXPECT_FALSE(result.hasher_source.bitcode.empty());
  EXPECT_FALSE(result.comparator_source.bitcode.empty());
  EXPECT_FALSE(result.init_source.bitcode.empty());
  EXPECT_FALSE(result.update_source.bitcode.empty());
  EXPECT_FALSE(result.extract_source.bitcode.empty());
  EXPECT_EQ(result.state_size, static_cast<SizeType>(4 * sizeof(int64_t)));
  EXPECT_EQ(result.key_input_column_indices, (std::vector<SizeType>{0u, 1u}));

  // Finals = {sum(dec2), sum(dec2), avg(dec2), avg(dec2), count(i64)}.
  ASSERT_EQ(result.final_column_types.size(), 5u);
  expect_decimal(result.final_column_types[0], 2);
  expect_decimal(result.final_column_types[2], 2);  // avg keeps numerator scale
  EXPECT_EQ(result.final_column_types[4].type_id(), DataType::INT64);
}

TEST(LlvmEmitterTest, GroupbyIdentityHasherReturnsLowKeyBits)
{
  using namespace dbcompiler;
  DataType const int64_type{DataType::INT64};
  std::vector<std::shared_ptr<Expression const>> const keys{
    std::make_shared<ColumnRefExpression>(0u, int64_type)};
  std::vector<AggregationNode::Aggregate> const aggregates{make_count_star()};
  std::vector<ColumnDescriptor> const input_columns{{.type = int64_type}};

  GlobalGroupbyBitcode const bitcode = emit_global_groupby(keys,
                                                           aggregates,
                                                           input_columns,
                                                           {},
                                                           GlobalGroupbyInputMode::fold_rows,
                                                           AggregationNode::HashFunction::identity);
  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module = parse_bitcode(bitcode.hasher_source.bitcode, context);
  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
  llvm::Function const* hasher = module->getFunction("row_hash");
  ASSERT_NE(hasher, nullptr);
  llvm::ReturnInst const* return_instruction =
    llvm::dyn_cast<llvm::ReturnInst>(hasher->back().getTerminator());
  ASSERT_NE(return_instruction, nullptr);
  llvm::TruncInst const* identity_hash =
    llvm::dyn_cast<llvm::TruncInst>(return_instruction->getReturnValue());
  ASSERT_NE(identity_hash, nullptr);
  EXPECT_EQ(identity_hash->getName(), "identity_hash");
  EXPECT_TRUE(identity_hash->getSrcTy()->isIntegerTy(64));
  EXPECT_TRUE(identity_hash->getDestTy()->isIntegerTy(32));
}

TEST(LlvmEmitterTest, GroupbyIdentityHasherRejectsCompoundKeys)
{
  using namespace dbcompiler;
  DataType const int64_type{DataType::INT64};
  std::vector<std::shared_ptr<Expression const>> const keys{
    std::make_shared<ColumnRefExpression>(0u, int64_type),
    std::make_shared<ColumnRefExpression>(1u, int64_type)};
  std::vector<AggregationNode::Aggregate> const aggregates{make_count_star()};
  std::vector<ColumnDescriptor> const input_columns(2, ColumnDescriptor{.type = int64_type});

  EXPECT_THROW((void)emit_global_groupby(keys,
                                         aggregates,
                                         input_columns,
                                         {},
                                         GlobalGroupbyInputMode::fold_rows,
                                         AggregationNode::HashFunction::identity),
               NotImplementedError);
}

TEST(LlvmEmitterTest, GroupbyAssemblyRejectsEmptyKeys)
{
  using namespace dbcompiler;
  std::vector<std::shared_ptr<Expression const>> const keys;

  EXPECT_THROW(
    (void)emit_local_groupby(nullptr, keys, extract_aggregates(), extract_input_columns(), {}, {}),
    LogicError);
  EXPECT_THROW(
    (void)emit_global_groupby(
      keys, extract_aggregates(), extract_input_columns(), {}, GlobalGroupbyInputMode::fold_rows),
    LogicError);
}

TEST(LlvmEmitterTest, GroupbyCompoundKeysShortCircuitBeforeLoadingNextKey)
{
  using namespace dbcompiler;
  DataType const int64_type{DataType::INT64};
  std::vector<std::shared_ptr<Expression const>> keys{
    std::make_shared<ColumnRefExpression>(0u, int64_type),
    std::make_shared<ColumnRefExpression>(1u, int64_type)};
  std::vector<AggregationNode::Aggregate> aggregates{make_count_star()};
  std::vector<ColumnDescriptor> input_columns(2, ColumnDescriptor{.type = int64_type});

  LocalGroupbyBitcode const bitcode =
    emit_local_groupby(nullptr, keys, aggregates, input_columns, {}, {});
  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module = parse_bitcode(bitcode.comparator_source.bitcode, context);
  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
  llvm::Function const* comparator = module->getFunction("row_equal");
  ASSERT_NE(comparator, nullptr);
  EXPECT_TRUE(comparator->getReturnType()->isIntegerTy(32));
  llvm::BasicBlock const* entry    = &comparator->getEntryBlock();
  llvm::BasicBlock const* next_key = find_block(*comparator, "groupby_next_key");
  ASSERT_NE(next_key, nullptr);
  llvm::BranchInst const* first_key_branch =
    llvm::dyn_cast<llvm::BranchInst>(entry->getTerminator());
  ASSERT_NE(first_key_branch, nullptr);
  ASSERT_TRUE(first_key_branch->isConditional());
  EXPECT_EQ(first_key_branch->getSuccessor(0), next_key);
  EXPECT_EQ(first_key_branch->getSuccessor(1)->getName(), "groupby_no_match");
  EXPECT_EQ(count_load_instructions(*entry), 4u);
  EXPECT_EQ(count_load_instructions(*next_key), 4u);
  EXPECT_EQ(count_boolean_and_instructions(*comparator), 0u);
}

TEST(LlvmEmitterTest, LocalGroupbyEvaluatesDerivedFixedWidthKey)
{
  using namespace dbcompiler;
  auto date = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::DATE});
  auto year = std::make_shared<UnaryExpression>(UnaryOperator::YEAR, date);
  std::vector<std::shared_ptr<Expression const>> keys{year};
  std::vector<AggregationNode::Aggregate> aggregates{make_count_star()};
  std::vector<ColumnDescriptor> input_columns{{.type = DataType{DataType::DATE}}};

  LocalGroupbyBitcode const bitcode =
    emit_local_groupby(nullptr, keys, aggregates, input_columns, {}, {});
  EXPECT_EQ(bitcode.key_input_column_indices, (std::vector<SizeType>{no_key_input_column}));
  EXPECT_EQ(bitcode.key_column_types, (std::vector<DataType>{DataType{DataType::INT64}}));

  for (std::vector<char> const* fragment : {&bitcode.hasher_source.bitcode,
                                            &bitcode.comparator_source.bitcode,
                                            &bitcode.extract_source.bitcode}) {
    llvm::LLVMContext context;
    std::unique_ptr<llvm::Module> module = parse_bitcode(*fragment, context);
    EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
  }
}

class LlvmEmitterJoinTest : public testing::TestWithParam<dbcompiler::JoinProbeSide> {};

TEST_P(LlvmEmitterJoinTest, EqualityJoinDefinesPhysicalHashersAndPredicate)
{
  using namespace dbcompiler;
  std::vector<ColumnDescriptor> const left_columns{{.type = DataType{DataType::INT64}},
                                                   {.type = DataType{DataType::DATE}},
                                                   {.type = DataType{DataType::STRING}}};
  std::vector<ColumnDescriptor> const right_columns{{.type = DataType{DataType::INT64}},
                                                    {.type = DataType{DataType::DATE}},
                                                    {.type = DataType{DataType::DATE}}};
  std::vector<std::shared_ptr<Expression const>> const left_keys{
    std::make_shared<ColumnRefExpression>(0, DataType{DataType::INT64})};
  std::vector<std::shared_ptr<Expression const>> const right_keys{
    std::make_shared<ColumnRefExpression>(0, DataType{DataType::INT64})};
  std::shared_ptr<ColumnRefExpression> commit_date =
    std::make_shared<ColumnRefExpression>(1, DataType{DataType::DATE}, ExpressionInputSide::right);
  std::shared_ptr<ColumnRefExpression> receipt_date =
    std::make_shared<ColumnRefExpression>(2, DataType{DataType::DATE}, ExpressionInputSide::right);
  BinaryExpression const residual_predicate{BinaryOperator::LESS, commit_date, receipt_date};

  EqualityJoinBitcode bitcode = emit_equality_join(
    left_keys, right_keys, &residual_predicate, left_columns, right_columns, GetParam());
  llvm::LLVMContext build_context;
  std::unique_ptr<llvm::Module> build_module =
    parse_bitcode(bitcode.build_hasher_source.bitcode, build_context);
  EXPECT_FALSE(llvm::verifyModule(*build_module, &llvm::errs()));
  llvm::Function const* build_hasher = build_module->getFunction("row_hash_build");
  ASSERT_NE(build_hasher, nullptr);
  EXPECT_FALSE(build_hasher->isDeclaration());
  EXPECT_EQ(build_hasher->arg_size(), 4);
  EXPECT_EQ(build_module->getFunction("row_hash_left"), nullptr);
  EXPECT_EQ(build_module->getFunction("row_hash_right"), nullptr);

  llvm::LLVMContext probe_context;
  std::unique_ptr<llvm::Module> probe_module =
    parse_bitcode(bitcode.probe_hasher_source.bitcode, probe_context);
  EXPECT_FALSE(llvm::verifyModule(*probe_module, &llvm::errs()));
  llvm::Function const* probe_hasher = probe_module->getFunction("row_hash_probe");
  ASSERT_NE(probe_hasher, nullptr);
  EXPECT_FALSE(probe_hasher->isDeclaration());
  EXPECT_EQ(probe_hasher->arg_size(), 4);
  EXPECT_EQ(probe_module->getFunction("row_hash_left"), nullptr);
  EXPECT_EQ(probe_module->getFunction("row_hash_right"), nullptr);

  llvm::LLVMContext predicate_context;
  std::unique_ptr<llvm::Module> predicate_module =
    parse_bitcode(bitcode.predicate_source.bitcode, predicate_context);
  EXPECT_FALSE(llvm::verifyModule(*predicate_module, &llvm::errs()));
  llvm::Function const* predicate = predicate_module->getFunction("row_predicate");
  ASSERT_NE(predicate, nullptr);
  EXPECT_EQ(predicate->arg_size(), 6);
  EXPECT_TRUE(predicate->getReturnType()->isIntegerTy(32));
}

TEST_P(LlvmEmitterJoinTest, RoutesThePreloadedProbeColumnThroughTheSharedTile)
{
  using namespace dbcompiler;
  JoinProbeSide const probe_side = GetParam();
  DataType const int32_type{DataType::INT32};
  std::vector<ColumnDescriptor> const left_columns{{.type = int32_type}};
  std::vector<ColumnDescriptor> const right_columns{{.type = int32_type}};
  std::vector<std::shared_ptr<Expression const>> const left_keys{
    std::make_shared<ColumnRefExpression>(0u, int32_type)};
  std::vector<std::shared_ptr<Expression const>> const right_keys{
    std::make_shared<ColumnRefExpression>(0u, int32_type)};

  EqualityJoinBitcode const bitcode = emit_equality_join(left_keys,
                                                         right_keys,
                                                         nullptr,
                                                         left_columns,
                                                         right_columns,
                                                         probe_side,
                                                         /*probe_preload_columns=*/{0u});

  EXPECT_EQ(bitcode.probe_hasher_source.preload_columns, (std::vector<SizeType>{0u}));
  EXPECT_TRUE(bitcode.build_hasher_source.preload_columns.empty());
  llvm::LLVMContext hasher_context;
  std::unique_ptr<llvm::Module> hasher_module =
    parse_bitcode(bitcode.probe_hasher_source.bitcode, hasher_context);
  EXPECT_FALSE(llvm::verifyModule(*hasher_module, &llvm::errs()));
  llvm::Function const* probe_hasher = hasher_module->getFunction("row_hash_probe");
  ASSERT_NE(probe_hasher, nullptr);
  EXPECT_FALSE(probe_hasher->getArg(1)->use_empty());  // shared_base
  EXPECT_FALSE(probe_hasher->getArg(2)->use_empty());  // local_idx
  EXPECT_TRUE(probe_hasher->getArg(3)->use_empty());   // global_idx

  llvm::LLVMContext build_context;
  std::unique_ptr<llvm::Module> build_module =
    parse_bitcode(bitcode.build_hasher_source.bitcode, build_context);
  EXPECT_FALSE(llvm::verifyModule(*build_module, &llvm::errs()));
  llvm::Function const* build_hasher = build_module->getFunction("row_hash_build");
  ASSERT_NE(build_hasher, nullptr);
  EXPECT_TRUE(build_hasher->getArg(1)->use_empty());   // shared_base
  EXPECT_TRUE(build_hasher->getArg(2)->use_empty());   // local_idx
  EXPECT_FALSE(build_hasher->getArg(3)->use_empty());  // global_idx

  llvm::LLVMContext predicate_context;
  std::unique_ptr<llvm::Module> predicate_module =
    parse_bitcode(bitcode.predicate_source.bitcode, predicate_context);
  EXPECT_FALSE(llvm::verifyModule(*predicate_module, &llvm::errs()));
  llvm::Function const* predicate = predicate_module->getFunction("row_predicate");
  ASSERT_NE(predicate, nullptr);
  EXPECT_FALSE(predicate->getArg(1)->use_empty());  // probe_shared
  EXPECT_FALSE(predicate->getArg(2)->use_empty());  // probe_local_idx
  EXPECT_TRUE(predicate->getArg(3)->use_empty());   // probe_global_idx
}

TEST_P(LlvmEmitterJoinTest, RleBuildDefinesPhysicalHasher)
{
  using namespace dbcompiler;
  DataType const key_type{DataType::INT64};
  auto const key = std::make_shared<ColumnRefExpression>(0u, key_type);
  std::vector<ColumnDescriptor> const columns{{.type = key_type}};
  RleJoinBitcode const bitcode =
    GetParam() == JoinProbeSide::left
      ? emit_rle_distinct_inner_join(key, key, nullptr, columns, columns)
      : emit_rle_semi_join(key, key, nullptr, columns, columns);
  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module =
    parse_bitcode(bitcode.build_hasher_source.bitcode, context);
  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
  llvm::Function const* build_hasher = module->getFunction("row_hash_build");
  ASSERT_NE(build_hasher, nullptr);
  EXPECT_FALSE(build_hasher->isDeclaration());
  EXPECT_EQ(build_hasher->arg_size(), 4);
  EXPECT_EQ(module->getFunction("row_hash_left"), nullptr);
  EXPECT_EQ(module->getFunction("row_hash_right"), nullptr);
}

INSTANTIATE_TEST_SUITE_P(BothProbeSides,
                         LlvmEmitterJoinTest,
                         testing::Values(dbcompiler::JoinProbeSide::left,
                                         dbcompiler::JoinProbeSide::right));

TEST(LlvmEmitterTest, JoinCompoundKeysShortCircuitBeforeLoadingNextKey)
{
  using namespace dbcompiler;
  DataType const int64_type{DataType::INT64};
  std::vector<ColumnDescriptor> const left_columns(2, ColumnDescriptor{.type = int64_type});
  std::vector<ColumnDescriptor> const right_columns(2, ColumnDescriptor{.type = int64_type});
  std::vector<std::shared_ptr<Expression const>> const left_keys{
    std::make_shared<ColumnRefExpression>(0u, int64_type),
    std::make_shared<ColumnRefExpression>(1u, int64_type)};
  std::vector<std::shared_ptr<Expression const>> const right_keys{
    std::make_shared<ColumnRefExpression>(0u, int64_type),
    std::make_shared<ColumnRefExpression>(1u, int64_type)};

  EqualityJoinBitcode const bitcode =
    emit_equality_join(left_keys, right_keys, nullptr, left_columns, right_columns);
  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module = parse_bitcode(bitcode.predicate_source.bitcode, context);
  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
  llvm::Function const* predicate = module->getFunction("row_predicate");
  ASSERT_NE(predicate, nullptr);
  llvm::BasicBlock const* entry    = &predicate->getEntryBlock();
  llvm::BasicBlock const* next_key = find_block(*predicate, "join_next_key");
  ASSERT_NE(next_key, nullptr);
  llvm::BranchInst const* first_key_branch =
    llvm::dyn_cast<llvm::BranchInst>(entry->getTerminator());
  ASSERT_NE(first_key_branch, nullptr);
  ASSERT_TRUE(first_key_branch->isConditional());
  EXPECT_EQ(first_key_branch->getSuccessor(0), next_key);
  EXPECT_EQ(first_key_branch->getSuccessor(1)->getName(), "join_no_match");
  EXPECT_EQ(count_load_instructions(*entry), 4u);
  EXPECT_EQ(count_load_instructions(*next_key), 4u);
  EXPECT_EQ(count_boolean_and_instructions(*predicate), 0u);
}

TEST(LlvmEmitterTest, JoinResidualMayReadBothInputs)
{
  using namespace dbcompiler;
  std::vector<ColumnDescriptor> const left_columns(2, ColumnDescriptor{DataType{DataType::INT64}});
  std::vector<ColumnDescriptor> const right_columns(2, ColumnDescriptor{DataType{DataType::INT64}});
  std::vector<std::shared_ptr<Expression const>> const left_keys{
    std::make_shared<ColumnRefExpression>(0, DataType{DataType::INT64})};
  std::vector<std::shared_ptr<Expression const>> const right_keys{
    std::make_shared<ColumnRefExpression>(0, DataType{DataType::INT64})};
  auto left_supplier =
    std::make_shared<ColumnRefExpression>(1, DataType{DataType::INT64}, ExpressionInputSide::left);
  auto right_supplier =
    std::make_shared<ColumnRefExpression>(1, DataType{DataType::INT64}, ExpressionInputSide::right);
  BinaryExpression const residual{BinaryOperator::NOT_EQUAL, left_supplier, right_supplier};

  EqualityJoinBitcode bitcode =
    emit_equality_join(left_keys, right_keys, &residual, left_columns, right_columns);
  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module = parse_bitcode(bitcode.predicate_source.bitcode, context);
  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
  llvm::Function const* predicate = module->getFunction("row_predicate");
  ASSERT_NE(predicate, nullptr);
  llvm::BranchInst const* key_branch =
    llvm::dyn_cast<llvm::BranchInst>(predicate->getEntryBlock().getTerminator());
  ASSERT_NE(key_branch, nullptr);
  ASSERT_TRUE(key_branch->isConditional());
  EXPECT_EQ(key_branch->getSuccessor(0)->getName(), "join_residual");
  EXPECT_EQ(key_branch->getSuccessor(1)->getName(), "join_no_match");

  bool residual_comparison_found = false;
  for (llvm::Instruction const& instruction : *key_branch->getSuccessor(0)) {
    llvm::ICmpInst const* comparison = llvm::dyn_cast<llvm::ICmpInst>(&instruction);
    if (comparison != nullptr && comparison->getPredicate() == llvm::ICmpInst::ICMP_NE) {
      residual_comparison_found = true;
    }
  }
  EXPECT_TRUE(residual_comparison_found);

  std::string text;
  llvm::raw_string_ostream stream{text};
  module->print(stream, /*AAW=*/nullptr);
  EXPECT_NE(text.find("probe_cols"), std::string::npos);
  EXPECT_NE(text.find("build_cols"), std::string::npos);
  EXPECT_NE(text.find("icmp ne i64"), std::string::npos);
}

TEST(LlvmEmitterTest, JoinResidualRejectsUnscopedColumnReference)
{
  using namespace dbcompiler;
  std::vector<ColumnDescriptor> const left_columns(2, ColumnDescriptor{DataType{DataType::INT64}});
  std::vector<ColumnDescriptor> const right_columns(2, ColumnDescriptor{DataType{DataType::INT64}});
  std::vector<std::shared_ptr<Expression const>> const left_keys{
    std::make_shared<ColumnRefExpression>(0, DataType{DataType::INT64})};
  std::vector<std::shared_ptr<Expression const>> const right_keys{
    std::make_shared<ColumnRefExpression>(0, DataType{DataType::INT64})};
  auto unscoped_supplier = std::make_shared<ColumnRefExpression>(1, DataType{DataType::INT64});
  auto zero              = std::make_shared<LiteralExpression>(LiteralExpression::int64(0));
  BinaryExpression const residual{BinaryOperator::GREATER, unscoped_supplier, zero};

  EXPECT_THROW(
    {
      EqualityJoinBitcode bitcode =
        emit_equality_join(left_keys, right_keys, &residual, left_columns, right_columns);
      static_cast<void>(bitcode);
    },
    LogicError);
}

// Emitting the same groupby twice must produce byte-identical bitcode. The CUDA compute cache
// serves a link from disk only when its inputs match an earlier link, so nondeterministic emission
// would make every warm compile as slow as a cold one.
TEST(LlvmEmitterTest, LocalGroupbyBitcodeIsDeterministic)
{
  using namespace dbcompiler;
  auto const first = emit_local_groupby(
    nullptr, extract_keys(), extract_aggregates(), extract_input_columns(), {}, {});
  auto const second = emit_local_groupby(
    nullptr, extract_keys(), extract_aggregates(), extract_input_columns(), {}, {});
  EXPECT_EQ(first.hasher_source.bitcode, second.hasher_source.bitcode);
  EXPECT_EQ(first.comparator_source.bitcode, second.comparator_source.bitcode);
  EXPECT_EQ(first.init_source.bitcode, second.init_source.bitcode);
  EXPECT_EQ(first.update_source.bitcode, second.update_source.bitcode);
  EXPECT_EQ(first.extract_source.bitcode, second.extract_source.bitcode);
}

// The local output puts keys at positions 0..num_keys-1, so the phase reading it must group on
// those positions rather than on the scan columns the query grouped on. describe_local_output is
// what carries that rewrite: with non-contiguous keys {col 8, col 3}, local metadata keeps the
// originals while the local-output interface addresses columns 0 and 1, and a global phase built
// from it reads columns 0/1 (byte offsets 0/4), never 8/3.
TEST(LlvmEmitterTest, LocalOutputInterfaceRewritesKeysToOutputPositions)
{
  using namespace dbcompiler;
  std::vector<std::shared_ptr<Expression const>> keys{
    std::make_shared<ColumnRefExpression>(8u, DataType{DataType::INT32}),
    std::make_shared<ColumnRefExpression>(3u, DataType{DataType::INT32})};
  std::vector<AggregationNode::Aggregate> aggregates{make_sum(2, 2), make_count_star()};

  // Local reads the scan, so it keeps the original column indices.
  std::vector<ColumnDescriptor> const scan_columns(
    9, ColumnDescriptor{.type = DataType{DataType::INT32}});
  auto const local = emit_local_groupby(nullptr, keys, aggregates, scan_columns, {}, {});
  EXPECT_EQ(local.key_input_column_indices, (std::vector<SizeType>{8u, 3u}));

  // The local output is 2 keys ++ 2 partials, and its keys address positions 0 and 1.
  LocalOutputInterface const local_output =
    describe_local_output(local.key_column_types, local.partial_column_types);
  ASSERT_EQ(local_output.columns.size(), 4u);
  ASSERT_EQ(local_output.keys.size(), 2u);
  EXPECT_EQ(local_output.columns[0].type.type_id(), DataType::INT32);
  EXPECT_EQ(local_output.columns[1].type.type_id(), DataType::INT32);

  // Feeding those to the global phase reproduces the position-based key mapping.
  auto const global = emit_global_groupby(local_output.keys,
                                          aggregates,
                                          local_output.columns,
                                          {},
                                          GlobalGroupbyInputMode::merge_partials);
  EXPECT_EQ(global.key_input_column_indices, (std::vector<SizeType>{0u, 1u}));
}

TEST(LlvmEmitterTest, StringVarlenAccessRejectsMissingSlot)
{
  using namespace dbcompiler;
  ColumnRefExpression const string_column{0u, DataType{DataType::STRING}};
  EXPECT_THROW(emit_varlen_slot_access_for_test(string_column, {AccessPlan{}}), LogicError);
}

TEST(LlvmEmitterTest, StringVarlenAccessRejectsMissingColumnPlan)
{
  using namespace dbcompiler;
  ColumnRefExpression const string_column{0u, DataType{DataType::STRING}};
  EXPECT_THROW(emit_varlen_slot_access_for_test(string_column, {}), LogicError);
}

TEST(LlvmEmitterTest, StringLiteralEqualitySupportsInlineAndVarlenValues)
{
  using namespace dbcompiler;
  auto column         = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::STRING});
  auto inline_literal = std::make_shared<LiteralExpression>(LiteralExpression::string("F"));
  BinaryExpression inline_equal{BinaryOperator::EQUAL, column, inline_literal};
  EXPECT_TRUE(emit_and_verify(inline_equal, string_column_descriptors()));
  EXPECT_NE(emit_text(inline_equal, string_column_descriptors()).find("string_literal_masked"),
            std::string::npos);

  auto long_literal =
    std::make_shared<LiteralExpression>(LiteralExpression::string("SAUDI ARABIA"));
  BinaryExpression long_equal{BinaryOperator::EQUAL, column, long_literal};
  EXPECT_TRUE(emit_and_verify(long_equal, string_column_descriptors()));
  std::string const long_text = emit_text(long_equal, string_column_descriptors());
  EXPECT_NE(long_text.find("string_literal_compare"), std::string::npos);
  EXPECT_NE(long_text.find("string_literal_next_byte"), std::string::npos);
  EXPECT_NE(long_text.find("string_literal_merge"), std::string::npos);
  EXPECT_EQ(long_text.find("and i1"), std::string::npos);
}

TEST(LlvmEmitterTest, StringContainsLiteralEmitsVerifiedSearchLoop)
{
  using namespace dbcompiler;
  auto column = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::STRING});
  StringMatchExpression contains{column, {"green"}};

  EXPECT_TRUE(emit_and_verify(contains, string_column_descriptors()));
  std::string const text = emit_text(contains, string_column_descriptors());
  EXPECT_NE(text.find("string_match_inline"), std::string::npos);
  EXPECT_NE(text.find("string_match_long"), std::string::npos);
  EXPECT_NE(text.find("llvm.nvvm.prmt"), std::string::npos);
  EXPECT_NE(text.find("load i32"), std::string::npos);
  EXPECT_EQ(text.find("load i8,"), std::string::npos);
  EXPECT_EQ(text.find("and i1"), std::string::npos);
}

TEST(LlvmEmitterTest, LogicalNotRejectsNullableOperandsDuringCodegen)
{
  using namespace dbcompiler;
  DataType const bool_type{DataType::BOOL, /*nullable=*/true};
  auto column = std::make_shared<ColumnRefExpression>(0u, bool_type);
  UnaryExpression const negated{UnaryOperator::LOGICAL_NOT, column};
  std::vector<ColumnDescriptor> const columns{ColumnDescriptor{.type = bool_type}};
  EXPECT_THROW((void)emit_filter_bitcode(negated, columns), NotImplementedError);
}

TEST(LlvmEmitterTest, StringMatchUsesWordPermutationsAndPreservesShortCircuitControlFlow)
{
  using namespace dbcompiler;
  auto text = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::STRING});
  for (auto const& segments : std::vector<std::vector<std::string>>{{},
                                                                    {""},
                                                                    {"green"},
                                                                    {"Customer", "Complaints"},
                                                                    {"a", "b"},
                                                                    {"", "b"},
                                                                    {"a", ""},
                                                                    {"", ""},
                                                                    {"a", "b", "c"},
                                                                    {"a", "", "b", "c", "d", ""}}) {
    auto match   = std::make_shared<StringMatchExpression>(text, segments);
    auto negated = std::make_shared<UnaryExpression>(UnaryOperator::LOGICAL_NOT, match);
    auto guard   = std::make_shared<BinaryExpression>(
      BinaryOperator::STARTS_WITH,
      text,
      std::make_shared<LiteralExpression>(LiteralExpression::string("x")));
    BinaryExpression predicate{BinaryOperator::LOGICAL_AND, guard, negated};
    EXPECT_TRUE(emit_and_verify(predicate, string_column_descriptors()));
    std::string const ir = emit_text(*match, string_column_descriptors());
    EXPECT_EQ(ir.find("and i1"), std::string::npos);
    if (std::any_of(segments.begin(), segments.end(), [](std::string const& segment) {
          return !segment.empty();
        })) {
      EXPECT_NE(ir.find("llvm.nvvm.prmt"), std::string::npos);
      EXPECT_NE(ir.find("load i32"), std::string::npos);
      EXPECT_EQ(ir.find("load i8,"), std::string::npos);
    }
  }
  StringMatchExpression const long_match{text, {"Customer", "Complaints"}};
  EXPECT_EQ(emit_text(long_match, string_column_descriptors()).find("string_match_inline"),
            std::string::npos);
  auto short_view = std::make_shared<SubstringExpression>(text, 1, 6);
  StringMatchExpression const inline_match{short_view, {"a", "b", "c"}};
  EXPECT_TRUE(emit_and_verify(inline_match, string_column_descriptors()));
  auto long_view = std::make_shared<SubstringExpression>(text, 2, 10);
  EXPECT_THROW((void)emit_filter_bitcode(StringMatchExpression(long_view, {"a", "b"}),
                                         string_column_descriptors()),
               NotImplementedError);
  auto literal = std::make_shared<LiteralExpression>(LiteralExpression::string("abab"));
  StringMatchExpression const folded{literal, {"a", "b", "", "ab"}};
  EXPECT_TRUE(emit_and_verify(folded, string_column_descriptors()));
  EXPECT_EQ(emit_text(folded, string_column_descriptors()).find("match_loop"), std::string::npos);
  EXPECT_NE(emit_text(folded, string_column_descriptors()).find("ret i32 1"), std::string::npos);
  StringMatchExpression const overlapping{literal, {"aba", "b", "ab"}};
  EXPECT_NE(emit_text(overlapping, string_column_descriptors()).find("ret i32 0"),
            std::string::npos);
}

TEST(LlvmEmitterTest, StringMatchRejectsNullableInputsAndFoldsImpossibleLengths)
{
  using namespace dbcompiler;
  DataType const nullable_string{DataType::STRING, true};
  auto nullable_column = std::make_shared<ColumnRefExpression>(0u, nullable_string);
  for (std::vector<std::string> const& segments :
       std::vector<std::vector<std::string>>{{}, {""}, {"a"}, {"a", "b", "c"}}) {
    StringMatchExpression const predicate{nullable_column, segments};
    EXPECT_THROW((void)emit_filter_bitcode(predicate, {ColumnDescriptor{.type = nullable_string}}),
                 NotImplementedError);
  }
  auto column = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::STRING});
  for (std::vector<std::string> const& segments : std::vector<std::vector<std::string>>{
         {std::string(65536, 'a')}, {std::string(32768, 'a'), "", std::string(32768, 'b')}}) {
    StringMatchExpression const predicate{column, segments};
    std::string const ir = emit_text(predicate, string_column_descriptors());
    EXPECT_TRUE(emit_and_verify(predicate, string_column_descriptors()));
    EXPECT_EQ(ir.find("match_loop"), std::string::npos);
    EXPECT_NE(ir.find("ret i32 0"), std::string::npos);
  }
}

TEST(LlvmEmitterTest, StringStartsWithLiteralEmitsVerifiedShortAndLongPaths)
{
  using namespace dbcompiler;
  auto column = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::STRING});
  auto prefix = std::make_shared<LiteralExpression>(LiteralExpression::string("forest"));
  BinaryExpression starts_with{BinaryOperator::STARTS_WITH, column, prefix};

  EXPECT_TRUE(emit_and_verify(starts_with, string_column_descriptors()));
  std::string const text = emit_text(starts_with, string_column_descriptors());
  EXPECT_NE(text.find("starts_with_short"), std::string::npos);
  EXPECT_NE(text.find("starts_with_short_next_byte"), std::string::npos);
  EXPECT_NE(text.find("starts_with_long"), std::string::npos);
  EXPECT_NE(text.find("starts_with_long_next_byte"), std::string::npos);
  EXPECT_NE(text.find("string_starts_with"), std::string::npos);
  EXPECT_EQ(text.find("and i1"), std::string::npos);
}

TEST(LlvmEmitterTest, CastToDecimal64EmitsSignExtensionAndScaleChanges)
{
  using namespace dbcompiler;
  auto integer = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
  auto integer_as_decimal =
    std::make_shared<CastExpression>(integer, DataType{DataType::DECIMAL64, /*scale=*/2});
  auto integer_threshold =
    std::make_shared<LiteralExpression>(LiteralExpression::decimal64(450, 2));
  BinaryExpression integer_predicate{
    BinaryOperator::GREATER, integer_as_decimal, integer_threshold};
  std::vector<ColumnDescriptor> const integer_input_columns{
    ColumnDescriptor{.type = DataType{DataType::INT32}}};

  EXPECT_TRUE(emit_and_verify(integer_predicate, integer_input_columns));
  std::string const integer_text = emit_text(integer_predicate, integer_input_columns);
  EXPECT_NE(integer_text.find("sext i32"), std::string::npos);
  EXPECT_NE(integer_text.find("cast_decimal_rescale_up"), std::string::npos);

  auto decimal =
    std::make_shared<ColumnRefExpression>(0u, DataType{DataType::DECIMAL64, /*scale=*/4});
  auto rescaled_decimal =
    std::make_shared<CastExpression>(decimal, DataType{DataType::DECIMAL64, /*scale=*/2});
  auto decimal_threshold =
    std::make_shared<LiteralExpression>(LiteralExpression::decimal64(450, 2));
  BinaryExpression decimal_predicate{BinaryOperator::GREATER, rescaled_decimal, decimal_threshold};
  std::vector<ColumnDescriptor> const decimal_input_columns{
    ColumnDescriptor{.type = DataType{DataType::DECIMAL64, /*scale=*/4}}};

  EXPECT_TRUE(emit_and_verify(decimal_predicate, decimal_input_columns));
  EXPECT_NE(emit_text(decimal_predicate, decimal_input_columns).find("cast_decimal_rescale_down"),
            std::string::npos);
}

TEST(LlvmEmitterTest, StringEndsWithLiteralEmitsVerifiedShortAndLongPaths)
{
  using namespace dbcompiler;
  auto column = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::STRING});
  auto suffix = std::make_shared<LiteralExpression>(LiteralExpression::string("BRASS"));
  BinaryExpression ends_with{BinaryOperator::ENDS_WITH, column, suffix};

  EXPECT_TRUE(emit_and_verify(ends_with, string_column_descriptors()));
  std::string const text = emit_text(ends_with, string_column_descriptors());
  EXPECT_NE(text.find("ends_with_short"), std::string::npos);
  EXPECT_NE(text.find("ends_with_short_next_byte"), std::string::npos);
  EXPECT_NE(text.find("ends_with_long"), std::string::npos);
  EXPECT_NE(text.find("ends_with_long_next_byte"), std::string::npos);
  EXPECT_NE(text.find("string_ends_with"), std::string::npos);
  EXPECT_EQ(text.find("and i1"), std::string::npos);
}

TEST(LlvmEmitterTest, LogicalAndShortCircuitsBeforeStringEndsWith)
{
  using namespace dbcompiler;
  auto size         = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
  auto target_size  = std::make_shared<LiteralExpression>(15);
  auto size_matches = std::make_shared<BinaryExpression>(BinaryOperator::EQUAL, size, target_size);
  auto type         = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::STRING});
  auto suffix       = std::make_shared<LiteralExpression>(LiteralExpression::string("BRASS"));
  auto type_matches = std::make_shared<BinaryExpression>(BinaryOperator::ENDS_WITH, type, suffix);
  BinaryExpression predicate{BinaryOperator::LOGICAL_AND, size_matches, type_matches};

  EXPECT_TRUE(emit_and_verify(predicate, int32_string_column_descriptors()));
  std::string const text            = emit_text(predicate, int32_string_column_descriptors());
  std::size_t const rhs_position    = text.find("and_rhs:");
  std::size_t const suffix_position = text.find("ends_with_length", rhs_position);
  ASSERT_NE(rhs_position, std::string::npos);
  ASSERT_NE(suffix_position, std::string::npos);
  EXPECT_LT(rhs_position, suffix_position);
  EXPECT_NE(text.find("br i1"), std::string::npos);
  EXPECT_EQ(text.find("and i1"), std::string::npos);
}

TEST(LlvmEmitterTest, LogicalAndShortCircuitsBeforeStringStartsWith)
{
  using namespace dbcompiler;
  auto size         = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
  auto minimum_size = std::make_shared<LiteralExpression>(1);
  auto size_matches =
    std::make_shared<BinaryExpression>(BinaryOperator::GREATER_EQUAL, size, minimum_size);
  auto name         = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::STRING});
  auto prefix       = std::make_shared<LiteralExpression>(LiteralExpression::string("forest"));
  auto name_matches = std::make_shared<BinaryExpression>(BinaryOperator::STARTS_WITH, name, prefix);
  BinaryExpression predicate{BinaryOperator::LOGICAL_AND, size_matches, name_matches};

  EXPECT_TRUE(emit_and_verify(predicate, int32_string_column_descriptors()));
  std::string const text            = emit_text(predicate, int32_string_column_descriptors());
  std::size_t const rhs_position    = text.find("and_rhs:");
  std::size_t const prefix_position = text.find("starts_with_length", rhs_position);
  ASSERT_NE(rhs_position, std::string::npos);
  ASSERT_NE(prefix_position, std::string::npos);
  EXPECT_LT(rhs_position, prefix_position);
  EXPECT_NE(text.find("br i1"), std::string::npos);
  EXPECT_EQ(text.find("and i1"), std::string::npos);
}

TEST(LlvmEmitterTest, IfThenElseUsesBranchesAndPreservesConditionShortCircuiting)
{
  using namespace dbcompiler;
  auto size         = std::make_shared<ColumnRefExpression>(0u, DataType{DataType::INT32});
  auto target_size  = std::make_shared<LiteralExpression>(15);
  auto size_matches = std::make_shared<BinaryExpression>(BinaryOperator::EQUAL, size, target_size);
  auto type         = std::make_shared<ColumnRefExpression>(1u, DataType{DataType::STRING});
  auto suffix       = std::make_shared<LiteralExpression>(LiteralExpression::string("BRASS"));
  auto type_matches = std::make_shared<BinaryExpression>(BinaryOperator::ENDS_WITH, type, suffix);
  auto condition =
    std::make_shared<BinaryExpression>(BinaryOperator::LOGICAL_AND, size_matches, type_matches);
  auto one         = std::make_shared<LiteralExpression>(1);
  auto zero        = std::make_shared<LiteralExpression>(0);
  auto conditional = std::make_shared<IfThenElseExpression>(condition, one, zero);
  BinaryExpression predicate{BinaryOperator::EQUAL, conditional, one};

  EXPECT_TRUE(emit_and_verify(predicate, int32_string_column_descriptors()));
  std::string const text                 = emit_text(predicate, int32_string_column_descriptors());
  std::size_t const rhs_position         = text.find("and_rhs:");
  std::size_t const conditional_position = text.find("if_then:");
  ASSERT_NE(rhs_position, std::string::npos);
  ASSERT_NE(conditional_position, std::string::npos);
  EXPECT_LT(rhs_position, conditional_position);
  EXPECT_NE(text.find("if_else:"), std::string::npos);
  EXPECT_NE(text.find("if_merge:"), std::string::npos);
  EXPECT_NE(text.find("phi i32"), std::string::npos);
  EXPECT_EQ(text.find("and i1"), std::string::npos);
}

TEST(LlvmEmitterTest, StringHelpersLoadVarlenSlotsOnlyOnLongPath)
{
  using namespace dbcompiler;
  LocalGroupbyBitcode const bitcode = emit_local_groupby(
    nullptr, extract_keys(), extract_aggregates(), extract_input_columns(), {}, {});

  llvm::LLVMContext hasher_context;
  std::unique_ptr<llvm::Module> hasher_module =
    parse_bitcode(bitcode.hasher_source.bitcode, hasher_context);
  llvm::Function const* hash_helper = hasher_module->getFunction("dbc_string_key_hash");
  ASSERT_NE(hash_helper, nullptr);
  llvm::BasicBlock const* hash_entry = find_block(*hash_helper, "entry");
  llvm::BasicBlock const* hash_short = find_block(*hash_helper, "short");
  llvm::BasicBlock const* hash_long  = find_block(*hash_helper, "long");
  ASSERT_NE(hash_entry, nullptr);
  ASSERT_NE(hash_short, nullptr);
  ASSERT_NE(hash_long, nullptr);
  EXPECT_EQ(count_load_instructions(*hash_entry), 0u);
  EXPECT_EQ(count_load_instructions(*hash_short), 0u);
  EXPECT_EQ(count_load_instructions(*hash_long), 1u);

  llvm::LLVMContext comparator_context;
  std::unique_ptr<llvm::Module> comparator_module =
    parse_bitcode(bitcode.comparator_source.bitcode, comparator_context);
  llvm::Function const* equal_helper = comparator_module->getFunction("dbc_string_column_equal");
  ASSERT_NE(equal_helper, nullptr);
  llvm::BasicBlock const* equal_entry  = find_block(*equal_helper, "entry");
  llvm::BasicBlock const* equal_len_ok = find_block(*equal_helper, "len.ok");
  llvm::BasicBlock const* equal_short  = find_block(*equal_helper, "short");
  llvm::BasicBlock const* equal_long   = find_block(*equal_helper, "long");
  ASSERT_NE(equal_entry, nullptr);
  ASSERT_NE(equal_len_ok, nullptr);
  ASSERT_NE(equal_short, nullptr);
  ASSERT_NE(equal_long, nullptr);
  EXPECT_EQ(count_load_instructions(*equal_entry), 0u);
  EXPECT_EQ(count_load_instructions(*equal_len_ok), 0u);
  EXPECT_EQ(count_load_instructions(*equal_short), 0u);
  EXPECT_EQ(count_load_instructions(*equal_long), 2u);
}

// ===== Module-level shape (target triple, signature) =====

TEST(LlvmEmitterTest, EmitsNvptxTargetTripleAndDataLayout)
{
  auto predicate  = make_true_predicate();
  auto const text = emit_text(predicate);
  EXPECT_NE(text.find("target triple = \"nvptx64-nvidia-cuda\""), std::string::npos);
  EXPECT_NE(text.find("target datalayout"), std::string::npos);
}

TEST(LlvmEmitterTest, EmitsFilterPredicateSignature)
{
  auto predicate  = make_true_predicate();
  auto const text = emit_text(predicate);
  EXPECT_NE(text.find("@filter_predicate"), std::string::npos);
  // Dual-index ABI: (cols, shared_base, local_idx, global_idx). Under opaque pointers (LLVM 15+)
  // the pointer parameters print as `ptr`, not typed pointers.
  EXPECT_NE(text.find("ptr %cols"), std::string::npos);
  EXPECT_NE(text.find("ptr %shared_base"), std::string::npos);
  EXPECT_NE(text.find("i32 %local_idx"), std::string::npos);
  EXPECT_NE(text.find("i32 %global_idx"), std::string::npos);
  EXPECT_NE(text.find("define i32"), std::string::npos);  // external return type
}

// ===== Predicate root validation =====

TEST(LlvmEmitterTest, RejectsLiteralRoot)
{
  dbcompiler::LiteralExpression lit{0};
  EXPECT_THROW(emit_text(lit), dbcompiler::LogicError);
}

TEST(LlvmEmitterTest, RejectsColumnRefRoot)
{
  dbcompiler::ColumnRefExpression col{0u, dbcompiler::DataType{dbcompiler::DataType::INT32}};
  EXPECT_THROW(emit_text(col), dbcompiler::LogicError);
}

TEST(LlvmEmitterTest, RejectsArithmeticRoot)
{
  auto left  = std::make_shared<dbcompiler::LiteralExpression>(10);
  auto right = std::make_shared<dbcompiler::LiteralExpression>(20);
  dbcompiler::BinaryExpression op{dbcompiler::BinaryOperator::ADD, left, right};
  EXPECT_THROW(emit_text(op), dbcompiler::LogicError);
}

// ===== Constant-folded paths (IRBuilder's default ConstantFolder collapses these) =====

TEST(LlvmEmitterTest, ConstantComparisonFoldsToTrue)
{
  auto left  = std::make_shared<dbcompiler::LiteralExpression>(10);
  auto right = std::make_shared<dbcompiler::LiteralExpression>(20);
  dbcompiler::BinaryExpression op{dbcompiler::BinaryOperator::LESS, left, right};
  EXPECT_TRUE(emit_and_verify(op));
  auto const text = emit_text(op);
  EXPECT_NE(text.find("ret i32 1"), std::string::npos);
}

// ===== Non-folded paths (column accesses depend on runtime args) =====

TEST(LlvmEmitterTest, ColumnComparisonEmitsGepLoadChain)
{
  auto col0 = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  auto lit_100 = std::make_shared<dbcompiler::LiteralExpression>(100);
  dbcompiler::BinaryExpression op{dbcompiler::BinaryOperator::GREATER, col0, lit_100};
  EXPECT_TRUE(emit_and_verify(op));
  auto const text = emit_text(op);
  // The columns/row_idx args are not constants, so the access chain survives folding.
  EXPECT_NE(text.find("getelementptr"), std::string::npos);
  EXPECT_NE(text.find("load"), std::string::npos);
  EXPECT_NE(text.find("icmp sgt i32"), std::string::npos);
}

TEST(LlvmEmitterTest, BoolColumnRefLoadsByteStorageAsCondition)
{
  dbcompiler::ColumnRefExpression bool_col{0u, dbcompiler::DataType{dbcompiler::DataType::BOOL}};
  EXPECT_TRUE(emit_and_verify(bool_col));
  std::string const text = emit_text(bool_col);
  EXPECT_NE(text.find("load i8"), std::string::npos);
  EXPECT_NE(text.find("icmp ne i8"), std::string::npos);
}

// INT64 column comparison: load + literal materialize at i64 width, icmp is i64.
TEST(LlvmEmitterTest, Int64ColumnRefAndLiteralEmitI64LoadAndIcmp)
{
  auto col0 = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT64});
  auto lit =
    std::make_shared<dbcompiler::LiteralExpression>(dbcompiler::LiteralExpression::int64(1000));
  dbcompiler::BinaryExpression op{dbcompiler::BinaryOperator::GREATER, col0, lit};
  EXPECT_TRUE(emit_and_verify(op));
  auto const text = emit_text(op);
  EXPECT_NE(text.find("load i64"), std::string::npos);
  EXPECT_NE(text.find("icmp sgt i64"), std::string::npos);
  // No accidental i32 narrowing on the column-access chain.
  EXPECT_EQ(text.find("load i32"), std::string::npos);
}

// DATE is stored as int32 days since epoch, so the load + icmp run on i32 even though
// the AST type is DATE. The LiteralExpression::date factory also materializes as an i32 constant.
TEST(LlvmEmitterTest, DateColumnAndLiteralEmitI32LoadAndIcmp)
{
  auto col0 = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::DATE});
  auto lit =
    std::make_shared<dbcompiler::LiteralExpression>(dbcompiler::LiteralExpression::date(8766));
  dbcompiler::BinaryExpression op{dbcompiler::BinaryOperator::GREATER_EQUAL, col0, lit};
  EXPECT_TRUE(emit_and_verify(op));
  auto const text = emit_text(op);
  EXPECT_NE(text.find("load i32"), std::string::npos);
  EXPECT_NE(text.find("icmp sge i32"), std::string::npos);
}

TEST(LlvmEmitterTest, YearExtractsAnInt64GregorianYearFromDate)
{
  auto date = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::DATE});
  auto year = std::make_shared<dbcompiler::UnaryExpression>(dbcompiler::UnaryOperator::YEAR, date);
  auto expected =
    std::make_shared<dbcompiler::LiteralExpression>(dbcompiler::LiteralExpression::int64(1994));
  dbcompiler::BinaryExpression predicate{dbcompiler::BinaryOperator::EQUAL, year, expected};

  EXPECT_TRUE(emit_and_verify(predicate, date_column_descriptors()));
  std::string const text = emit_text(predicate, date_column_descriptors());
  EXPECT_NE(text.find("date_year"), std::string::npos);
  EXPECT_NE(text.find("icmp eq i64"), std::string::npos);
  EXPECT_NE(text.find("sdiv i64"), std::string::npos);
}

// DECIMAL64 is i64 in IR; the scale is purely a type-system concept and never appears
// in the IR. A column comparison emits the same load + icmp shape as INT64.
TEST(LlvmEmitterTest, Decimal64ColumnAndLiteralEmitI64LoadAndIcmp)
{
  auto col0 = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::DECIMAL64, 2});
  auto lit = std::make_shared<dbcompiler::LiteralExpression>(
    dbcompiler::LiteralExpression::decimal64(2400, 2));
  dbcompiler::BinaryExpression op{dbcompiler::BinaryOperator::LESS, col0, lit};
  EXPECT_TRUE(emit_and_verify(op));
  auto const text = emit_text(op);
  EXPECT_NE(text.find("load i64"), std::string::npos);
  EXPECT_NE(text.find("icmp slt i64"), std::string::npos);
  // No i32 narrowing on the column access chain.
  EXPECT_EQ(text.find("load i32"), std::string::npos);
}

// Q6's revenue subexpression: extprice(s=2) * discount(s=2). The AST type comes out as
// DECIMAL64(s=4) and the IR is a plain `mul i64` -- no scale conversion needed because
// the same instruction works for any matching scale.
TEST(LlvmEmitterTest, Decimal64MulEmitsI64Mul)
{
  auto extprice = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::DECIMAL64, 2});
  auto discount = std::make_shared<dbcompiler::ColumnRefExpression>(
    1u, dbcompiler::DataType{dbcompiler::DataType::DECIMAL64, 2});
  auto mul = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::MUL, extprice, discount);
  EXPECT_EQ(mul->type(), dbcompiler::DataType(dbcompiler::DataType::DECIMAL64, 4));

  // The emitter rejects non-BOOL roots, so wrap the multiply in a comparison against zero
  // (scale=4 to match the multiply's result type).
  auto zero =
    std::make_shared<dbcompiler::LiteralExpression>(dbcompiler::LiteralExpression::decimal64(0, 4));
  dbcompiler::BinaryExpression predicate{dbcompiler::BinaryOperator::GREATER, mul, zero};
  EXPECT_TRUE(emit_and_verify(predicate));
  auto const text = emit_text(predicate);
  EXPECT_NE(text.find("mul i64"), std::string::npos);
  EXPECT_NE(text.find("icmp sgt i64"), std::string::npos);
}

// Each arithmetic op produces the correct i64 opcode under an INT64 ColumnRefExpression. Mirrors
// ArithmeticOnColumnEmitsSignedInstructions for the INT64 path.
TEST(LlvmEmitterTest, ArithmeticOnInt64ColumnEmitsI64Instructions)
{
  auto col_type = dbcompiler::DataType{dbcompiler::DataType::INT64};
  struct Case {
    dbcompiler::BinaryOperator op;
    char const* expected_opcode;
  };
  Case const cases[] = {
    {dbcompiler::BinaryOperator::ADD, "add i64"},
    {dbcompiler::BinaryOperator::SUB, "sub i64"},
    {dbcompiler::BinaryOperator::MUL, "mul i64"},
    {dbcompiler::BinaryOperator::DIV, "sdiv i64"},
  };
  for (auto const& c : cases) {
    auto col = std::make_shared<dbcompiler::ColumnRefExpression>(0u, col_type);
    auto lit =
      std::make_shared<dbcompiler::LiteralExpression>(dbcompiler::LiteralExpression::int64(7));
    auto arith = std::make_shared<dbcompiler::BinaryExpression>(c.op, col, lit);
    auto zero =
      std::make_shared<dbcompiler::LiteralExpression>(dbcompiler::LiteralExpression::int64(0));
    dbcompiler::BinaryExpression predicate{dbcompiler::BinaryOperator::GREATER, arith, zero};
    auto const text = emit_text(predicate);
    EXPECT_NE(text.find(c.expected_opcode), std::string::npos)
      << "Operator " << static_cast<int>(c.op) << " did not emit " << c.expected_opcode;
  }
}

TEST(LlvmEmitterTest, NonBoolColumnRefRootFailsPredicateValidation)
{
  dbcompiler::ColumnRefExpression int64_col{0u, dbcompiler::DataType{dbcompiler::DataType::INT64}};
  EXPECT_THROW(emit_text(int64_col), dbcompiler::LogicError);
}

TEST(LlvmEmitterTest, ComparisonOnColumnEmitsSignedIcmp)
{
  auto col0 = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  auto lit_100 = std::make_shared<dbcompiler::LiteralExpression>(100);
  dbcompiler::BinaryExpression op{dbcompiler::BinaryOperator::GREATER, col0, lit_100};
  EXPECT_TRUE(emit_and_verify(op));
  auto const text = emit_text(op);
  EXPECT_NE(text.find("icmp sgt i32"), std::string::npos);
  // Result already i1 -- no extra coercion icmp needed.
  EXPECT_EQ(text.find("to_bool"), std::string::npos);
}

TEST(LlvmEmitterTest, EachComparisonOpEmitsCorrectPredicate)
{
  auto col_type = dbcompiler::DataType{dbcompiler::DataType::INT32};
  struct Case {
    dbcompiler::BinaryOperator op;
    char const* expected_substr;
  };
  // Signed comparison predicates only; v1 treats INT32 as signed.
  Case const cases[] = {
    {dbcompiler::BinaryOperator::GREATER, "icmp sgt i32"},
    {dbcompiler::BinaryOperator::LESS, "icmp slt i32"},
    {dbcompiler::BinaryOperator::GREATER_EQUAL, "icmp sge i32"},
    {dbcompiler::BinaryOperator::LESS_EQUAL, "icmp sle i32"},
    {dbcompiler::BinaryOperator::EQUAL, "icmp eq i32"},
    {dbcompiler::BinaryOperator::NOT_EQUAL, "icmp ne i32"},
  };
  for (auto const& c : cases) {
    auto col = std::make_shared<dbcompiler::ColumnRefExpression>(0u, col_type);
    auto lit = std::make_shared<dbcompiler::LiteralExpression>(7);
    dbcompiler::BinaryExpression op{c.op, col, lit};
    auto const text = emit_text(op);
    EXPECT_NE(text.find(c.expected_substr), std::string::npos)
      << "Operator " << static_cast<int>(c.op) << " did not emit " << c.expected_substr;
  }
}

TEST(LlvmEmitterTest, ArithmeticOnColumnEmitsSignedInstructions)
{
  auto col_type = dbcompiler::DataType{dbcompiler::DataType::INT32};
  struct Case {
    dbcompiler::BinaryOperator op;
    char const* expected_opcode;
  };
  Case const cases[] = {
    {dbcompiler::BinaryOperator::ADD, "add i32"},
    {dbcompiler::BinaryOperator::SUB, "sub i32"},
    {dbcompiler::BinaryOperator::MUL, "mul i32"},
    {dbcompiler::BinaryOperator::DIV, "sdiv i32"},
  };
  for (auto const& c : cases) {
    auto col        = std::make_shared<dbcompiler::ColumnRefExpression>(0u, col_type);
    auto lit        = std::make_shared<dbcompiler::LiteralExpression>(7);
    auto arithmetic = std::make_shared<dbcompiler::BinaryExpression>(c.op, col, lit);
    auto zero       = std::make_shared<dbcompiler::LiteralExpression>(0);
    dbcompiler::BinaryExpression predicate{dbcompiler::BinaryOperator::GREATER, arithmetic, zero};
    auto const text = emit_text(predicate);
    EXPECT_NE(text.find(c.expected_opcode), std::string::npos)
      << "Operator " << static_cast<int>(c.op) << " did not emit " << c.expected_opcode;
  }
}

// Short-circuit AND emits a CondBr around the RHS subtree and a phi that merges `false`
// (from the short-circuit path) with the RHS value (from the eval path). The RHS column
// access must NOT appear ahead of the branch.
TEST(LlvmEmitterTest, LogicalAndEmitsShortCircuitCfg)
{
  auto col0 = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  auto lit_a = std::make_shared<dbcompiler::LiteralExpression>(100);
  auto lit_b = std::make_shared<dbcompiler::LiteralExpression>(800);
  auto cmp_a = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::GREATER, col0, lit_a);
  auto cmp_b =
    std::make_shared<dbcompiler::BinaryExpression>(dbcompiler::BinaryOperator::LESS, col0, lit_b);
  dbcompiler::BinaryExpression logical_and{dbcompiler::BinaryOperator::LOGICAL_AND, cmp_a, cmp_b};
  EXPECT_TRUE(emit_and_verify(logical_and));
  auto const text = emit_text(logical_and);
  // Short-circuit CFG: rhs-eval block + merge block + phi i1, no bitwise `and i1`.
  EXPECT_NE(text.find("and_rhs"), std::string::npos);
  EXPECT_NE(text.find("and_merge"), std::string::npos);
  EXPECT_NE(text.find("phi i1"), std::string::npos);
  EXPECT_NE(text.find("br i1"), std::string::npos);
  EXPECT_EQ(text.find("and i1"), std::string::npos);
}

// Symmetric short-circuit shape for OR: CondBr destinations are swapped (true short-
// circuits, false evaluates RHS) and the merge constant is `true`.
TEST(LlvmEmitterTest, LogicalOrEmitsShortCircuitCfg)
{
  auto col0 = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  auto lit_a = std::make_shared<dbcompiler::LiteralExpression>(100);
  auto lit_b = std::make_shared<dbcompiler::LiteralExpression>(800);
  auto cmp_a =
    std::make_shared<dbcompiler::BinaryExpression>(dbcompiler::BinaryOperator::LESS, col0, lit_a);
  auto cmp_b = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::GREATER, col0, lit_b);
  dbcompiler::BinaryExpression logical_or{dbcompiler::BinaryOperator::LOGICAL_OR, cmp_a, cmp_b};
  EXPECT_TRUE(emit_and_verify(logical_or));
  auto const text = emit_text(logical_or);
  EXPECT_NE(text.find("or_rhs"), std::string::npos);
  EXPECT_NE(text.find("or_merge"), std::string::npos);
  EXPECT_NE(text.find("phi i1"), std::string::npos);
  EXPECT_NE(text.find("br i1"), std::string::npos);
  EXPECT_EQ(text.find("or i1"), std::string::npos);
}

// IS NULL on the LHS makes the LHS subtree emit its own CFG (check_validity / no_mask /
// validity_merge). The short-circuit phi's first incoming block must be the LHS's
// terminal block (validity_merge), not the function entry. verifyModule catches a wrong
// predecessor; also assert both CFGs coexist in the emitted IR.
TEST(LlvmEmitterTest, ShortCircuitAndPicksUpIsNullLhsMergeBlock)
{
  auto col_type      = dbcompiler::DataType{dbcompiler::DataType::INT32};
  auto col0_for_null = std::make_shared<dbcompiler::ColumnRefExpression>(0u, col_type);
  auto is_null       = std::make_shared<dbcompiler::UnaryExpression>(
    dbcompiler::UnaryOperator::IS_NOT_NULL, col0_for_null);
  auto col0_for_cmp = std::make_shared<dbcompiler::ColumnRefExpression>(0u, col_type);
  auto lit_0        = std::make_shared<dbcompiler::LiteralExpression>(0);
  auto gt           = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::GREATER, col0_for_cmp, lit_0);
  dbcompiler::BinaryExpression root{dbcompiler::BinaryOperator::LOGICAL_AND, is_null, gt};

  EXPECT_TRUE(emit_and_verify(root, nullable_column_descriptors()));
  auto const text = emit_text(root, nullable_column_descriptors());
  EXPECT_NE(text.find("validity_merge"), std::string::npos);
  EXPECT_NE(text.find("and_merge"), std::string::npos);
}

// Nested short-circuit: (a AND b) OR c. Both subtrees create their own merge CFGs; the
// outer phi must reference the inner AND's merge block as its first predecessor.
TEST(LlvmEmitterTest, NestedShortCircuitVerifies)
{
  auto col_type = dbcompiler::DataType{dbcompiler::DataType::INT32};
  auto col_a    = std::make_shared<dbcompiler::ColumnRefExpression>(0u, col_type);
  auto col_b    = std::make_shared<dbcompiler::ColumnRefExpression>(0u, col_type);
  auto col_c    = std::make_shared<dbcompiler::ColumnRefExpression>(0u, col_type);
  auto lit_1    = std::make_shared<dbcompiler::LiteralExpression>(1);
  auto lit_2    = std::make_shared<dbcompiler::LiteralExpression>(2);
  auto lit_3    = std::make_shared<dbcompiler::LiteralExpression>(3);
  auto cmp_a    = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::GREATER, col_a, lit_1);
  auto cmp_b =
    std::make_shared<dbcompiler::BinaryExpression>(dbcompiler::BinaryOperator::LESS, col_b, lit_2);
  auto cmp_c =
    std::make_shared<dbcompiler::BinaryExpression>(dbcompiler::BinaryOperator::EQUAL, col_c, lit_3);
  auto inner_and = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::LOGICAL_AND, cmp_a, cmp_b);
  dbcompiler::BinaryExpression root{dbcompiler::BinaryOperator::LOGICAL_OR, inner_and, cmp_c};

  EXPECT_TRUE(emit_and_verify(root));
  auto const text = emit_text(root);
  // Both inner AND CFG and outer OR CFG present.
  EXPECT_NE(text.find("and_merge"), std::string::npos);
  EXPECT_NE(text.find("or_merge"), std::string::npos);
}

// ===== UnaryExpression NULL handling =====

TEST(LlvmEmitterTest, IsNullEmitsBranchAndPhi)
{
  // IS NULL on a column should branch on whether the validity slot is null (no-mask fast
  // path) and merge the two outcomes with a phi node.
  auto col0 = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  dbcompiler::UnaryExpression is_null{dbcompiler::UnaryOperator::IS_NULL, col0};
  EXPECT_TRUE(emit_and_verify(is_null, nullable_column_descriptors()));
  auto const text = emit_text(is_null, nullable_column_descriptors());

  EXPECT_NE(text.find("icmp ne ptr"), std::string::npos);    // has_mask check
  EXPECT_NE(text.find("br i1"), std::string::npos);          // conditional branch
  EXPECT_NE(text.find("validity_byte"), std::string::npos);  // mask load
  EXPECT_NE(text.find("phi i1"), std::string::npos);         // merge
  // IS NULL inverts the is_valid result; LLVM lowers Not(x) to xor (x, true).
  EXPECT_NE(text.find("xor i1"), std::string::npos);
}

TEST(LlvmEmitterTest, IsNotNullSkipsTheNegation)
{
  auto col0 = std::make_shared<dbcompiler::ColumnRefExpression>(
    0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  dbcompiler::UnaryExpression is_not_null{dbcompiler::UnaryOperator::IS_NOT_NULL, col0};
  EXPECT_TRUE(emit_and_verify(is_not_null, nullable_column_descriptors()));
  auto const text = emit_text(is_not_null, nullable_column_descriptors());

  // The branch + phi infrastructure is the same as IS NULL.
  EXPECT_NE(text.find("phi i1"), std::string::npos);
  // But no final xor: IS NOT NULL returns the is_valid value directly.
  EXPECT_EQ(text.find("xor i1"), std::string::npos);
}

// A non-nullable column owns no validity slot, so there is no mask to address. The emitter must
// fold the test to a constant instead of indexing the layout with the `no_slot` sentinel, which
// would read the bytes in front of the layout object.
TEST(LlvmEmitterTest, NullTestOnNonNullableColumnFoldsToConstant)
{
  auto col_type = dbcompiler::DataType{dbcompiler::DataType::INT32};
  auto col0     = std::make_shared<dbcompiler::ColumnRefExpression>(0u, col_type);
  dbcompiler::UnaryExpression is_not_null{dbcompiler::UnaryOperator::IS_NOT_NULL, col0};

  EXPECT_TRUE(emit_and_verify(is_not_null, dense_column_descriptors()));
  auto const not_null_text = emit_text(is_not_null, dense_column_descriptors());
  EXPECT_EQ(not_null_text.find("validity"), std::string::npos);
  EXPECT_EQ(not_null_text.find("phi i1"), std::string::npos);
  EXPECT_NE(not_null_text.find("ret i32 1"), std::string::npos);

  auto col0_again = std::make_shared<dbcompiler::ColumnRefExpression>(0u, col_type);
  dbcompiler::UnaryExpression is_null{dbcompiler::UnaryOperator::IS_NULL, col0_again};

  EXPECT_TRUE(emit_and_verify(is_null, dense_column_descriptors()));
  auto const is_null_text = emit_text(is_null, dense_column_descriptors());
  EXPECT_EQ(is_null_text.find("validity"), std::string::npos);
  EXPECT_NE(is_null_text.find("ret i32 0"), std::string::npos);
}

TEST(LlvmEmitterTest, IsNullOnNonColumnExpressionThrows)
{
  // IS NULL on a non-column expression has different SQL semantics (any NULL operand
  // propagates) and is not implemented in v1; the emitter must surface it as a clear
  // exception.
  auto lit       = std::make_shared<dbcompiler::LiteralExpression>(42);
  auto inner_lit = std::make_shared<dbcompiler::LiteralExpression>(0);
  auto add =
    std::make_shared<dbcompiler::BinaryExpression>(dbcompiler::BinaryOperator::ADD, lit, inner_lit);
  dbcompiler::UnaryExpression is_null{dbcompiler::UnaryOperator::IS_NULL, add};
  EXPECT_THROW(emit_text(is_null), dbcompiler::NotImplementedError);
}

TEST(LlvmEmitterTest, EvenRowsPredicateShapeMatchesFilterTest)
{
  // Replicates the (col0 > 100) AND (col0 < 800) shape used in the filter integration tests.
  auto col_type = dbcompiler::DataType{dbcompiler::DataType::INT32};
  auto col0_lhs = std::make_shared<dbcompiler::ColumnRefExpression>(0u, col_type);
  auto lit_100  = std::make_shared<dbcompiler::LiteralExpression>(100);
  auto gt       = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::GREATER, col0_lhs, lit_100);

  auto col0_rhs = std::make_shared<dbcompiler::ColumnRefExpression>(0u, col_type);
  auto lit_800  = std::make_shared<dbcompiler::LiteralExpression>(800);
  auto lt       = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::LESS, col0_rhs, lit_800);

  dbcompiler::BinaryExpression root{dbcompiler::BinaryOperator::LOGICAL_AND, gt, lt};

  EXPECT_TRUE(emit_and_verify(root));
  auto const text = emit_text(root);
  EXPECT_NE(text.find("icmp sgt i32"), std::string::npos);
  EXPECT_NE(text.find("icmp slt i32"), std::string::npos);
  // The AND is short-circuited: a conditional branch + phi merge replaces the bitwise
  // `and i1`. See LogicalAndEmitsShortCircuitCfg for the dedicated CFG-shape assertions.
  EXPECT_NE(text.find("and_merge"), std::string::npos);
  EXPECT_NE(text.find("phi i1"), std::string::npos);

  // Dump the full IR once so the build log records the actual emitter output.
  std::cerr << "\n=== Emitted IR: (col0 > 100) AND (col0 < 800) ===\n" << text << "\n";
}

}  // namespace
