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

#include <dbcompiler/error.hpp>
#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/plan/llvm_emitter.hpp>

#include <gtest/gtest.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/InstrTypes.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/Casting.h>
#include <llvm/Support/raw_ostream.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

/// Emits the predicate IR for `root` and returns it as text.
std::string emit_text(dbcompiler::Expression const& root)
{
  llvm::LLVMContext context;
  dbcompiler::LlvmIrEmitter emitter;
  auto module = emitter.emit(root, context);
  std::string text;
  llvm::raw_string_ostream stream{text};
  module->print(stream, /*AAW=*/nullptr);
  return text;
}

/// Emits and runs llvm::verifyModule. Returns true when the module is well-formed.
/// LLVM's verifyModule has the unusual convention of returning true on FAILURE.
bool emit_and_verify(dbcompiler::Expression const& root)
{
  llvm::LLVMContext context;
  dbcompiler::LlvmIrEmitter emitter;
  auto module = emitter.emit(root, context);
  return !llvm::verifyModule(*module, &llvm::errs());
}

dbcompiler::BinaryExpression make_true_predicate()
{
  auto left  = std::make_shared<dbcompiler::Literal>(1);
  auto right = std::make_shared<dbcompiler::Literal>(1);
  return dbcompiler::BinaryExpression{dbcompiler::BinaryOperator::EQUAL, left, right};
}

dbcompiler::AggregationNode::Aggregate make_sum(dbcompiler::SizeType column_idx, int32_t scale)
{
  using namespace dbcompiler;
  return AggregationNode::Aggregate{
    std::make_shared<ColumnRef>(column_idx, DataType{DataType::DECIMAL64, scale}),
    AggregationNode::AggregateFunction::SUM};
}

dbcompiler::AggregationNode::Aggregate make_avg(dbcompiler::SizeType column_idx, int32_t scale)
{
  using namespace dbcompiler;
  return AggregationNode::Aggregate{
    std::make_shared<ColumnRef>(column_idx, DataType{DataType::DECIMAL64, scale}),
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

// ===== Groupby local-aggregate emission =====

// The emitted init/update modules must be well-formed and use the groupby ABI, whose
// aggregate_update takes (state, columns, row_idx) -- state first, unlike the reduce ABI.
TEST(LlvmEmitterTest, GroupbyLocalAggregateVerifiesAndUsesGroupbyAbi)
{
  using namespace dbcompiler;
  std::vector<AggregationNode::Aggregate> aggregates{
    make_sum(2, 2), make_avg(2, 2), make_count_star()};
  LlvmIrEmitter emitter;
  llvm::LLVMContext context;
  auto module = emitter.emit_groupby_local_aggregate_module(aggregates, context);

  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));

  auto* init = module->getFunction("aggregate_init");
  ASSERT_NE(init, nullptr);
  EXPECT_EQ(init->arg_size(), 1u);

  auto* update = module->getFunction("aggregate_update");
  ASSERT_NE(update, nullptr);
  ASSERT_EQ(update->arg_size(), 3u);
  EXPECT_EQ(update->getArg(0)->getName().str(), "state");
  EXPECT_EQ(update->getArg(1)->getName().str(), "columns");
  EXPECT_EQ(update->getArg(2)->getName().str(), "row_idx");
}

// SUM(x) and AVG(x) share one sum partial; AVG adds the count partial. The reported state size
// and partial column types reflect that 2-slot shared layout.
TEST(LlvmEmitterTest, GroupbyLocalAggregateReportsSharedStateSizeAndPartialTypes)
{
  using namespace dbcompiler;
  std::vector<AggregationNode::Aggregate> aggregates{make_sum(2, 2), make_avg(2, 2)};
  LlvmIrEmitter emitter;
  auto const bitcode = emitter.emit_groupby_local_aggregate(aggregates);

  EXPECT_EQ(bitcode.state_size, static_cast<SizeType>(2 * sizeof(int64_t)));
  ASSERT_EQ(bitcode.partial_column_types.size(), 2u);
  EXPECT_EQ(bitcode.partial_column_types[0].type_id(), DataType::DECIMAL64);  // sum(col2)
  EXPECT_EQ(bitcode.partial_column_types[0].scale(), 2);
  EXPECT_EQ(bitcode.partial_column_types[1].type_id(), DataType::INT64);  // count
  EXPECT_FALSE(bitcode.aggregate_source.bitcode.empty());
}

// The global update merges each shared partial exactly once (one atomicrmw per partial), reading
// the partial columns that follow the key columns in the local output, with the groupby ABI.
TEST(LlvmEmitterTest, GroupbyGlobalAggregateMergesEachPartialOnce)
{
  using namespace dbcompiler;
  // sum(col2) + avg(col2) + count(*) collapse to 2 shared partials (one sum, one count).
  std::vector<AggregationNode::Aggregate> aggregates{
    make_sum(2, 2), make_avg(2, 2), make_count_star()};
  LlvmIrEmitter emitter;
  llvm::LLVMContext context;
  auto module =
    emitter.emit_groupby_global_aggregate_module(aggregates, /*num_key_columns=*/2, context);

  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));

  auto* update = module->getFunction("aggregate_update");
  ASSERT_NE(update, nullptr);
  ASSERT_EQ(update->arg_size(), 3u);
  EXPECT_EQ(update->getArg(0)->getName().str(), "state");
  EXPECT_EQ(update->getArg(1)->getName().str(), "columns");
  EXPECT_EQ(update->getArg(2)->getName().str(), "row_idx");

  int atomic_adds = 0;
  for (auto& block : *update) {
    for (auto& inst : block) {
      if (llvm::isa<llvm::AtomicRMWInst>(inst)) { ++atomic_adds; }
    }
  }
  EXPECT_EQ(atomic_adds, 2);

  auto const bitcode = emitter.emit_groupby_global_aggregate(aggregates, /*num_key_columns=*/2);
  EXPECT_EQ(bitcode.state_size, static_cast<SizeType>(2 * sizeof(int64_t)));
  ASSERT_EQ(bitcode.partial_column_types.size(), 2u);
}

// ===== Groupby key comparator (fixed-width) =====

// row_equal over two fixed-width keys: well-formed, returns i1 with the cross-chunk ABI (distinct
// lhs/rhs column arrays), and emits one equality compare per key column.
TEST(LlvmEmitterTest, GroupbyRowEqualFixedWidthKeys)
{
  using namespace dbcompiler;
  std::vector<std::shared_ptr<Expression const>> keys{
    std::make_shared<ColumnRef>(0u, DataType{DataType::INT32}),
    std::make_shared<ColumnRef>(1u, DataType{DataType::INT32})};
  LlvmIrEmitter emitter;
  llvm::LLVMContext context;
  auto module = emitter.emit_groupby_row_equal_module(keys, context);

  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));

  auto* row_equal = module->getFunction("row_equal");
  ASSERT_NE(row_equal, nullptr);
  EXPECT_TRUE(row_equal->getReturnType()->isIntegerTy(1));
  ASSERT_EQ(row_equal->arg_size(), 4u);
  EXPECT_EQ(row_equal->getArg(0)->getName().str(), "lhs_columns");
  EXPECT_EQ(row_equal->getArg(1)->getName().str(), "lhs_row_idx");
  EXPECT_EQ(row_equal->getArg(2)->getName().str(), "rhs_columns");
  EXPECT_EQ(row_equal->getArg(3)->getName().str(), "rhs_row_idx");

  int eq_compares = 0;
  for (auto& block : *row_equal) {
    for (auto& inst : block) {
      if (auto* cmp = llvm::dyn_cast<llvm::ICmpInst>(&inst)) {
        if (cmp->getPredicate() == llvm::CmpInst::ICMP_EQ) { ++eq_compares; }
      }
    }
  }
  EXPECT_EQ(eq_compares, 2);
}

// Derived (non-ColumnRef) keys are rejected for now.
TEST(LlvmEmitterTest, GroupbyRowEqualRejectsNonColumnRefKey)
{
  using namespace dbcompiler;
  auto col   = std::make_shared<ColumnRef>(0u, DataType{DataType::INT32});
  auto lit   = std::make_shared<Literal>(1);
  auto added = std::make_shared<BinaryExpression>(BinaryOperator::ADD, col, lit);
  std::vector<std::shared_ptr<Expression const>> keys{added};
  LlvmIrEmitter emitter;
  llvm::LLVMContext context;
  EXPECT_THROW((void)emitter.emit_groupby_row_equal_module(keys, context),
               dbcompiler::NotImplementedError);
}

// row_hash over a mix of 32- and 64-bit fixed-width keys: well-formed, returns i32 with the
// (columns, row_idx) ABI, and emits the xxHash32 mixing (multiplies) for both key widths.
TEST(LlvmEmitterTest, GroupbyRowHashFixedWidthKeys)
{
  using namespace dbcompiler;
  std::vector<std::shared_ptr<Expression const>> keys{
    std::make_shared<ColumnRef>(0u, DataType{DataType::INT32}),
    std::make_shared<ColumnRef>(1u, DataType{DataType::DECIMAL64, 2})};  // i64-storage key
  LlvmIrEmitter emitter;
  llvm::LLVMContext context;
  auto module = emitter.emit_groupby_row_hash_module(keys, context);

  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));

  auto* row_hash = module->getFunction("row_hash");
  ASSERT_NE(row_hash, nullptr);
  EXPECT_TRUE(row_hash->getReturnType()->isIntegerTy(32));
  ASSERT_EQ(row_hash->arg_size(), 2u);
  EXPECT_EQ(row_hash->getArg(0)->getName().str(), "columns");
  EXPECT_EQ(row_hash->getArg(1)->getName().str(), "row_idx");

  // xxHash32 mixing emits several i32 multiplies; presence confirms the hasher body was built.
  int multiplies = 0;
  for (auto& block : *row_hash) {
    for (auto& inst : block) {
      if (inst.getOpcode() == llvm::Instruction::Mul) { ++multiplies; }
    }
  }
  EXPECT_GT(multiplies, 0);
}

// ===== Groupby key codegen (string) =====

// String row_equal (Q1-style two string keys): the hand-built CFG -- length guard, short masked-
// word compare, and the long varlen 4-byte-word loop -- must verify, and delegate to the internal
// string-equality helper.
TEST(LlvmEmitterTest, GroupbyStringRowEqualVerifies)
{
  using namespace dbcompiler;
  std::vector<std::shared_ptr<Expression const>> keys{
    std::make_shared<ColumnRef>(0u, DataType{DataType::STRING}),
    std::make_shared<ColumnRef>(1u, DataType{DataType::STRING})};
  LlvmIrEmitter emitter;
  llvm::LLVMContext context;
  auto module = emitter.emit_groupby_row_equal_module(keys, context);

  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
  EXPECT_NE(module->getFunction("row_equal"), nullptr);
  ASSERT_NE(module->getFunction("dbc_string_key_equal"), nullptr);
  EXPECT_TRUE(module->getFunction("dbc_string_key_equal")->hasInternalLinkage());
}

// String row_hash: short word-as-u64 path + long varlen word-folding loop; must verify and use the
// internal string-hash helper.
TEST(LlvmEmitterTest, GroupbyStringRowHashVerifies)
{
  using namespace dbcompiler;
  std::vector<std::shared_ptr<Expression const>> keys{
    std::make_shared<ColumnRef>(0u, DataType{DataType::STRING}),
    std::make_shared<ColumnRef>(1u, DataType{DataType::STRING})};
  LlvmIrEmitter emitter;
  llvm::LLVMContext context;
  auto module = emitter.emit_groupby_row_hash_module(keys, context);

  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
  EXPECT_NE(module->getFunction("row_hash"), nullptr);
  ASSERT_NE(module->getFunction("dbc_string_key_hash"), nullptr);
}

// Mixed string + fixed-width keys exercise both per-key paths inside one comparator/hasher.
TEST(LlvmEmitterTest, GroupbyMixedStringAndFixedWidthKeysVerify)
{
  using namespace dbcompiler;
  std::vector<std::shared_ptr<Expression const>> keys{
    std::make_shared<ColumnRef>(0u, DataType{DataType::STRING}),
    std::make_shared<ColumnRef>(2u, DataType{DataType::INT64})};
  LlvmIrEmitter emitter;
  llvm::LLVMContext context;
  auto equal_module = emitter.emit_groupby_row_equal_module(keys, context);
  auto hash_module  = emitter.emit_groupby_row_hash_module(keys, context);
  EXPECT_FALSE(llvm::verifyModule(*equal_module, &llvm::errs()));
  EXPECT_FALSE(llvm::verifyModule(*hash_module, &llvm::errs()));
}

// ===== Groupby extract =====

namespace {
// Two string keys + a SUM/AVG/COUNT mix: partials = {sum(c2), sum(c3), count, sum(c4)} = 4;
// outputs = {sum, sum, avg, avg, count} = 5; AVGs = 2.
std::vector<std::shared_ptr<dbcompiler::Expression const>> extract_keys()
{
  using namespace dbcompiler;
  return {std::make_shared<ColumnRef>(0u, DataType{DataType::STRING}),
          std::make_shared<ColumnRef>(1u, DataType{DataType::STRING})};
}
std::vector<dbcompiler::AggregationNode::Aggregate> extract_aggregates()
{ return {make_sum(2, 2), make_sum(3, 2), make_avg(2, 2), make_avg(4, 2), make_count_star()}; }
template <typename Pred>
int count_insts(llvm::Function& func, Pred pred)
{
  int n = 0;
  for (auto& block : func) {
    for (auto& inst : block) {
      if (pred(inst)) { ++n; }
    }
  }
  return n;
}
int count_opcode(llvm::Function& func, unsigned opcode)
{
  return count_insts(func, [&](llvm::Instruction& i) { return i.getOpcode() == opcode; });
}
// Collects, sorted, the constant byte offsets of every GEP rooted at `base` -- i.e. which output
// columns the function writes into (each store goes through `output_columns[4*col + 0]`).
std::vector<int64_t> column_offsets(llvm::Function& func, llvm::Value* base)
{
  std::vector<int64_t> offsets;
  for (auto& block : func) {
    for (auto& inst : block) {
      auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&inst);
      if (gep != nullptr && gep->getPointerOperand() == base && gep->hasAllConstantIndices()) {
        offsets.push_back(llvm::cast<llvm::ConstantInt>(gep->getOperand(1))->getSExtValue());
      }
    }
  }
  std::sort(offsets.begin(), offsets.end());
  return offsets;
}
}  // namespace

// Local extract: verifies, uses the 6-arg extract ABI, and writes one row = keys + every partial
// slot (2 string keys + 4 partials = 6 column stores).
TEST(LlvmEmitterTest, GroupbyLocalExtractWritesKeysAndPartials)
{
  using namespace dbcompiler;
  LlvmIrEmitter emitter;
  llvm::LLVMContext context;
  auto module =
    emitter.emit_groupby_local_extract_module(extract_keys(), extract_aggregates(), context);

  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
  auto* extract = module->getFunction("aggregate_extract");
  ASSERT_NE(extract, nullptr);
  ASSERT_EQ(extract->arg_size(), 6u);
  EXPECT_EQ(extract->getArg(0)->getName().str(), "input_columns");
  EXPECT_EQ(extract->getArg(2)->getName().str(), "state");
  EXPECT_EQ(extract->getArg(3)->getName().str(), "output_columns");
  EXPECT_EQ(extract->getArg(5)->getName().str(), "chunk_idx");

  int const stores =
    count_insts(*extract, [](llvm::Instruction& i) { return llvm::isa<llvm::StoreInst>(i); });
  EXPECT_EQ(stores, 2 + 4);  // keys + partials

  // Each write targets a distinct output column 0,1,..,5 -> byte offsets 0,4,8,12,16,20.
  EXPECT_EQ(column_offsets(*extract, extract->getArg(3)),
            (std::vector<int64_t>{0, 4, 8, 12, 16, 20}));
  // Local copies the StringView word verbatim -- no (chunk,row) reference construction.
  EXPECT_EQ(count_opcode(*extract, llvm::Instruction::Shl), 0);
}

// Global extract: writes keys + final values; the two AVG outputs each emit one floor division.
TEST(LlvmEmitterTest, GroupbyGlobalExtractWritesFinalsWithAvgDivide)
{
  using namespace dbcompiler;
  LlvmIrEmitter emitter;
  llvm::LLVMContext context;
  auto module =
    emitter.emit_groupby_global_extract_module(extract_keys(), extract_aggregates(), context);

  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
  auto* extract = module->getFunction("aggregate_extract");
  ASSERT_NE(extract, nullptr);

  int const stores =
    count_insts(*extract, [](llvm::Instruction& i) { return llvm::isa<llvm::StoreInst>(i); });
  EXPECT_EQ(stores, 2 + 5);  // keys + outputs

  int const divides = count_opcode(*extract, llvm::Instruction::SDiv);
  EXPECT_EQ(divides, 2);  // one per AVG

  // Each write targets a distinct output column 0,1,..,6 -> byte offsets 0,4,8,12,16,20,24.
  EXPECT_EQ(column_offsets(*extract, extract->getArg(3)),
            (std::vector<int64_t>{0, 4, 8, 12, 16, 20, 24}));
  // Both string keys are written as (chunk_idx | row << 16) references -> one shl-by-16 each.
  EXPECT_EQ(count_opcode(*extract, llvm::Instruction::Shl), 2);
}

// ===== Groupby assembly (one module per phase + metadata) =====

namespace {
bool has_all_groupby_symbols(llvm::Module& module)
{
  for (char const* name :
       {"row_hash", "row_equal", "aggregate_init", "aggregate_update", "aggregate_extract"}) {
    if (module.getFunction(name) == nullptr) { return false; }
  }
  return true;
}
}  // namespace

// The local-phase module carries all five groupby symbols and verifies as one unit.
TEST(LlvmEmitterTest, GroupbyLocalAssemblyHasAllFiveSymbols)
{
  using namespace dbcompiler;
  LlvmIrEmitter emitter;
  llvm::LLVMContext context;
  auto module = emitter.emit_local_groupby_module(extract_keys(), extract_aggregates(), context);
  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
  EXPECT_TRUE(has_all_groupby_symbols(*module));
}

TEST(LlvmEmitterTest, GroupbyGlobalAssemblyHasAllFiveSymbols)
{
  using namespace dbcompiler;
  LlvmIrEmitter emitter;
  llvm::LLVMContext context;
  auto module = emitter.emit_global_groupby_module(extract_keys(), extract_aggregates(), context);
  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
  EXPECT_TRUE(has_all_groupby_symbols(*module));
}

// Local assembly reports the operator metadata: state size, key mapping/types, partial columns,
// and a fused filter when a predicate is given.
TEST(LlvmEmitterTest, GroupbyLocalAssemblyMetadata)
{
  using namespace dbcompiler;
  LlvmIrEmitter emitter;
  auto predicate    = make_true_predicate();
  auto const result = emitter.emit_local_groupby(&predicate, extract_keys(), extract_aggregates());

  EXPECT_TRUE(result.has_filter);
  EXPECT_FALSE(result.filter_source.bitcode.empty());
  EXPECT_FALSE(result.groupby_source.bitcode.empty());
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
  auto const unfiltered = emitter.emit_local_groupby(nullptr, extract_keys(), extract_aggregates());
  EXPECT_FALSE(unfiltered.has_filter);
}

// Global assembly reports the final output columns (one per output aggregate) and key metadata.
TEST(LlvmEmitterTest, GroupbyGlobalAssemblyMetadata)
{
  using namespace dbcompiler;
  LlvmIrEmitter emitter;
  auto const result = emitter.emit_global_groupby(extract_keys(), extract_aggregates());

  EXPECT_FALSE(result.groupby_source.bitcode.empty());
  EXPECT_EQ(result.state_size, static_cast<SizeType>(4 * sizeof(int64_t)));
  EXPECT_EQ(result.key_input_column_indices, (std::vector<SizeType>{0u, 1u}));

  // Finals = {sum(dec2), sum(dec2), avg(dec2), avg(dec2), count(i64)}.
  ASSERT_EQ(result.final_column_types.size(), 5u);
  expect_decimal(result.final_column_types[0], 2);
  expect_decimal(result.final_column_types[2], 2);  // avg keeps numerator scale
  EXPECT_EQ(result.final_column_types[4].type_id(), DataType::INT64);
}

// Global phase reads the local output (keys ++ partials), so keys map to positions 0..num_keys-1,
// NOT their original scan columns. With non-contiguous keys {col 8, col 3}, local metadata keeps
// the originals while global remaps to {0, 1}, and global row_equal reads columns 0/1 (byte
// offsets 0/4), never 8/3.
TEST(LlvmEmitterTest, GroupbyGlobalRemapsKeysToLocalOutputPositions)
{
  using namespace dbcompiler;
  std::vector<std::shared_ptr<Expression const>> keys{
    std::make_shared<ColumnRef>(8u, DataType{DataType::INT32}),
    std::make_shared<ColumnRef>(3u, DataType{DataType::INT32})};
  std::vector<AggregationNode::Aggregate> aggregates{make_sum(2, 2), make_count_star()};
  LlvmIrEmitter emitter;

  // Local reads the scan, so it keeps the original column indices.
  auto const local = emitter.emit_local_groupby(nullptr, keys, aggregates);
  EXPECT_EQ(local.key_input_column_indices, (std::vector<SizeType>{8u, 3u}));

  // Global reads the local output, so keys are remapped to positions 0,1.
  auto const global = emitter.emit_global_groupby(keys, aggregates);
  EXPECT_EQ(global.key_input_column_indices, (std::vector<SizeType>{0u, 1u}));

  // And the emitted global row_equal loads key columns at the remapped positions (byte offsets
  // 0 and 4), not the original 8 (offset 32) / 3 (offset 12).
  llvm::LLVMContext context;
  auto module     = emitter.emit_global_groupby_module(keys, aggregates, context);
  auto* row_equal = module->getFunction("row_equal");
  ASSERT_NE(row_equal, nullptr);
  EXPECT_EQ(column_offsets(*row_equal, row_equal->getArg(0)), (std::vector<int64_t>{0, 4}));
}

// Nullable keys are rejected (their NULL sentinel would collide with valid key values); null-aware
// grouping is a separate feature.
TEST(LlvmEmitterTest, GroupbyRejectsNullableKey)
{
  using namespace dbcompiler;
  std::vector<std::shared_ptr<Expression const>> keys{
    std::make_shared<ColumnRef>(0u, DataType{DataType::STRING, /*nullable=*/true})};
  LlvmIrEmitter emitter;
  llvm::LLVMContext context;
  EXPECT_THROW((void)emitter.emit_groupby_row_equal_module(keys, context),
               dbcompiler::NotImplementedError);
  EXPECT_THROW((void)emitter.emit_groupby_row_hash_module(keys, context),
               dbcompiler::NotImplementedError);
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
  // Under opaque pointers (LLVM 15+) the columns parameter prints as `ptr`, not `i8**`.
  EXPECT_NE(text.find("ptr %columns"), std::string::npos);
  EXPECT_NE(text.find("define i1"), std::string::npos);  // return type
}

// ===== Predicate root validation =====

TEST(LlvmEmitterTest, RejectsLiteralRoot)
{
  dbcompiler::Literal lit{0};
  EXPECT_THROW(emit_text(lit), dbcompiler::LogicError);
}

TEST(LlvmEmitterTest, RejectsColumnRefRoot)
{
  dbcompiler::ColumnRef col{0u, dbcompiler::DataType{dbcompiler::DataType::INT32}};
  EXPECT_THROW(emit_text(col), dbcompiler::LogicError);
}

TEST(LlvmEmitterTest, RejectsArithmeticRoot)
{
  auto left  = std::make_shared<dbcompiler::Literal>(10);
  auto right = std::make_shared<dbcompiler::Literal>(20);
  dbcompiler::BinaryExpression op{dbcompiler::BinaryOperator::ADD, left, right};
  EXPECT_THROW(emit_text(op), dbcompiler::LogicError);
}

// ===== Constant-folded paths (IRBuilder's default ConstantFolder collapses these) =====

TEST(LlvmEmitterTest, ConstantComparisonFoldsToTrue)
{
  auto left  = std::make_shared<dbcompiler::Literal>(10);
  auto right = std::make_shared<dbcompiler::Literal>(20);
  dbcompiler::BinaryExpression op{dbcompiler::BinaryOperator::LESS, left, right};
  EXPECT_TRUE(emit_and_verify(op));
  auto const text = emit_text(op);
  EXPECT_NE(text.find("ret i1 true"), std::string::npos);
}

// ===== Non-folded paths (column accesses depend on runtime args) =====

TEST(LlvmEmitterTest, ColumnComparisonEmitsGepLoadChain)
{
  auto col0 =
    std::make_shared<dbcompiler::ColumnRef>(0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  auto lit_100 = std::make_shared<dbcompiler::Literal>(100);
  dbcompiler::BinaryExpression op{dbcompiler::BinaryOperator::GREATER, col0, lit_100};
  EXPECT_TRUE(emit_and_verify(op));
  auto const text = emit_text(op);
  // The columns/row_idx args are not constants, so the access chain survives folding.
  EXPECT_NE(text.find("getelementptr"), std::string::npos);
  EXPECT_NE(text.find("load"), std::string::npos);
  EXPECT_NE(text.find("icmp sgt i32"), std::string::npos);
}

TEST(LlvmEmitterTest, BoolColumnRefRootStillRejectedUntilBoolLoadsAreImplemented)
{
  dbcompiler::ColumnRef bool_col{0u, dbcompiler::DataType{dbcompiler::DataType::BOOL}};
  EXPECT_THROW(emit_text(bool_col), dbcompiler::NotImplementedError);
}

// INT64 column comparison: load + literal materialize at i64 width, icmp is i64.
TEST(LlvmEmitterTest, Int64ColumnRefAndLiteralEmitI64LoadAndIcmp)
{
  auto col0 =
    std::make_shared<dbcompiler::ColumnRef>(0u, dbcompiler::DataType{dbcompiler::DataType::INT64});
  auto lit = std::make_shared<dbcompiler::Literal>(dbcompiler::Literal::int64(1000));
  dbcompiler::BinaryExpression op{dbcompiler::BinaryOperator::GREATER, col0, lit};
  EXPECT_TRUE(emit_and_verify(op));
  auto const text = emit_text(op);
  EXPECT_NE(text.find("load i64"), std::string::npos);
  EXPECT_NE(text.find("icmp sgt i64"), std::string::npos);
  // No accidental i32 narrowing on the column-access chain.
  EXPECT_EQ(text.find("load i32"), std::string::npos);
}

// DATE is stored as int32 days since epoch, so the load + icmp run on i32 even though
// the AST type is DATE. The Literal::date factory also materializes as an i32 constant.
TEST(LlvmEmitterTest, DateColumnAndLiteralEmitI32LoadAndIcmp)
{
  auto col0 =
    std::make_shared<dbcompiler::ColumnRef>(0u, dbcompiler::DataType{dbcompiler::DataType::DATE});
  auto lit = std::make_shared<dbcompiler::Literal>(dbcompiler::Literal::date(8766));
  dbcompiler::BinaryExpression op{dbcompiler::BinaryOperator::GREATER_EQUAL, col0, lit};
  EXPECT_TRUE(emit_and_verify(op));
  auto const text = emit_text(op);
  EXPECT_NE(text.find("load i32"), std::string::npos);
  EXPECT_NE(text.find("icmp sge i32"), std::string::npos);
}

// DECIMAL64 is i64 in IR; the scale is purely a type-system concept and never appears
// in the IR. A column comparison emits the same load + icmp shape as INT64.
TEST(LlvmEmitterTest, Decimal64ColumnAndLiteralEmitI64LoadAndIcmp)
{
  auto col0 = std::make_shared<dbcompiler::ColumnRef>(
    0u, dbcompiler::DataType{dbcompiler::DataType::DECIMAL64, 2});
  auto lit = std::make_shared<dbcompiler::Literal>(dbcompiler::Literal::decimal64(2400, 2));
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
  auto extprice = std::make_shared<dbcompiler::ColumnRef>(
    0u, dbcompiler::DataType{dbcompiler::DataType::DECIMAL64, 2});
  auto discount = std::make_shared<dbcompiler::ColumnRef>(
    1u, dbcompiler::DataType{dbcompiler::DataType::DECIMAL64, 2});
  auto mul = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::MUL, extprice, discount);
  EXPECT_EQ(mul->type(), dbcompiler::DataType(dbcompiler::DataType::DECIMAL64, 4));

  // The emitter rejects non-BOOL roots, so wrap the multiply in a comparison against zero
  // (scale=4 to match the multiply's result type).
  auto zero = std::make_shared<dbcompiler::Literal>(dbcompiler::Literal::decimal64(0, 4));
  dbcompiler::BinaryExpression predicate{dbcompiler::BinaryOperator::GREATER, mul, zero};
  EXPECT_TRUE(emit_and_verify(predicate));
  auto const text = emit_text(predicate);
  EXPECT_NE(text.find("mul i64"), std::string::npos);
  EXPECT_NE(text.find("icmp sgt i64"), std::string::npos);
}

// Each arithmetic op produces the correct i64 opcode under an INT64 ColumnRef. Mirrors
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
    auto col   = std::make_shared<dbcompiler::ColumnRef>(0u, col_type);
    auto lit   = std::make_shared<dbcompiler::Literal>(dbcompiler::Literal::int64(7));
    auto arith = std::make_shared<dbcompiler::BinaryExpression>(c.op, col, lit);
    auto zero  = std::make_shared<dbcompiler::Literal>(dbcompiler::Literal::int64(0));
    dbcompiler::BinaryExpression predicate{dbcompiler::BinaryOperator::GREATER, arith, zero};
    auto const text = emit_text(predicate);
    EXPECT_NE(text.find(c.expected_opcode), std::string::npos)
      << "Operator " << static_cast<int>(c.op) << " did not emit " << c.expected_opcode;
  }
}

TEST(LlvmEmitterTest, NonBoolColumnRefRootFailsPredicateValidation)
{
  dbcompiler::ColumnRef int64_col{0u, dbcompiler::DataType{dbcompiler::DataType::INT64}};
  EXPECT_THROW(emit_text(int64_col), dbcompiler::LogicError);
}

TEST(LlvmEmitterTest, ComparisonOnColumnEmitsSignedIcmp)
{
  auto col0 =
    std::make_shared<dbcompiler::ColumnRef>(0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  auto lit_100 = std::make_shared<dbcompiler::Literal>(100);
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
    auto col = std::make_shared<dbcompiler::ColumnRef>(0u, col_type);
    auto lit = std::make_shared<dbcompiler::Literal>(7);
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
    auto col        = std::make_shared<dbcompiler::ColumnRef>(0u, col_type);
    auto lit        = std::make_shared<dbcompiler::Literal>(7);
    auto arithmetic = std::make_shared<dbcompiler::BinaryExpression>(c.op, col, lit);
    auto zero       = std::make_shared<dbcompiler::Literal>(0);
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
  auto col0 =
    std::make_shared<dbcompiler::ColumnRef>(0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  auto lit_a = std::make_shared<dbcompiler::Literal>(100);
  auto lit_b = std::make_shared<dbcompiler::Literal>(800);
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
  auto col0 =
    std::make_shared<dbcompiler::ColumnRef>(0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  auto lit_a = std::make_shared<dbcompiler::Literal>(100);
  auto lit_b = std::make_shared<dbcompiler::Literal>(800);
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
  auto col0_for_null = std::make_shared<dbcompiler::ColumnRef>(0u, col_type);
  auto is_null       = std::make_shared<dbcompiler::UnaryExpression>(
    dbcompiler::UnaryOperator::IS_NOT_NULL, col0_for_null);
  auto col0_for_cmp = std::make_shared<dbcompiler::ColumnRef>(0u, col_type);
  auto lit_0        = std::make_shared<dbcompiler::Literal>(0);
  auto gt           = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::GREATER, col0_for_cmp, lit_0);
  dbcompiler::BinaryExpression root{dbcompiler::BinaryOperator::LOGICAL_AND, is_null, gt};

  EXPECT_TRUE(emit_and_verify(root));
  auto const text = emit_text(root);
  EXPECT_NE(text.find("validity_merge"), std::string::npos);
  EXPECT_NE(text.find("and_merge"), std::string::npos);
}

// Nested short-circuit: (a AND b) OR c. Both subtrees create their own merge CFGs; the
// outer phi must reference the inner AND's merge block as its first predecessor.
TEST(LlvmEmitterTest, NestedShortCircuitVerifies)
{
  auto col_type = dbcompiler::DataType{dbcompiler::DataType::INT32};
  auto col_a    = std::make_shared<dbcompiler::ColumnRef>(0u, col_type);
  auto col_b    = std::make_shared<dbcompiler::ColumnRef>(0u, col_type);
  auto col_c    = std::make_shared<dbcompiler::ColumnRef>(0u, col_type);
  auto lit_1    = std::make_shared<dbcompiler::Literal>(1);
  auto lit_2    = std::make_shared<dbcompiler::Literal>(2);
  auto lit_3    = std::make_shared<dbcompiler::Literal>(3);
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
  auto col0 =
    std::make_shared<dbcompiler::ColumnRef>(0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  dbcompiler::UnaryExpression is_null{dbcompiler::UnaryOperator::IS_NULL, col0};
  EXPECT_TRUE(emit_and_verify(is_null));
  auto const text = emit_text(is_null);

  EXPECT_NE(text.find("icmp ne ptr"), std::string::npos);    // has_mask check
  EXPECT_NE(text.find("br i1"), std::string::npos);          // conditional branch
  EXPECT_NE(text.find("validity_byte"), std::string::npos);  // mask load
  EXPECT_NE(text.find("phi i1"), std::string::npos);         // merge
  // IS NULL inverts the is_valid result; LLVM lowers Not(x) to xor (x, true).
  EXPECT_NE(text.find("xor i1"), std::string::npos);
}

TEST(LlvmEmitterTest, IsNotNullSkipsTheNegation)
{
  auto col0 =
    std::make_shared<dbcompiler::ColumnRef>(0u, dbcompiler::DataType{dbcompiler::DataType::INT32});
  dbcompiler::UnaryExpression is_not_null{dbcompiler::UnaryOperator::IS_NOT_NULL, col0};
  EXPECT_TRUE(emit_and_verify(is_not_null));
  auto const text = emit_text(is_not_null);

  // The branch + phi infrastructure is the same as IS NULL.
  EXPECT_NE(text.find("phi i1"), std::string::npos);
  // But no final xor: IS NOT NULL returns the is_valid value directly.
  EXPECT_EQ(text.find("xor i1"), std::string::npos);
}

TEST(LlvmEmitterTest, IsNullOnNonColumnExpressionThrows)
{
  // IS NULL on a non-column expression has different SQL semantics (any NULL operand
  // propagates) and is not implemented in v1; the emitter must surface it as a clear
  // exception.
  auto lit       = std::make_shared<dbcompiler::Literal>(42);
  auto inner_lit = std::make_shared<dbcompiler::Literal>(0);
  auto add =
    std::make_shared<dbcompiler::BinaryExpression>(dbcompiler::BinaryOperator::ADD, lit, inner_lit);
  dbcompiler::UnaryExpression is_null{dbcompiler::UnaryOperator::IS_NULL, add};
  EXPECT_THROW(emit_text(is_null), dbcompiler::NotImplementedError);
}

TEST(LlvmEmitterTest, EvenRowsPredicateShapeMatchesFilterTest)
{
  // Replicates the (col0 > 100) AND (col0 < 800) shape used in the filter integration tests.
  auto col_type = dbcompiler::DataType{dbcompiler::DataType::INT32};
  auto col0_lhs = std::make_shared<dbcompiler::ColumnRef>(0u, col_type);
  auto lit_100  = std::make_shared<dbcompiler::Literal>(100);
  auto gt       = std::make_shared<dbcompiler::BinaryExpression>(
    dbcompiler::BinaryOperator::GREATER, col0_lhs, lit_100);

  auto col0_rhs = std::make_shared<dbcompiler::ColumnRef>(0u, col_type);
  auto lit_800  = std::make_shared<dbcompiler::Literal>(800);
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
