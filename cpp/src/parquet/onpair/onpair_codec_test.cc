// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "parquet/exception.h"
#include "parquet/onpair/onpair.h"
#include "parquet/onpair/test_util.h"

namespace parquet::onpair {
namespace {

using test::Rows;

std::string AsString(const uint8_t* data, size_t size) {
  return std::string(reinterpret_cast<const char*>(data), size);
}

std::string AsString(const std::vector<uint8_t>& bytes) {
  return AsString(bytes.data(), bytes.size());
}

std::string DecodeColumn(const Column& col) {
  std::vector<uint8_t> out(DecodedLen(col) + kDecodePadding);
  const size_t n = DecompressInto(col, out.data(), out.size());
  return AsString(out.data(), n);
}

std::vector<uint8_t> PackCodes(const uint16_t* codes, size_t n, size_t width) {
  const std::vector<uint32_t> wide(codes, codes + n);
  return PackValues(wide.data(), wide.size(), width);
}

std::vector<uint8_t> PackCodes(const Column& col, size_t width) {
  return PackCodes(col.codes.data(), col.codes.size(), width);
}

Column CompressAtBudget(const Rows& rows, uint8_t bits, bool prune_absent_literals) {
  Config config;
  config.max_dict_bits = bits;
  config.prune_absent_literals = prune_absent_literals;
  return test::Compress(rows, config);
}

// Decodes the column from its packed codes, then every 64th row from its own codes
// alone. The second part fails if a code stops standing for exactly one token.
void ExpectPackedRoundTrip(const Rows& rows, const Column& col) {
  const size_t width = CodeWidth(col.dict.num_tokens());
  const std::vector<uint8_t> packed = PackCodes(col, width);
  std::vector<uint8_t> out(rows.bytes.size() + kDecodePadding + 64, 0xAA);
  const size_t n = DecompressPacked(col.dict, packed.data(), packed.size(),
                                    col.codes.size(), width, out.data(), out.size());
  ASSERT_EQ(n, rows.bytes.size());
  EXPECT_EQ(AsString(out.data(), n), AsString(rows.bytes));

  const size_t step = std::max<size_t>(col.num_rows() / 64, 1);
  for (size_t r = 0; r < col.num_rows(); r += step) {
    const size_t first = col.row_offsets[r];
    const size_t num_codes = col.row_offsets[r + 1] - first;
    if (num_codes == 0) continue;
    const std::vector<uint8_t> row_packed =
        PackCodes(col.codes.data() + first, num_codes, width);
    const size_t row_len = rows.offsets[r + 1] - rows.offsets[r];
    std::vector<uint8_t> row(row_len + kDecodePadding + 64, 0xBB);
    const size_t got = DecompressPacked(col.dict, row_packed.data(), row_packed.size(),
                                        num_codes, width, row.data(), row.size());
    EXPECT_EQ(AsString(row.data(), got),
              AsString(rows.bytes.data() + rows.offsets[r], row_len))
        << "row " << r;
  }
}

std::vector<std::string> SyntheticUrls(size_t n) {
  const char* hosts[] = {"https://www.yandex.ru", "https://www.google.com",
                         "https://news.ycombinator.com", "http://m.yandex.ru",
                         "ftp://files.example.com"};
  const char* paths[] = {"/", "/search?q=", "/api/v1/data", "/blog/post-", "/users/"};
  std::vector<std::string> out;
  uint64_t x = 0x9E3779B97F4A7C15ull;
  for (size_t i = 0; i < n; ++i) {
    x += 0x9E3779B97F4A7C15ull;
    std::string s = hosts[x % 5];
    s += paths[(x >> 16) % 5];
    s += std::to_string(static_cast<uint16_t>(x >> 48));
    out.push_back(std::move(s));
  }
  return out;
}

TEST(OnPairCodeWidth, IsBitsOfTheLargestCode) {
  EXPECT_EQ(CodeWidth(0), 1);
  EXPECT_EQ(CodeWidth(1), 1);
  EXPECT_EQ(CodeWidth(256), 8);
  EXPECT_EQ(CodeWidth(257), 9);
  EXPECT_EQ(CodeWidth(65536), 16);
}

struct Corpus {
  const char* name;
  std::vector<std::string> (*values)();
};

const Corpus kCorpora[] = {
    {"MixedLengths",
     [] {
       return std::vector<std::string>{"",
                                       "a",
                                       "ab",
                                       "12345678",
                                       "123456789",
                                       "0123456789abcdef",
                                       "0123456789abcdefGHIJ",
                                       "hello world hello world"};
     }},
    {"BinaryWithNul",
     [] {
       std::vector<std::string> out;
       for (int i = 0; i < 40; ++i) {
         std::string s;
         for (int j = 0; j < 30; ++j)
           s.push_back(static_cast<char>((i * 7 + j * 3) & 0xFF));
         out.push_back(std::move(s));
       }
       return out;
     }},
    {"OneRepeatedByte",
     [] { return std::vector<std::string>(50, std::string(40, 'a')); }},
    {"SharedLongPrefix",
     [] {
       std::vector<std::string> out;
       for (int i = 0; i < 300; ++i) out.push_back("https://prefix/" + std::to_string(i));
       return out;
     }},
    {"Urls", [] { return SyntheticUrls(20000); }},
    {"AllEmpty", [] { return std::vector<std::string>(3, ""); }},
    {"NoRows", [] { return std::vector<std::string>{}; }},
};

class OnPairRoundTripTest : public ::testing::TestWithParam<std::tuple<Corpus, uint8_t>> {
};

TEST_P(OnPairRoundTripTest, DecodesWholeAndByRow) {
  const std::vector<std::string> values = std::get<0>(GetParam()).values();
  const Rows rows(values);
  Config config;
  config.max_dict_bits = std::get<1>(GetParam());
  config.sample_fraction = 0.5;
  const Column col = test::Compress(rows, config);

  ASSERT_EQ(DecodeColumn(col), AsString(rows.bytes));
  for (uint16_t c : col.codes) ASSERT_LT(c, col.dict.num_tokens());
  if (col.dict.num_tokens() == 0) return;

  // At the stored width row starts fall on every bit offset; at 16 bits, on bytes.
  StridedDictionary view;
  view.Build(col.dict);
  for (size_t width : {size_t{CodeWidth(col.dict.num_tokens())}, size_t{16}}) {
    const std::vector<uint8_t> packed = PackCodes(col, width);
    for (size_t r = 0; r < values.size(); ++r) {
      const size_t first = col.row_offsets[r];
      const size_t n = col.row_offsets[r + 1] - first;
      std::vector<uint8_t> row(n * kMaxTokenSize + kDecodePadding);
      const size_t got = DecompressPackedRange(view, packed.data(), packed.size(), first,
                                               n, width, row.data(), row.size());
      ASSERT_EQ(AsString(row.data(), got), values[r])
          << "row " << r << " width " << width;
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    CorporaAndBudgets, OnPairRoundTripTest,
    ::testing::Combine(::testing::ValuesIn(kCorpora), ::testing::Range<uint8_t>(9, 17)),
    [](const ::testing::TestParamInfo<OnPairRoundTripTest::ParamType>& info) {
      return std::string(std::get<0>(info.param).name) + "_Bits" +
             std::to_string(std::get<1>(info.param));
    });

TEST(OnPairCompress, RejectsBudgetBelowEightBits) {
  const Rows rows({"ab"});
  Config config;
  config.max_dict_bits = 7;
  EXPECT_THROW(test::Compress(rows, config), ParquetException);
}

TEST(OnPairCompress, RejectsOffsetsPastTheBytes) {
  const std::vector<uint8_t> bytes{'a', 'b'};
  const std::vector<uint32_t> offsets{0, 3};
  Config config;
  config.max_dict_bits = 9;
  EXPECT_THROW(Compress(bytes.data(), bytes.size(), offsets.data(), 1, config),
               ParquetException);
}

TEST(OnPairCompress, RejectsZeroTrainingByteLimit) {
  Config config = Config{.max_dict_bits = 16};
  config.max_training_bytes = 0;
  EXPECT_THROW(test::Compress(Rows(SyntheticUrls(20000)), config), ParquetException);
}

TEST(OnPairCompress, TrainingByteLimitTrainsFewerTokens) {
  const Rows rows(SyntheticUrls(20000));
  Config config = Config{.max_dict_bits = 16};
  const size_t unlimited = test::Compress(rows, config).dict.num_tokens();
  config.max_training_bytes = 2000;
  const Column col = test::Compress(rows, config);
  EXPECT_LT(col.dict.num_tokens(), unlimited);
  EXPECT_EQ(DecodeColumn(col), AsString(rows.bytes));
}

// Values whose long tokens share their first 8 bytes. Without long_token_trie,
// training keeps at most 128 tokens of 9 or more bytes per 8-byte prefix, as the
// paper's OnPair16 does.
TEST(OnPairCompress, LongTokenTrieLiftsThePerPrefixCap) {
  Rows rows;
  for (size_t i = 0; i < 60000; ++i) {
    rows.Add("Customer#" + std::to_string(100000000 + (i * 7919) % 1000000));
  }
  size_t most[2] = {0, 0};
  for (bool trie : {false, true}) {
    Config config = Config{.max_dict_bits = 16};
    config.long_token_trie = trie;
    const Column col = test::Compress(rows, config);
    std::map<std::string, size_t> per_prefix;
    for (size_t t = 0; t < col.dict.num_tokens(); ++t) {
      const auto id = static_cast<Token>(t);
      if (col.dict.token_len(id) > 8) {
        ++per_prefix[AsString(col.dict.token_ptr(id), 8)];
      }
    }
    for (const auto& [prefix, count] : per_prefix) {
      most[trie] = std::max(most[trie], count);
    }
    EXPECT_EQ(DecodeColumn(col), AsString(rows.bytes)) << "long_token_trie " << trie;
  }
  EXPECT_LE(most[0], 128u);
  EXPECT_GT(most[1], 128u);
}

// An enum column: each value trains into one token, and the letters and merges it was
// built from go unused.
Rows EnumRows() {
  const char* values[] = {"AUTOMOBILE", "BUILDING", "FURNITURE", "HOUSEHOLD",
                          "MACHINERY"};
  Rows rows;
  uint64_t x = 7;
  for (size_t i = 0; i < 20000; ++i) {
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    rows.Add(values[(x >> 33) % 5]);
  }
  return rows;
}

TEST(OnPairCompressAuto, StoresOnlyTheTokensItUses) {
  const Rows rows = EnumRows();
  const Column col = test::CompressAuto(rows);
  std::vector<bool> used(col.dict.num_tokens(), false);
  for (uint16_t c : col.codes) used[c] = true;
  EXPECT_EQ(std::count(used.begin(), used.end(), false), 0);
  EXPECT_EQ(col.dict.num_tokens(), 5u);
  EXPECT_EQ(CodeWidth(col.dict.num_tokens()), 3);
  EXPECT_EQ(DecodeColumn(col), AsString(rows.bytes));
}

TEST(OnPairCompress, KeepsUnusedTokensUnlessAskedToPrune) {
  const Rows rows = EnumRows();
  Config config{.prune_absent_literals = true};
  const Column kept = test::Compress(rows, config);
  config.prune_unused_tokens = true;
  const Column pruned = test::Compress(rows, config);
  EXPECT_GT(kept.dict.num_tokens(), pruned.dict.num_tokens());
  EXPECT_EQ(DecodeColumn(pruned), DecodeColumn(kept));
}

// Shared structure for the trainer to pair, and enough distinct tail that a wide
// budget can spend more codes than a narrow one.
const Rows& EmailRows() {
  static const Rows rows = [] {
    const char* hosts[] = {"example.com", "mail.example.org", "shop.acme.io"};
    Rows r;
    uint64_t x = 12345;
    for (int i = 0; i < 60000; ++i) {
      x = x * 6364136223846793005ull + 1442695040888963407ull;
      char buf[96];
      std::snprintf(buf, sizeof(buf), "user_%06u@%s/session/%08x", i % 40000,
                    hosts[i % 3], static_cast<unsigned>(x >> 32));
      r.Add(buf);
    }
    return r;
  }();
  return rows;
}

TEST(OnPairCompressAuto, ReturnsTheSmallestCandidate) {
  const Rows& rows = EmailRows();
  SelectionReport report;
  const Column col = test::CompressAuto(rows, {}, &report);

  ASSERT_EQ(report.candidates.size(), 2u);
  ASSERT_LT(report.chosen, report.candidates.size());
  const BudgetCandidate& chosen = report.candidates[report.chosen];
  EXPECT_EQ(col.dict.num_tokens(), chosen.num_tokens);
  EXPECT_EQ(col.codes.size(), chosen.num_codes);
  EXPECT_EQ(CodeWidth(col.dict.num_tokens()), chosen.code_width);
  EXPECT_EQ(chosen.stored_bytes, ChunkStoredBytes(col));
  for (const BudgetCandidate& c : report.candidates) {
    EXPECT_GE(c.stored_bytes, chosen.stored_bytes) << "budget " << int{c.budget};
  }
  EXPECT_LE(report.distinct_dictionaries, report.candidates.size());
  ExpectPackedRoundTrip(rows, col);
}

TEST(OnPairCompressAuto, SingleBudgetMatchesCompress) {
  const Rows& rows = EmailRows();
  BudgetSearchOptions options;
  options.budgets = {11};
  SelectionReport report;
  const Column searched = test::CompressAuto(rows, options, &report);

  Config config = options.base;
  config.max_dict_bits = 11;
  const Column direct = test::Compress(rows, config);

  ASSERT_EQ(report.candidates.size(), 1u);
  EXPECT_EQ(searched.dict.bytes, direct.dict.bytes);
  EXPECT_EQ(searched.codes, direct.codes);
  EXPECT_EQ(report.candidates[0].stored_bytes, ChunkStoredBytes(direct));
}

TEST(OnPairCompressAuto, RejectsEmptyOrOutOfRangeBudgets) {
  const Rows rows({"user@example.com", "user@example.org"});
  for (const std::vector<uint8_t>& budgets :
       {std::vector<uint8_t>{}, std::vector<uint8_t>{7}, std::vector<uint8_t>{12, 17}}) {
    BudgetSearchOptions options;
    options.budgets = budgets;
    EXPECT_THROW(test::CompressAuto(rows, options), ParquetException)
        << budgets.size() << " budgets";
  }
}

// Every byte value occurs, so the 256 literals fill an 8-bit dictionary and leave no
// code for a pair.
Rows AllByteValuesRows() {
  Rows rows;
  for (int b = 0; b < 256; ++b) rows.Add(std::string(3, static_cast<char>(b)));
  std::mt19937_64 rng(7);
  for (int i = 0; i < 4000; ++i) {
    std::string v(4 + rng() % 40, '\0');
    for (char& c : v) {
      const uint64_t r = rng();
      c = static_cast<char>(r % 100 < 90 ? 'a' + (r >> 8) % 6 : (r >> 16) % 256);
    }
    rows.Add(v);
  }
  return rows;
}

TEST(OnPairNarrowBudget, EightBitsCodesEveryByteAsALiteral) {
  const Rows rows = AllByteValuesRows();
  ASSERT_EQ(std::set<uint8_t>(rows.bytes.begin(), rows.bytes.end()).size(), 256u);
  const Column col = CompressAtBudget(rows, 8, /*prune_absent_literals=*/true);
  ExpectPackedRoundTrip(rows, col);
  EXPECT_EQ(col.dict.num_tokens(), 256u);
  EXPECT_EQ(CodeWidth(col.dict.num_tokens()), 8);
  EXPECT_EQ(col.codes.size(), rows.bytes.size());
}

class OnPairAllByteValuesTest : public ::testing::TestWithParam<uint8_t> {};

TEST_P(OnPairAllByteValuesTest, WiderBudgetAdmitsPairs) {
  const Rows rows = AllByteValuesRows();
  const Column col = CompressAtBudget(rows, GetParam(), /*prune_absent_literals=*/true);
  ExpectPackedRoundTrip(rows, col);
  EXPECT_LT(col.codes.size(), rows.bytes.size());
}

INSTANTIATE_TEST_SUITE_P(Budgets, OnPairAllByteValuesTest, ::testing::Values(9, 12, 16));

// A fully resident dictionary holds 256 literals, so its codes are at least 9 bits
// wide once it holds a pair.
TEST(OnPairNarrowBudget, PruningAbsentLiteralsNarrowsCodesBelowEightBits) {
  const char* modes[] = {"AIR", "RAIL", "SHIP", "TRUCK", "MAIL", "FOB", "REG AIR"};
  std::mt19937_64 rng(11);
  Rows rows;
  for (int i = 0; i < 20000; ++i) rows.Add(modes[rng() % 7]);

  const Column pruned = CompressAtBudget(rows, 8, /*prune_absent_literals=*/true);
  const Column resident = CompressAtBudget(rows, 9, /*prune_absent_literals=*/false);
  ExpectPackedRoundTrip(rows, pruned);
  ExpectPackedRoundTrip(rows, resident);
  EXPECT_LT(CodeWidth(pruned.dict.num_tokens()), 8);
  EXPECT_GE(CodeWidth(resident.dict.num_tokens()), 9);
}

TEST(OnPairNarrowBudget, RoundTripsSingleByteAndEmptyRows) {
  ExpectPackedRoundTrip(Rows({"x"}), CompressAtBudget(Rows({"x"}), 8, true));
  const Rows rows({"", "", "qqq", ""});
  ExpectPackedRoundTrip(rows, CompressAtBudget(rows, 8, true));
}

class OnPairBudgetTest : public ::testing::TestWithParam<std::tuple<uint8_t, bool>> {};

TEST_P(OnPairBudgetTest, RoundTripsText) {
  const char* words[] = {"alpha", "beta", "gamma", "delta", "epsilon"};
  std::mt19937_64 rng(99);
  Rows rows;
  for (int i = 0; i < 3000; ++i) {
    std::string v;
    for (int j = 0; j < 4; ++j) v += words[rng() % 5];
    rows.Add(v);
  }
  const auto [bits, prune] = GetParam();
  ExpectPackedRoundTrip(rows, CompressAtBudget(rows, bits, prune));
}

// Without pruning, the 256 literals fill an 8-bit budget, so 8 bits is run pruned only.
std::vector<std::tuple<uint8_t, bool>> TextBudgets() {
  std::vector<std::tuple<uint8_t, bool>> out;
  for (uint8_t bits = 8; bits <= 16; ++bits) {
    out.emplace_back(bits, true);
    if (bits >= 9) out.emplace_back(bits, false);
  }
  return out;
}

INSTANTIATE_TEST_SUITE_P(
    BudgetsAndPruning, OnPairBudgetTest, ::testing::ValuesIn(TextBudgets()),
    [](const ::testing::TestParamInfo<OnPairBudgetTest::ParamType>& info) {
      return "Bits" + std::to_string(std::get<0>(info.param)) +
             (std::get<1>(info.param) ? "_Pruned" : "_Resident");
    });

class OnPairDecodeTest : public ::testing::Test {
 protected:
  void SetUp() override {
    Config config;
    config.max_dict_bits = 9;
    col_ = test::Compress(rows_, config);
    width_ = CodeWidth(col_.dict.num_tokens());
    packed_ = PackCodes(col_, width_);
    view_.Build(col_.dict);
  }

  const Rows rows_{std::vector<std::string>{"ab"}};
  Column col_;
  size_t width_ = 0;
  std::vector<uint8_t> packed_;
  StridedDictionary view_;
};

TEST_F(OnPairDecodeTest, RejectsTruncatedPackedCodes) {
  std::vector<uint8_t> out(DecodedLen(col_) + kDecodePadding);
  EXPECT_THROW(DecompressPacked(col_.dict, packed_.data(), 1, col_.codes.size(), width_,
                                out.data(), out.size()),
               ParquetException);
}

TEST_F(OnPairDecodeTest, RejectsOutputSmallerThanTheDecodedBytes) {
  std::vector<uint8_t> out(DecodedLen(col_) + kDecodePadding);
  EXPECT_THROW(
      DecompressPacked(col_.dict, packed_.data(), packed_.size(), col_.codes.size(),
                       width_, out.data(), DecodedLen(col_) - 1),
      ParquetException);
  EXPECT_THROW(DecompressPacked(view_, packed_.data(), packed_.size(), col_.codes.size(),
                                width_, out.data(), DecodedLen(col_) - 1),
               ParquetException);
}

TEST_F(OnPairDecodeTest, DecompressIntoRequiresDecodePadding) {
  std::vector<uint8_t> out(DecodedLen(col_) + kDecodePadding);
  EXPECT_THROW(DecompressInto(col_, out.data(), out.size() - 1), ParquetException);
}

// Through the view, the decode loop checks the output as it writes rather than
// requiring the padded size up front.
TEST_F(OnPairDecodeTest, StridedDecodeFitsDecodedBytesPlusPadding) {
  auto out = std::make_unique<uint8_t[]>(DecodedLen(col_) + kDecodePadding);
  const size_t n =
      DecompressPacked(view_, packed_.data(), packed_.size(), col_.codes.size(), width_,
                       out.get(), DecodedLen(col_) + kDecodePadding);
  EXPECT_EQ(AsString(out.get(), n), AsString(rows_.bytes));
}

TEST_F(OnPairDecodeTest, RangeRejectsCodesPastTheStream) {
  std::vector<uint8_t> out(col_.codes.size() * view_.max_token_len + kDecodePadding);
  // Eight codes past the end is past the stream's four bytes of read padding too.
  EXPECT_THROW(DecompressPackedRange(view_, packed_.data(), packed_.size(), 8,
                                     col_.codes.size(), width_, out.data(), out.size()),
               ParquetException);
}

TEST_F(OnPairDecodeTest, RangeRejectsOutputBelowMaximalTokens) {
  std::vector<uint8_t> out(col_.codes.size() * view_.max_token_len + kDecodePadding);
  EXPECT_THROW(
      DecompressPackedRange(view_, packed_.data(), packed_.size(), 0, col_.codes.size(),
                            width_, out.data(), out.size() - 1),
      ParquetException);
}

TEST_F(OnPairDecodeTest, RejectsCodeOutsideTheDictionary) {
  // At 16 bits a code one past the dictionary always fits the stored width.
  const std::vector<uint32_t> outside{static_cast<uint32_t>(col_.dict.num_tokens())};
  const std::vector<uint8_t> bad = PackValues(outside.data(), 1, 16);
  std::vector<uint8_t> out(kMaxTokenSize + kDecodePadding);
  EXPECT_THROW(DecompressPackedRange(view_, bad.data(), bad.size(), 0, 1, 16, out.data(),
                                     out.size()),
               ParquetException);
  EXPECT_THROW(
      DecompressPacked(view_, bad.data(), bad.size(), 1, 16, out.data(), out.size()),
      ParquetException);
  EXPECT_THROW(
      DecompressPacked(col_.dict, bad.data(), bad.size(), 1, 16, out.data(), out.size()),
      ParquetException);
}

// Three tokens take 2-bit codes, so the code 3 fits the width but names no token. The
// strided view has an entry for every 2-bit code, so the decode loop must find the bad
// code itself, with no separate pass over the stream to catch it first.
class OnPairPartialWidthTest : public ::testing::Test {
 protected:
  void SetUp() override { view_.Build(dict_); }

  const CompactDictionary dict_ = test::MakeDictionary({"a", "b", "c"});
  const std::vector<uint32_t> codes_{0, 1, 2, 1, 0, 2, 2, 1, 0};
  StridedDictionary view_;
};

TEST_F(OnPairPartialWidthTest, ViewCountsOnlyTheTokens) {
  EXPECT_EQ(view_.num_tokens(), 3u);
}

TEST_F(OnPairPartialWidthTest, DecodesTwoBitCodes) {
  const std::vector<uint8_t> packed = PackValues(codes_.data(), codes_.size(), 2);
  std::vector<uint8_t> out(64 + kDecodePadding);
  const size_t n = DecompressPacked(view_, packed.data(), packed.size(), codes_.size(), 2,
                                    out.data(), out.size());
  EXPECT_EQ(AsString(out.data(), n), "abcbaccba");
}

class OnPairPartialWidthCodeTest : public OnPairPartialWidthTest,
                                   public ::testing::WithParamInterface<size_t> {};

TEST_P(OnPairPartialWidthCodeTest, RejectsCodePastTheLastToken) {
  std::vector<uint32_t> codes = codes_;
  codes[GetParam()] = 3;
  const std::vector<uint8_t> packed = PackValues(codes.data(), codes.size(), 2);
  std::vector<uint8_t> out(64 + kDecodePadding);
  EXPECT_THROW(DecompressPacked(view_, packed.data(), packed.size(), codes.size(), 2,
                                out.data(), out.size()),
               ParquetException);
  EXPECT_THROW(DecompressPacked(dict_, packed.data(), packed.size(), codes.size(), 2,
                                out.data(), out.size()),
               ParquetException);
}

INSTANTIATE_TEST_SUITE_P(Positions, OnPairPartialWidthCodeTest,
                         ::testing::Values(0, 4, 8));

// Output buffers from the decoded bytes plus kDecodePadding down to nothing, through
// the strided view at stream lengths around the decoder's group sizes. Each call must
// decode the right bytes or throw, and must throw for every buffer smaller than the
// decoded bytes. Each buffer is a heap block of exactly its size, so under
// AddressSanitizer a store past it is caught.
class OnPairTightOutputTest : public ::testing::TestWithParam<size_t> {};

TEST_P(OnPairTightOutputTest, DecodesOrRejectsEveryCapacity) {
  const size_t bits = GetParam();
  const size_t num_tokens = size_t{1} << bits;
  std::vector<std::string> tokens(num_tokens);
  for (size_t t = 0; t < num_tokens; ++t) {
    tokens[t].resize(1 + (t * 7) % kMaxTokenSize);
    for (size_t k = 0; k < tokens[t].size(); ++k) tokens[t][k] = static_cast<char>(t + k);
  }
  StridedDictionary view;
  view.Build(test::MakeDictionary(tokens));

  for (size_t n : {1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 33, 100}) {
    std::vector<uint32_t> codes(n);
    std::string expect;
    uint64_t x = bits * 1000 + n;
    for (auto& c : codes) {
      x = x * 6364136223846793005ull + 1442695040888963407ull;
      c = static_cast<uint32_t>((x >> 33) % num_tokens);
      expect += tokens[c];
    }
    const std::vector<uint8_t> packed = PackValues(codes.data(), n, bits);
    const size_t want = expect.size();
    for (size_t cap = want + kDecodePadding + 1; cap-- > 0;) {
      auto out = std::make_unique<uint8_t[]>(cap == 0 ? 1 : cap);
      bool threw = false;
      size_t got = 0;
      try {
        got =
            DecompressPacked(view, packed.data(), packed.size(), n, bits, out.get(), cap);
      } catch (const ParquetException&) {
        threw = true;
      }
      if (!threw) {
        ASSERT_EQ(AsString(out.get(), got), expect) << n << " codes, capacity " << cap;
      }
      ASSERT_TRUE(threw || cap >= want) << n << " codes, capacity " << cap;
      ASSERT_FALSE(threw && cap == want + kDecodePadding) << n << " codes";
    }
  }
}

INSTANTIATE_TEST_SUITE_P(CodeWidths, OnPairTightOutputTest,
                         ::testing::Range<size_t>(1, 17));

// A dictionary trained on the first rows codes later ones, which hold bytes the first
// rows do not.
Rows HeadRows() { return Rows(SyntheticUrls(5000)); }

Rows TailRows() {
  Rows rows;
  for (int i = 0; i < 300; ++i) {
    std::string v = "https://new.example/" + std::to_string(i);
    v.push_back(static_cast<char>(i % 256));
    rows.Add(v);
  }
  return rows;
}

TEST(OnPairDictionaryTokenizer, CodesBytesTrainingNeverSaw) {
  Config config = Config{};
  config.prune_unused_tokens = true;
  config.prune_keeps_literals = true;
  const Column trained = test::Compress(HeadRows(), config);
  const Rows tail = TailRows();
  Column col;
  col.dict = trained.dict;
  DictionaryTokenizer(trained.dict)
      .Tokenize(tail.bytes.data(), tail.bytes.size(), tail.offsets.data(), tail.size(),
                &col.codes, &col.row_offsets);
  EXPECT_EQ(DecodeColumn(col), AsString(tail.bytes));
}

TEST(OnPairDictionaryTokenizer, RejectsByteMissingFromTheDictionary) {
  Config config = Config{};
  config.prune_unused_tokens = true;
  config.prune_absent_literals = true;
  const Column trained = test::Compress(HeadRows(), config);
  const Rows tail = TailRows();
  const DictionaryTokenizer tokenizer(trained.dict);
  std::vector<uint16_t> codes;
  std::vector<uint32_t> row_offsets;
  EXPECT_THROW(tokenizer.Tokenize(tail.bytes.data(), tail.bytes.size(),
                                  tail.offsets.data(), tail.size(), &codes, &row_offsets),
               ParquetException);
}

TEST(OnPairPrune, RejectsOutOfRangeCodeAndInvalidDictionary) {
  Column col = test::Compress(HeadRows(), Config{});
  col.codes.push_back(static_cast<Token>(col.dict.num_tokens()));
  EXPECT_THROW(PruneUnusedTokens(col), ParquetException);

  Column bad_dict;
  bad_dict.dict.offsets = {0, 2};
  bad_dict.dict.bytes = {1};  // shorter than offsets.back()
  EXPECT_THROW(PruneUnusedTokens(bad_dict), ParquetException);
}

TEST(OnPairStridedDictionary, RejectsCorruptedView) {
  StridedDictionary view;
  view.token_count = 4;
  view.lens = {1, 1};  // smaller than token_count
  uint8_t packed[8] = {};
  uint8_t out[64] = {};
  EXPECT_THROW(DecompressPacked(view, packed, sizeof(packed), 1, 2, out, sizeof(out)),
               ParquetException);
}

}  // namespace
}  // namespace parquet::onpair
