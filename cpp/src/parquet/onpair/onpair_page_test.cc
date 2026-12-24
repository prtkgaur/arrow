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

// Pages and dictionaries are decoded from heap blocks of exactly their size, so under
// AddressSanitizer a read past one is caught.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "parquet/exception.h"
#include "parquet/onpair/onpair.h"
#include "parquet/onpair/onpair_page.h"
#include "parquet/onpair/test_util.h"

namespace parquet::onpair {
namespace {

// A heap block holding exactly `bytes`, nothing after it.
struct Exact {
  explicit Exact(const std::vector<uint8_t>& bytes)
      : data(std::make_unique<uint8_t[]>(bytes.empty() ? 1 : bytes.size())),
        size(bytes.size()) {
    if (!bytes.empty()) std::memcpy(data.get(), bytes.data(), size);
  }
  std::unique_ptr<uint8_t[]> data;
  size_t size;
};

std::string AsString(const uint8_t* data, size_t size) {
  return std::string(reinterpret_cast<const char*>(data), size);
}

// Writes rows [first, first + n) of the column as one page, then compares the page and
// every row read alone with the column.
void ExpectPageRoundTrip(const StridedDictionary& view, const Column& col, size_t first,
                         size_t n) {
  const Exact page(EncodePage(col, first, n));
  EXPECT_EQ(page.size, EncodedPageBytes(col, first, n)) << "page at row " << first;
  const std::vector<std::string> want = test::RowValues(col, first, n);
  size_t total = 0;
  for (const auto& v : want) total += v.size();
  std::vector<uint8_t> out(total + kDecodePadding);
  std::vector<int32_t> offsets(n + 1);
  ASSERT_EQ(DecodePage(view, page.data.get(), page.size, out.data(), out.size(),
                       offsets.data()),
            total)
      << "page at row " << first;
  for (size_t i = 0; i < n; ++i) {
    ASSERT_EQ(AsString(out.data() + offsets[i], offsets[i + 1] - offsets[i]), want[i])
        << "row " << first + i << " in its page";
    std::vector<uint8_t> one(
        (col.row_offsets[first + i + 1] - col.row_offsets[first + i]) * kMaxTokenSize +
        kDecodePadding);
    const size_t len =
        DecodeRow(view, page.data.get(), page.size, i, one.data(), one.size());
    ASSERT_EQ(AsString(one.data(), len), want[i]) << "row " << first + i << " alone";
  }
}

// Writes the column as one dictionary page and pages of `rows_per_page` rows, a column
// without rows as one empty page, and reads it back as a reader would.
void ExpectPagesRoundTrip(const Column& col, size_t rows_per_page) {
  const Exact dict_page(SerializeDictionary(col.dict));
  EXPECT_EQ(dict_page.size, SerializedDictionaryBytes(col.dict));
  const CompactDictionary dict = ParseDictionary(dict_page.data.get(), dict_page.size);
  ASSERT_EQ(dict.offsets, col.dict.offsets);
  ASSERT_EQ(AsString(dict.bytes.data(), dict.logical_bytes()),
            AsString(col.dict.bytes.data(), col.dict.logical_bytes()));
  StridedDictionary view;
  view.Build(dict);

  const size_t rows = col.num_rows();
  if (rows == 0) {
    ASSERT_NO_FATAL_FAILURE(ExpectPageRoundTrip(view, col, 0, 0));
    return;
  }
  for (size_t first = 0; first < rows; first += rows_per_page) {
    ASSERT_NO_FATAL_FAILURE(
        ExpectPageRoundTrip(view, col, first, std::min(rows_per_page, rows - first)));
  }
}

class OnPairPageWidthTest : public ::testing::TestWithParam<std::tuple<size_t, size_t>> {
};

TEST_P(OnPairPageWidthTest, RoundTrips) {
  const auto [num_tokens, rows_per_page] = GetParam();
  ExpectPagesRoundTrip(
      test::SyntheticColumn(num_tokens, 300, static_cast<uint32_t>(num_tokens)),
      rows_per_page);
}

// Token counts at both edges of every code width from 1 to 16 bits.
std::vector<size_t> TokenCounts() {
  std::vector<size_t> counts{1, 2, 3, 4};
  for (size_t b = 3; b <= 16; ++b) {
    counts.push_back((size_t{1} << (b - 1)) + 1);
    counts.push_back(size_t{1} << b);
  }
  return counts;
}

// Pages of one row, around the row index's 64-row spacing, and the whole column.
INSTANTIATE_TEST_SUITE_P(
    TokensAndPageRows, OnPairPageWidthTest,
    ::testing::Combine(::testing::ValuesIn(TokenCounts()),
                       ::testing::Values(1, 63, 64, 65, 129, 300)),
    [](const ::testing::TestParamInfo<OnPairPageWidthTest::ParamType>& info) {
      return "Tokens" + std::to_string(std::get<0>(info.param)) + "_Rows" +
             std::to_string(std::get<1>(info.param));
    });

TEST(OnPairPage, RoundTripsColumnWithoutRows) {
  ExpectPagesRoundTrip(test::SyntheticColumn(7, 0, 1), 10);
}

TEST(OnPairPage, RoundTripsTrainedColumn) {
  std::vector<std::string> values;
  for (int i = 0; i < 5000; ++i) {
    switch (i % 4) {
      case 0:
        values.push_back("");
        break;
      case 1:
        values.push_back(std::string(1, static_cast<char>(i % 256)));
        break;
      case 2:
        values.push_back("https://example.com/item/" + std::to_string(i));
        break;
      default:
        values.push_back(std::string(300 + i % 200, static_cast<char>('a' + i % 3)));
    }
  }
  const Column col = test::CompressAuto(test::Rows(values));
  ExpectPagesRoundTrip(col, 1000);
  ExpectPagesRoundTrip(col, values.size());
}

// Columns with no values, or only empty ones, train no tokens and store a 2-byte
// dictionary and pages without codes.
class OnPairEmptyValuesTest : public ::testing::TestWithParam<size_t> {};

TEST_P(OnPairEmptyValuesTest, RoundTrips) {
  const test::Rows rows(std::vector<std::string>(GetParam(), ""));
  const Column col = test::CompressAuto(rows);
  EXPECT_EQ(SerializeDictionary(col.dict).size(), 2u);
  ExpectPagesRoundTrip(col, 64);
}

INSTANTIATE_TEST_SUITE_P(Rows, OnPairEmptyValuesTest, ::testing::Values(0, 1, 100));

// OnPairFormat.md determines these bytes. Dictionary: version 1, 3 tokens, lengths 1,
// 2, 3 packed as 4-bit (length - 1) values, then "a", "bc", "def". Data page: the
// values "abc", "" and "defa", that is codes [0, 1], [] and [2, 0]; code width 2,
// count width 2 (largest count 2), index width 1 (one entry, 0).
const std::vector<uint8_t> kDocumentedDictionary = {0x01, 0x03, 0x10, 0x02, 'a',
                                                    'b',  'c',  'd',  'e',  'f'};
const std::vector<uint8_t> kDocumentedPage = {
    0x01, 0x02, 0x01,  // version, count width, index width
    0x03, 0x04, 0x07,  // 3 values, 4 codes, 7 bytes
    0x22,              // counts 2, 0, 2 at 2 bits: 10 00 10 -> 0b00100010
    0x00,              // index entry 0
    0x24,              // codes 0, 1, 2, 0 at 2 bits: 00 01 10 00 -> 0b00100100
};

TEST(OnPairPage, WriterProducesDocumentedBytes) {
  const Column col = test::DocumentedColumn();
  EXPECT_EQ(SerializeDictionary(col.dict), kDocumentedDictionary);
  EXPECT_EQ(EncodePage(col, 0, 3), kDocumentedPage);
}

TEST(OnPairPage, DecodesDocumentedBytes) {
  const Exact d(kDocumentedDictionary), p(kDocumentedPage);
  StridedDictionary view;
  view.Build(ParseDictionary(d.data.get(), d.size));
  std::vector<uint8_t> out(7 + kDecodePadding);
  std::vector<int32_t> offsets(4);
  DecodePage(view, p.data.get(), p.size, out.data(), out.size(), offsets.data());
  EXPECT_EQ(AsString(out.data(), 7), "abcdefa");
  EXPECT_EQ(offsets, (std::vector<int32_t>{0, 3, 3, 7}));
}

std::vector<uint8_t> With(std::vector<uint8_t> bytes, size_t i, uint8_t v) {
  bytes[i] = v;
  return bytes;
}

std::vector<uint8_t> WithTrailingByte(std::vector<uint8_t> bytes) {
  bytes.push_back(0);
  return bytes;
}

std::vector<uint8_t> WithoutLastByte(std::vector<uint8_t> bytes) {
  bytes.pop_back();
  return bytes;
}

struct Malformed {
  const char* name;
  std::vector<uint8_t> bytes;
};

std::string MalformedName(const ::testing::TestParamInfo<Malformed>& info) {
  return info.param.name;
}

class OnPairMalformedDictionaryTest : public ::testing::TestWithParam<Malformed> {};

TEST_P(OnPairMalformedDictionaryTest, IsRejected) {
  const Exact d(GetParam().bytes);
  EXPECT_THROW(ParseDictionary(d.data.get(), d.size), ParquetException);
}

INSTANTIATE_TEST_SUITE_P(
    Cases, OnPairMalformedDictionaryTest,
    ::testing::Values(Malformed{"Empty", {}},
                      Malformed{"Version", With(kDocumentedDictionary, 0, 2)},
                      Malformed{"TooManyTokens", {0x01, 0x81, 0x80, 0x04}},
                      Malformed{"VarintTooLong",
                                {0x01, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
                                 0x80, 0x80, 0x01}},
                      Malformed{"LengthsTruncated", {0x01, 0x03, 0x10}},
                      Malformed{"BytesShort", WithoutLastByte(kDocumentedDictionary)},
                      Malformed{"TrailingByte", WithTrailingByte(kDocumentedDictionary)}),
    MalformedName);

class OnPairMalformedPageTest : public ::testing::TestWithParam<Malformed> {};

TEST_P(OnPairMalformedPageTest, IsRejected) {
  const Exact d(kDocumentedDictionary);
  StridedDictionary view;
  view.Build(ParseDictionary(d.data.get(), d.size));
  const Exact p(GetParam().bytes);
  std::vector<uint8_t> out(64);
  std::vector<int32_t> offsets(16);
  EXPECT_THROW(
      DecodePage(view, p.data.get(), p.size, out.data(), out.size(), offsets.data()),
      ParquetException);
}

INSTANTIATE_TEST_SUITE_P(
    Cases, OnPairMalformedPageTest,
    ::testing::Values(
        Malformed{"Version", With(kDocumentedPage, 0, 2)},
        Malformed{"CountWidthZero", With(kDocumentedPage, 1, 0)},
        Malformed{"CountWidth33", With(kDocumentedPage, 1, 33)},
        Malformed{"IndexWidthZero", With(kDocumentedPage, 2, 0)},
        Malformed{"IndexWidth33", With(kDocumentedPage, 2, 33)},
        Malformed{"TruncatedHeader", std::vector<uint8_t>(kDocumentedPage.begin(),
                                                          kDocumentedPage.begin() + 5)},
        Malformed{"ValueCountPastTheSections", With(kDocumentedPage, 3, 0x05)},
        Malformed{"CodeCountPastTheStream", With(kDocumentedPage, 4, 0x05)},
        Malformed{"DecodedSizeBelowTheCodeCount", With(kDocumentedPage, 5, 0x03)},
        Malformed{"DecodedSizeAbove16PerCode", With(kDocumentedPage, 5, 0x41)},
        Malformed{"DecodedSizeNotTheTokensSize", With(kDocumentedPage, 5, 0x08)},
        Malformed{"CountsNotSummingToTheCodeCount", With(kDocumentedPage, 6, 0x12)},
        Malformed{"WrongIndexEntry", With(kDocumentedPage, 7, 0x01)},
        Malformed{"CodePastTheDictionary", With(kDocumentedPage, 8, 0x27)},
        Malformed{"OneByteShort", WithoutLastByte(kDocumentedPage)},
        Malformed{"TrailingByte", WithTrailingByte(kDocumentedPage)},
        Malformed{"TooManyValues",
                  {0x01, 0x01, 0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x00, 0x00}}),
    MalformedName);

class OnPairPageReaderTest : public ::testing::Test {
 protected:
  void SetUp() override { view_.Build(ParseDictionary(dict_.data.get(), dict_.size)); }

  const Exact dict_{kDocumentedDictionary};
  const Exact page_{kDocumentedPage};
  StridedDictionary view_;
  std::vector<uint8_t> out_ = std::vector<uint8_t>(64);
  std::vector<int32_t> offsets_ = std::vector<int32_t>(16);
};

TEST_F(OnPairPageReaderTest, RejectsOutputSmallerThanTheValues) {
  EXPECT_THROW(
      DecodePage(view_, page_.data.get(), page_.size, out_.data(), 7, offsets_.data()),
      ParquetException);
}

TEST_F(OnPairPageReaderTest, RejectsNullOutput) {
  EXPECT_THROW(
      DecodePage(view_, page_.data.get(), page_.size, nullptr, 64, offsets_.data()),
      ParquetException);
}

TEST_F(OnPairPageReaderTest, RejectsNullOffsets) {
  EXPECT_THROW(
      DecodePage(view_, page_.data.get(), page_.size, out_.data(), out_.size(), nullptr),
      ParquetException);
}

TEST_F(OnPairPageReaderTest, RejectsRowOutOfRange) {
  EXPECT_THROW(
      DecodeRow(view_, page_.data.get(), page_.size, 3, out_.data(), out_.size()),
      ParquetException);
}

TEST_F(OnPairPageReaderTest, RejectsRowOutputBelowMaximalTokens) {
  EXPECT_THROW(DecodeRow(view_, page_.data.get(), page_.size, 0, out_.data(), 16),
               ParquetException);
}

// A single-row read walks the counts from its index entry, so a count that runs past
// the codes must be caught there.
TEST_F(OnPairPageReaderTest, RowReadRejectsCountPastTheCodes) {
  const Exact bad(With(kDocumentedPage, 6, 0x23));
  EXPECT_THROW(DecodeRow(view_, bad.data.get(), bad.size, 2, out_.data(), out_.size()),
               ParquetException);
}

// With its index entry changed, reading row 0 would return another row's bytes.
TEST_F(OnPairPageReaderTest, RowReadRejectsWrongIndexEntry) {
  const Exact bad(With(kDocumentedPage, 7, 0x01));
  EXPECT_THROW(DecodeRow(view_, bad.data.get(), bad.size, 0, out_.data(), out_.size()),
               ParquetException);
}

TEST_F(OnPairPageReaderTest, RowReadRejectsUncheckedPage) {
  const PageView unchecked = ParsePage(page_.data.get(), page_.size, view_.num_tokens());
  EXPECT_THROW(DecodeRow(view_, unchecked, 0, out_.data(), out_.size()),
               ParquetException);
}

TEST_F(OnPairPageReaderTest, RejectsCodesForAnEmptyDictionary) {
  EXPECT_THROW(ParsePage(page_.data.get(), page_.size, 0), ParquetException);
}

TEST(OnPairPageWriter, RejectsRowsPastTheColumn) {
  const Column col = test::SyntheticColumn(5, 10, 3);
  EXPECT_THROW(EncodePage(col, 5, 6), ParquetException);
}

TEST(OnPairPageWriter, RejectsCodePastTheDictionary) {
  Column col = test::SyntheticColumn(5, 10, 3);
  col.codes[0] = 5;
  EXPECT_THROW(EncodePage(col, 0, 10), ParquetException);
}

TEST(OnPairPageWriter, RejectsEmptyToken) {
  Column col = test::SyntheticColumn(5, 10, 3);
  col.dict.offsets[2] = col.dict.offsets[1];
  EXPECT_THROW(SerializeDictionary(col.dict), ParquetException);
}

TEST(OnPairPageWriter, RejectsDictionaryWithoutOffsets) {
  Column col = test::SyntheticColumn(5, 10, 3);
  col.dict.offsets.clear();
  EXPECT_THROW(SerializeDictionary(col.dict), ParquetException);
}

bool ReadFile(const std::string& path, std::vector<uint8_t>* out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  out->assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
  return true;
}

// See test_util.h for why the fixtures are committed and how they are laid out.
TEST(OnPairPage, DecodesCommittedFixtures) {
  for (const char* name : test::kFixtureNames) {
    SCOPED_TRACE(name);
    const std::string base = std::string(ONPAIR_FIXTURE_DIR) + "/" + name;
    std::vector<uint8_t> bytes;
    ASSERT_TRUE(ReadFile(base + ".dictionary", &bytes)) << "missing " << base;
    const Exact dict_page(bytes);
    StridedDictionary view;
    view.Build(ParseDictionary(dict_page.data.get(), dict_page.size));

    std::vector<std::string> want;
    std::ifstream values(base + ".values");
    for (std::string line; std::getline(values, line);) {
      ASSERT_TRUE(!line.empty() && line[0] == '=') << "values line " << want.size();
      want.push_back(line.substr(1));
    }

    std::vector<std::string> got;
    for (size_t k = 0; ReadFile(base + ".page" + std::to_string(k), &bytes); ++k) {
      const Exact page(bytes);
      PageView v = ParsePage(page.data.get(), page.size, view.num_tokens());
      CheckCountsAndIndex(&v);
      std::vector<uint8_t> out(v.decoded_bytes + kDecodePadding);
      std::vector<int32_t> offsets(v.num_rows + 1);
      DecodePage(view, page.data.get(), page.size, out.data(), out.size(),
                 offsets.data());
      for (size_t i = 0; i < v.num_rows; ++i) {
        const std::string value =
            AsString(out.data() + offsets[i], offsets[i + 1] - offsets[i]);
        got.push_back(test::Hex(value));
        std::vector<uint8_t> one(value.size() * kMaxTokenSize + kDecodePadding);
        const size_t len = DecodeRow(view, v, i, one.data(), one.size());
        EXPECT_EQ(AsString(one.data(), len), value)
            << "row " << i << " of page " << k << " read alone";
      }
    }
    EXPECT_EQ(got, want);
  }
}

TEST(OnPairPageWriter, RejectsNullPointersAndInvalidEncodedPageBytes) {
  CompactDictionary dict;
  dict.bytes = {'a', 'b'};
  dict.bytes.resize(2 + kMaxTokenSize, 0);
  dict.offsets = {0, 1, 2};
  dict.RecomputeMaxTokenLen();

  const uint16_t codes[1] = {0};
  const uint32_t offsets[2] = {0, 1};
  EXPECT_THROW(EncodePage(dict, codes, nullptr, 1), ParquetException);
  EXPECT_THROW(EncodePage(dict, nullptr, offsets, 1), ParquetException);
  EXPECT_THROW(CheckCountsAndIndex(nullptr), ParquetException);

  Column bad;
  bad.dict = dict;
  bad.codes = {2};  // outside dictionary
  bad.row_offsets = {0, 1};
  EXPECT_THROW(EncodedPageBytes(bad, 0, 1), ParquetException);

  bad.codes = {0};
  bad.row_offsets = {1, 0};  // decreasing offsets
  EXPECT_THROW(EncodedPageBytes(bad, 0, 1), ParquetException);
}

}  // namespace
}  // namespace parquet::onpair
