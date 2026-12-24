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

// The ONPAIR encoding through Parquet's own writer and reader: string columns with
// nulls, empty and binary values, written in several row groups and pages, as V1 and
// V2 pages, uncompressed and under zstd, read back whole, a row at a time after a
// skip, and as an Arrow dictionary array.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include "arrow/array/array_binary.h"
#include "arrow/array/array_dict.h"
#include "arrow/array/builder_binary.h"
#include "arrow/array/builder_nested.h"
#include "arrow/io/memory.h"
#include "arrow/memory_pool.h"
#include "arrow/table.h"
#include "arrow/testing/gtest_util.h"
#include "arrow/util/bitmap_builders.h"
#include "arrow/util/compression.h"
#include "parquet/arrow/reader.h"
#include "parquet/arrow/writer.h"
#include "parquet/column_page.h"
#include "parquet/column_reader.h"
#include "parquet/file_reader.h"
#include "parquet/metadata.h"
#include "parquet/onpair_encoding_internal.h"
#include "parquet/page_index.h"
#include "parquet/properties.h"

namespace parquet {
namespace {

using ::arrow::Table;

// `n` strings: URLs, sentences of words, empty values, single bytes of every value
// and long sentences, with a null at every seventh row when `nulls` is set, in an
// array built by Builder. The words are random letters drawn from a vocabulary of
// 4,000, so zstd cannot reduce a page to a few long matches, as on real text.
template <typename Builder = ::arrow::StringBuilder>
std::shared_ptr<::arrow::Array> TextColumn(int n, bool nulls) {
  std::mt19937 rng(17);
  std::vector<std::string> vocabulary(4000);
  for (auto& word : vocabulary) {
    word.resize(3 + rng() % 7);
    for (char& c : word) c = static_cast<char>('a' + rng() % 26);
  }
  auto sentence = [&](int words) {
    std::string v;
    for (int w = 0; w < words; ++w) {
      if (w != 0) v.push_back(' ');
      // Common words far more often than rare ones, as in text.
      const uint32_t r = rng() % 4000;
      v += vocabulary[r * r / 4000];
    }
    return v;
  };
  Builder builder;
  for (int i = 0; i < n; ++i) {
    if (nulls && i % 7 == 3) {
      ARROW_EXPECT_OK(builder.AppendNull());
      continue;
    }
    std::string v;
    switch (i % 5) {
      case 0:
        v = "https://www.example.com/catalog/item/" +
            std::to_string(static_cast<uint64_t>(i) * 7919 % 1000003);
        break;
      case 1:
        v = sentence(4 + static_cast<int>(rng() % 5));
        break;
      case 2:
        v = "";
        break;
      case 3:
        v = std::string(1, static_cast<char>(i % 256));
        break;
      default:
        v = sentence(15 + static_cast<int>(rng() % 10));
        break;
    }
    ARROW_EXPECT_OK(builder.Append(v));
  }
  return builder.Finish().ValueOrDie();
}

// The values of a chunked binary-like or dictionary-of-string column, nulls as nullopt.
std::vector<std::optional<std::string>> Values(const ::arrow::ChunkedArray& column) {
  std::vector<std::optional<std::string>> out;
  auto append = [&](const ::arrow::Array& a, int64_t i) {
    if (a.IsNull(i)) {
      out.emplace_back();
    } else if (a.type_id() == ::arrow::Type::LARGE_STRING ||
               a.type_id() == ::arrow::Type::LARGE_BINARY) {
      out.emplace_back(static_cast<const ::arrow::LargeBinaryArray&>(a).GetView(i));
    } else if (a.type_id() == ::arrow::Type::STRING_VIEW ||
               a.type_id() == ::arrow::Type::BINARY_VIEW) {
      out.emplace_back(static_cast<const ::arrow::BinaryViewArray&>(a).GetView(i));
    } else {
      out.emplace_back(static_cast<const ::arrow::BinaryArray&>(a).GetView(i));
    }
  };
  for (const auto& chunk : column.chunks()) {
    if (chunk->type_id() == ::arrow::Type::DICTIONARY) {
      const auto& dict = static_cast<const ::arrow::DictionaryArray&>(*chunk);
      for (int64_t i = 0; i < chunk->length(); ++i) {
        if (dict.IsNull(i)) {
          out.emplace_back();
        } else {
          append(*dict.dictionary(), dict.GetValueIndex(i));
        }
      }
    } else {
      for (int64_t i = 0; i < chunk->length(); ++i) append(*chunk, i);
    }
  }
  return out;
}

std::shared_ptr<::arrow::Array> RandomBytes(int n) {
  std::mt19937 rng(7);
  ::arrow::BinaryBuilder builder;
  for (int i = 0; i < n; ++i) {
    std::string v(32, '\0');
    for (char& c : v) c = static_cast<char>(rng());
    ARROW_EXPECT_OK(builder.Append(v));
  }
  return builder.Finish().ValueOrDie();
}

std::shared_ptr<Table> OneColumn(const std::shared_ptr<::arrow::Array>& values,
                                 bool nullable = true) {
  auto schema = ::arrow::schema({::arrow::field("s", values->type(), nullable)});
  return Table::Make(schema, {values});
}

std::shared_ptr<WriterProperties> OnPairProperties(ParquetDataPageVersion version,
                                                   Compression::type codec,
                                                   int64_t page_size) {
  return WriterProperties::Builder()
      .encoding("s", Encoding::ONPAIR)
      ->data_page_version(version)
      ->compression(codec)
      ->data_pagesize(page_size)
      ->max_row_group_length(6000)
      ->build();
}

std::shared_ptr<::arrow::Buffer> Write(const Table& table,
                                       std::shared_ptr<WriterProperties> props) {
  auto sink = CreateOutputStream();
  PARQUET_THROW_NOT_OK(::parquet::arrow::WriteTable(
      table, ::arrow::default_memory_pool(), sink, table.num_rows(), std::move(props)));
  PARQUET_ASSIGN_OR_THROW(auto buffer, sink->Finish());
  return buffer;
}

std::shared_ptr<Table> Read(
    const std::shared_ptr<::arrow::Buffer>& file,
    const ArrowReaderProperties& props = default_arrow_reader_properties()) {
  ::parquet::arrow::FileReaderBuilder builder;
  PARQUET_THROW_NOT_OK(builder.Open(std::make_shared<::arrow::io::BufferReader>(file)));
  builder.properties(props);
  std::unique_ptr<::parquet::arrow::FileReader> reader;
  PARQUET_THROW_NOT_OK(builder.Build(&reader));
  PARQUET_ASSIGN_OR_THROW(auto out, reader->ReadTable());
  return out;
}

std::unique_ptr<ParquetFileReader> OpenFile(
    const std::shared_ptr<::arrow::Buffer>& file) {
  return ParquetFileReader::Open(std::make_shared<::arrow::io::BufferReader>(file));
}

// Every chunk of column 0 uses `encoding` for its data and, for ONPAIR, has a
// dictionary page.
void ExpectChunkEncodings(const std::shared_ptr<::arrow::Buffer>& file,
                          Encoding::type encoding) {
  auto reader = OpenFile(file);
  for (int g = 0; g < reader->metadata()->num_row_groups(); ++g) {
    auto chunk = reader->metadata()->RowGroup(g)->ColumnChunk(0);
    const auto& encodings = chunk->encodings();
    EXPECT_NE(std::find(encodings.begin(), encodings.end(), encoding), encodings.end())
        << "row group " << g;
    EXPECT_EQ(chunk->has_dictionary_page(), encoding == Encoding::ONPAIR)
        << "row group " << g;
  }
}

// The first chunk's pages: an ONPAIR dictionary page, then at least `min_data_pages`
// ONPAIR data pages.
void ExpectOnPairPages(const std::shared_ptr<::arrow::Buffer>& file, int min_data_pages) {
  auto pages = OpenFile(file)->RowGroup(0)->GetColumnPageReader(0);
  std::shared_ptr<Page> page = pages->NextPage();
  ASSERT_NE(page, nullptr);
  ASSERT_EQ(page->type(), PageType::DICTIONARY_PAGE);
  EXPECT_EQ(static_cast<const DictionaryPage&>(*page).encoding(), Encoding::ONPAIR);
  int data_pages = 0;
  while ((page = pages->NextPage()) != nullptr) {
    ASSERT_NE(page->type(), PageType::DICTIONARY_PAGE);
    EXPECT_EQ(static_cast<const DataPage&>(*page).encoding(), Encoding::ONPAIR);
    ++data_pages;
  }
  EXPECT_GE(data_pages, min_data_pages);
}

class OnPairRoundTrip
    : public ::testing::TestWithParam<
          std::tuple<ParquetDataPageVersion, Compression::type, int64_t>> {};

TEST_P(OnPairRoundTrip, NullableStrings) {
  const auto [version, codec, page_size] = GetParam();
  if (!IsCodecSupported(codec)) GTEST_SKIP() << "codec not built";
  auto table = OneColumn(TextColumn(20000, /*nulls=*/true));
  auto file = Write(*table, OnPairProperties(version, codec, page_size));
  // Under zstd these 6,000-row chunks are small enough for PLAIN to store smaller,
  // dictionary page included, and the writer then writes PLAIN; CompressedChunks and
  // NeverLargerThanPlain cover that choice.
  if (codec == Compression::UNCOMPRESSED) {
    ExpectChunkEncodings(file, Encoding::ONPAIR);
    // The writer checks the page size after each batch of 1,024 values, so a 6,000-row
    // group at 4 KiB pages has about six.
    ExpectOnPairPages(file, page_size == 4096 ? 5 : 1);
  }
  ::arrow::AssertTablesEqual(*table, *Read(file));
}

INSTANTIATE_TEST_SUITE_P(
    PagesAndCodecs, OnPairRoundTrip,
    ::testing::Combine(::testing::Values(ParquetDataPageVersion::V1,
                                         ParquetDataPageVersion::V2),
                       ::testing::Values(Compression::UNCOMPRESSED, Compression::ZSTD),
                       ::testing::Values(int64_t{4096}, int64_t{1} << 20)));

template <typename Builder>
void RequiredStringsRoundTrip() {
  auto table = OneColumn(TextColumn<Builder>(9000, /*nulls=*/false), /*nullable=*/false);
  auto file = Write(*table, OnPairProperties(ParquetDataPageVersion::V2,
                                             Compression::UNCOMPRESSED, 8192));
  ExpectChunkEncodings(file, Encoding::ONPAIR);
  EXPECT_EQ(Values(*table->column(0)), Values(*Read(file)->column(0)))
      << table->column(0)->type()->ToString();
}

TEST(OnPair, RequiredLargeViewAndBinaryValues) {
  RequiredStringsRoundTrip<::arrow::LargeStringBuilder>();
  RequiredStringsRoundTrip<::arrow::StringViewBuilder>();
  RequiredStringsRoundTrip<::arrow::BinaryBuilder>();
}

TEST(OnPair, EmptyAndAllNullColumns) {
  ::arrow::StringBuilder empty_values, nulls;
  for (int i = 0; i < 500; ++i) {
    ARROW_EXPECT_OK(empty_values.Append(""));
    ARROW_EXPECT_OK(nulls.AppendNull());
  }
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<::arrow::Array> a, empty_values.Finish());
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<::arrow::Array> b, nulls.Finish());
  for (const auto& values : {a, b, a->Slice(0, 0)}) {
    auto table = OneColumn(values);
    auto file = Write(*table, OnPairProperties(ParquetDataPageVersion::V1,
                                               Compression::UNCOMPRESSED, 1 << 20));
    ::arrow::AssertTablesEqual(*table, *Read(file));
  }
}

TEST(OnPair, FallsBackToPlainOnRandomBytes) {
  auto table = OneColumn(RandomBytes(5000));
  auto file = Write(*table, OnPairProperties(ParquetDataPageVersion::V1,
                                             Compression::UNCOMPRESSED, 1 << 20));
  ExpectChunkEncodings(file, Encoding::PLAIN);
  ::arrow::AssertTablesEqual(*table, *Read(file));
}

TEST(OnPair, SkipThenRead) {
  auto values = TextColumn(5000, /*nulls=*/false);
  auto table = OneColumn(values, /*nullable=*/false);
  auto file = Write(*table, OnPairProperties(ParquetDataPageVersion::V1,
                                             Compression::UNCOMPRESSED, 4096));
  auto reader = OpenFile(file);
  auto column = std::static_pointer_cast<ByteArrayReader>(reader->RowGroup(0)->Column(0));
  const auto& strings = static_cast<const ::arrow::StringArray&>(*values);
  int64_t row = 0;
  for (int64_t skip : {1234, 1, 0, 777}) {
    row += column->Skip(skip);
    ByteArray value;
    int64_t read = 0;
    column->ReadBatch(1, nullptr, nullptr, &value, &read);
    ASSERT_EQ(read, 1);
    EXPECT_EQ(std::string(reinterpret_cast<const char*>(value.ptr), value.len),
              strings.GetString(row))
        << "row " << row;
    ++row;
  }
}

TEST(OnPair, ReadAsArrowDictionary) {
  auto table = OneColumn(TextColumn(8000, /*nulls=*/true));
  auto file = Write(*table, OnPairProperties(ParquetDataPageVersion::V1,
                                             Compression::UNCOMPRESSED, 8192));
  ArrowReaderProperties props;
  props.set_read_dictionary(0, true);
  auto read = Read(file, props);
  ASSERT_EQ(read->column(0)->type()->id(), ::arrow::Type::DICTIONARY);
  EXPECT_EQ(Values(*table->column(0)), Values(*read->column(0)));
}

class HoldLimit {
 public:
  explicit HoldLimit(int64_t bytes) : saved_(OnPairHoldLimit()) {
    SetOnPairHoldLimitForTesting(bytes);
  }
  ~HoldLimit() { SetOnPairHoldLimitForTesting(saved_); }

 private:
  int64_t saved_;
};

// With a 32 KiB hold limit the dictionary is trained on the first values of each
// chunk and the later pages are coded against it as they are cut.
TEST(OnPair, TrainsOnPrefixAndStreams) {
  HoldLimit limit(32 << 10);
  auto table = OneColumn(TextColumn(20000, /*nulls=*/true));
  for (auto version : {ParquetDataPageVersion::V1, ParquetDataPageVersion::V2}) {
    for (auto codec : {Compression::UNCOMPRESSED, Compression::ZSTD}) {
      if (!IsCodecSupported(codec)) continue;
      auto file = Write(*table, OnPairProperties(version, codec, 4096));
      if (codec == Compression::UNCOMPRESSED) {
        ExpectChunkEncodings(file, Encoding::ONPAIR);
        ExpectOnPairPages(file, 5);
      }
      ::arrow::AssertTablesEqual(*table, *Read(file));
    }
  }
}

// In a chunk large enough for its dictionary page to pay off, OnPair pages are written
// and compressed under zstd, V1 and V2.
TEST(OnPair, CompressedChunks) {
  if (!IsCodecSupported(Compression::ZSTD)) GTEST_SKIP() << "zstd not built";
  auto table = OneColumn(TextColumn(60000, /*nulls=*/true));
  for (auto version : {ParquetDataPageVersion::V1, ParquetDataPageVersion::V2}) {
    auto props = WriterProperties::Builder()
                     .encoding("s", Encoding::ONPAIR)
                     ->data_page_version(version)
                     ->compression(Compression::ZSTD)
                     ->max_row_group_length(60000)
                     ->build();
    auto file = Write(*table, props);
    ExpectChunkEncodings(file, Encoding::ONPAIR);
    ExpectOnPairPages(file, 1);
    ::arrow::AssertTablesEqual(*table, *Read(file));
  }
}

// The hold limit counts everything held, offsets included: 2 million empty values
// have no value bytes, but holding them all would keep 8 MB of offsets. With a
// 256 KiB limit the writer trains early and its pool never comes near that.
TEST(OnPair, HoldLimitCountsOffsets) {
  HoldLimit limit(256 << 10);
  const int64_t n = 2000000;
  std::vector<int32_t> zeros(n + 1, 0);
  auto values = std::make_shared<::arrow::StringArray>(
      n, ::arrow::Buffer::FromVector(std::move(zeros)), ::arrow::Buffer::FromString(""));
  auto table = OneColumn(values, /*nullable=*/false);
  // The writer's buffers come from the properties' pool.
  ::arrow::ProxyMemoryPool pool(::arrow::default_memory_pool());
  auto props = WriterProperties::Builder()
                   .memory_pool(&pool)
                   ->encoding("s", Encoding::ONPAIR)
                   ->data_pagesize(64 << 10)
                   ->max_row_group_length(n)
                   ->build();
  auto sink = CreateOutputStream();
  PARQUET_THROW_NOT_OK(::parquet::arrow::WriteTable(*table, &pool, sink, n, props));
  PARQUET_ASSIGN_OR_THROW(auto file, sink->Finish());
  EXPECT_LT(pool.max_memory(), int64_t{3} << 20);
  ::arrow::AssertTablesEqual(*table, *Read(file));
}

// The prefix decides: random bytes first make the chunk PLAIN, held pages and the
// pages streamed after them alike.
TEST(OnPair, PlainPrefixStreamsPlain) {
  HoldLimit limit(16 << 10);
  ::arrow::BinaryBuilder builder;
  std::mt19937 rng(3);
  for (int i = 0; i < 6000; ++i) {
    std::string v = i < 1000 ? std::string(32, '\0')
                             : "https://www.example.com/item/" + std::to_string(i % 50);
    if (i < 1000) {
      for (char& c : v) c = static_cast<char>(rng());
    }
    ARROW_EXPECT_OK(builder.Append(v));
  }
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<::arrow::Array> values, builder.Finish());
  auto table = OneColumn(values);
  auto file = Write(*table, OnPairProperties(ParquetDataPageVersion::V1,
                                             Compression::UNCOMPRESSED, 4096));
  ExpectChunkEncodings(file, Encoding::PLAIN);
  ::arrow::AssertTablesEqual(*table, *Read(file));
}

// A chunk trained whole is written as ONPAIR only when that is smaller than PLAIN
// under the same compressor, so an ONPAIR file is never larger than the PLAIN one by
// more than the bytes the metadata spends naming the encoding.
TEST(OnPair, NeverLargerThanPlain) {
  std::mt19937 rng(11);
  ::arrow::BinaryBuilder repeated;
  std::string blob(1000, '\0');
  for (char& c : blob) c = static_cast<char>(rng());
  for (int i = 0; i < 3000; ++i) ARROW_EXPECT_OK(repeated.Append(blob));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<::arrow::Array> repeated_values,
                       repeated.Finish());
  for (const auto& values :
       {TextColumn(20000, /*nulls=*/false), RandomBytes(5000), repeated_values}) {
    auto table = OneColumn(values);
    for (auto codec : {Compression::UNCOMPRESSED, Compression::ZSTD}) {
      if (!IsCodecSupported(codec)) continue;
      auto onpair =
          Write(*table, OnPairProperties(ParquetDataPageVersion::V2, codec, 1 << 20));
      auto plain = Write(*table, WriterProperties::Builder()
                                     .disable_dictionary()
                                     ->encoding(Encoding::PLAIN)
                                     ->data_page_version(ParquetDataPageVersion::V2)
                                     ->compression(codec)
                                     ->max_row_group_length(6000)
                                     ->build());
      EXPECT_LE(onpair->size(), plain->size() + 64)
          << values->type()->ToString() << " "
          << ::arrow::util::Codec::GetCodecAsString(codec);
      ::arrow::AssertTablesEqual(*table, *Read(onpair));
    }
  }
}

// Repeated and nested strings: lists with nulls, empty lists and null elements, and
// a string inside an optional struct, across pages and row groups.
TEST(OnPair, ListAndStructColumns) {
  auto strings = std::make_shared<::arrow::StringBuilder>();
  ::arrow::ListBuilder lists(::arrow::default_memory_pool(), strings);
  std::mt19937 rng(5);
  for (int i = 0; i < 8000; ++i) {
    if (i % 11 == 0) {
      ARROW_EXPECT_OK(lists.AppendNull());
      continue;
    }
    ARROW_EXPECT_OK(lists.Append());
    for (int k = 0; k < static_cast<int>(rng() % 5); ++k) {
      if ((i + k) % 7 == 0) {
        ARROW_EXPECT_OK(strings->AppendNull());
      } else {
        ARROW_EXPECT_OK(strings->Append("value " + std::to_string((i * 31 + k) % 997)));
      }
    }
  }
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<::arrow::Array> list_values, lists.Finish());

  auto inner = TextColumn(8000, /*nulls=*/true);
  std::vector<uint8_t> valid(8000);
  for (int i = 0; i < 8000; ++i) valid[i] = i % 13 != 0;
  ASSERT_OK_AND_ASSIGN(auto validity, ::arrow::internal::BytesToBits(valid));
  auto struct_type = ::arrow::struct_({::arrow::field("s", ::arrow::utf8())});
  auto struct_values = std::make_shared<::arrow::StructArray>(
      struct_type, 8000, std::vector<std::shared_ptr<::arrow::Array>>{inner}, validity);

  auto schema = ::arrow::schema(
      {::arrow::field("l", list_values->type()), ::arrow::field("t", struct_type)});
  auto table = Table::Make(schema, {list_values, struct_values});
  for (auto version : {ParquetDataPageVersion::V1, ParquetDataPageVersion::V2}) {
    auto props = WriterProperties::Builder()
                     .encoding(Encoding::ONPAIR)
                     ->data_page_version(version)
                     ->data_pagesize(4096)
                     ->max_row_group_length(3000)
                     ->build();
    auto file = Write(*table, props);
    auto reader = OpenFile(file);
    for (int c = 0; c < 2; ++c) {
      const auto chunk = reader->metadata()->RowGroup(0)->ColumnChunk(c);
      const auto& encodings = chunk->encodings();
      EXPECT_NE(std::find(encodings.begin(), encodings.end(), Encoding::ONPAIR),
                encodings.end())
          << "column " << c;
    }
    ::arrow::AssertTablesEqual(*table, *Read(file));
  }
}

TEST(OnPair, PageIndexAndChecksums) {
  auto table = OneColumn(TextColumn(12000, /*nulls=*/true));
  for (auto version : {ParquetDataPageVersion::V1, ParquetDataPageVersion::V2}) {
    auto writer_props = WriterProperties::Builder()
                            .encoding("s", Encoding::ONPAIR)
                            ->data_page_version(version)
                            ->data_pagesize(4096)
                            ->max_row_group_length(6000)
                            ->enable_write_page_index()
                            ->enable_page_checksum()
                            ->build();
    auto file = Write(*table, writer_props);
    ExpectChunkEncodings(file, Encoding::ONPAIR);

    ReaderProperties reader_props;
    reader_props.set_page_checksum_verification(true);
    auto pq_reader = ParquetFileReader::Open(
        std::make_shared<::arrow::io::BufferReader>(file), reader_props);
    auto page_index = pq_reader->GetPageIndexReader();
    ASSERT_NE(page_index, nullptr);
    auto rg_index = page_index->RowGroup(0);
    ASSERT_NE(rg_index, nullptr);
    ASSERT_NE(rg_index->GetOffsetIndex(0), nullptr);
    EXPECT_GT(rg_index->GetOffsetIndex(0)->page_locations().size(), 1u);

    ::parquet::arrow::FileReaderBuilder builder;
    PARQUET_THROW_NOT_OK(
        builder.Open(std::make_shared<::arrow::io::BufferReader>(file), reader_props));
    std::unique_ptr<::parquet::arrow::FileReader> arrow_reader;
    PARQUET_THROW_NOT_OK(builder.Build(&arrow_reader));
    PARQUET_ASSIGN_OR_THROW(auto out, arrow_reader->ReadTable());
    ::arrow::AssertTablesEqual(*table, *out);
  }
}

TEST(OnPair, StreamingAllNullPagesAndReadBatchSpaced) {
  HoldLimit limit(16 << 10);
  ::arrow::StringBuilder builder;
  for (int i = 0; i < 4000; ++i) {
    ARROW_EXPECT_OK(
        builder.Append("https://example.com/item/" + std::to_string(i % 200)));
  }
  for (int i = 0; i < 3000; ++i) {
    ARROW_EXPECT_OK(builder.AppendNull());
  }
  for (int i = 0; i < 4000; ++i) {
    if (i % 5 == 0) {
      ARROW_EXPECT_OK(builder.AppendNull());
    } else {
      ARROW_EXPECT_OK(builder.Append("tail-record-payload-" + std::to_string(i % 150)));
    }
  }
  ASSERT_OK_AND_ASSIGN(auto values, builder.Finish());
  auto table = OneColumn(values, /*nullable=*/true);
  auto props = WriterProperties::Builder()
                   .encoding("s", Encoding::ONPAIR)
                   ->data_page_version(ParquetDataPageVersion::V2)
                   ->data_pagesize(4096)
                   ->max_row_group_length(table->num_rows())
                   ->build();
  auto file = Write(*table, props);
  ExpectChunkEncodings(file, Encoding::ONPAIR);
  ::arrow::AssertTablesEqual(*table, *Read(file));

  // Verify small-batch ReadBatch across held, all-null, and streamed pages.
  auto reader = OpenFile(file);
  auto col = std::static_pointer_cast<ByteArrayReader>(reader->RowGroup(0)->Column(0));
  const auto& expected = static_cast<const ::arrow::StringArray&>(*values);
  constexpr int64_t kBatch = 17;
  std::vector<int16_t> def_levels(kBatch);
  std::vector<ByteArray> batch(kBatch);
  int64_t row = 0;
  while (row < expected.length()) {
    int64_t values_read = 0;
    const int64_t levels_read =
        col->ReadBatch(kBatch, def_levels.data(), nullptr, batch.data(), &values_read);
    ASSERT_GT(levels_read, 0);
    int64_t val_idx = 0;
    for (int64_t i = 0; i < levels_read; ++i, ++row) {
      const bool valid = def_levels[i] == 1;
      EXPECT_EQ(valid, !expected.IsNull(row)) << "row " << row;
      if (valid) {
        ASSERT_LT(val_idx, values_read);
        EXPECT_EQ(std::string(reinterpret_cast<const char*>(batch[val_idx].ptr),
                              batch[val_idx].len),
                  expected.GetString(row))
            << "row " << row;
        ++val_idx;
      }
    }
    EXPECT_EQ(val_idx, values_read);
  }
  EXPECT_EQ(row, expected.length());
}

TEST(OnPair, ClosePreservesWholeChunkPruningPastHoldLimit) {
  // Choose a hold limit smaller than a single page so Close() crosses the limit on its
  // final AddDataPage(); whole_chunk must remain true so absent bytes are pruned.
  HoldLimit limit(1024);
  ::arrow::StringBuilder builder;
  for (int i = 0; i < 500; ++i) {
    ARROW_EXPECT_OK(builder.Append("aaaaabbbbbcccccdddddeeeeefffff"));
  }
  ASSERT_OK_AND_ASSIGN(auto values, builder.Finish());
  auto table = OneColumn(values, /*nullable=*/false);
  auto file = Write(*table, OnPairProperties(ParquetDataPageVersion::V1,
                                             Compression::UNCOMPRESSED, 1 << 20));
  auto pages = OpenFile(file)->RowGroup(0)->GetColumnPageReader(0);
  auto page = pages->NextPage();
  ASSERT_NE(page, nullptr);
  ASSERT_EQ(page->type(), PageType::DICTIONARY_PAGE);
  const auto& dict_page = static_cast<const DictionaryPage&>(*page);
  // Only 6 distinct ASCII letters appear, so a whole-chunk dictionary stays far below
  // the 256 literal floor that streaming mode keeps.
  EXPECT_LT(dict_page.num_values(), 256);
  ::arrow::AssertTablesEqual(*table, *Read(file));
}

TEST(OnPair, DecoderAndTestHookRejectInvalidArguments) {
  const uint8_t empty_dict[2] = {1, 0};
  EXPECT_THROW(MakeOnPairDecoder(nullptr, empty_dict, -1, ::arrow::default_memory_pool()),
               ParquetException);
  auto decoder = MakeOnPairDecoder(nullptr, empty_dict, sizeof(empty_dict),
                                   ::arrow::default_memory_pool());
  const uint8_t empty_page[6] = {1, 1, 1, 0, 0, 0};
  EXPECT_THROW(decoder->SetData(-1, empty_page, sizeof(empty_page)), ParquetException);
  EXPECT_THROW(decoder->SetData(0, empty_page, -1), ParquetException);
  ASSERT_NO_THROW(decoder->SetData(0, empty_page, sizeof(empty_page)));
  ByteArray out;
  EXPECT_THROW(decoder->Decode(&out, -1), ParquetException);
  uint8_t valid_bits = 0;
  EXPECT_THROW(decoder->DecodeSpaced(&out, 1, 2, &valid_bits, 0), ParquetException);
  EXPECT_THROW(SetOnPairWidthsForTesting({7}), ParquetException);
  EXPECT_THROW(SetOnPairWidthsForTesting({17}), ParquetException);
}

}  // namespace
}  // namespace parquet
