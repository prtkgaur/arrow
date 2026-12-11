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

#include <memory>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include "arrow/array/array_binary.h"
#include "arrow/array/array_dict.h"
#include "arrow/array/builder_binary.h"
#include "arrow/io/memory.h"
#include "arrow/table.h"
#include "arrow/testing/gtest_util.h"
#include "parquet/arrow/reader.h"
#include "parquet/arrow/writer.h"
#include "parquet/column_page.h"
#include "parquet/column_reader.h"
#include "parquet/file_reader.h"
#include "parquet/metadata.h"
#include "parquet/properties.h"

namespace parquet {
namespace {

using ::arrow::Table;

// `n` strings: URLs, words, empty values, single bytes of every value and long runs,
// with a null at every seventh row when `nulls` is set, in an array built by Builder.
template <typename Builder = ::arrow::StringBuilder>
std::shared_ptr<::arrow::Array> TextColumn(int n, bool nulls) {
  Builder builder;
  for (int i = 0; i < n; ++i) {
    if (nulls && i % 7 == 3) {
      ARROW_EXPECT_OK(builder.AppendNull());
      continue;
    }
    std::string v;
    switch (i % 5) {
      case 0:
        v = "https://www.example.com/catalog/item/" + std::to_string(i % 977);
        break;
      case 1:
        v = "the quick brown fox jumps over " + std::to_string(i % 31);
        break;
      case 2:
        v = "";
        break;
      case 3:
        v = std::string(1, static_cast<char>(i % 256));
        break;
      default:
        v = std::string(100 + i % 50, static_cast<char>('a' + i % 3));
        break;
    }
    ARROW_EXPECT_OK(builder.Append(v));
  }
  std::shared_ptr<::arrow::Array> out;
  ARROW_EXPECT_OK(builder.Finish(&out));
  return out;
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
  std::shared_ptr<::arrow::Array> out;
  ARROW_EXPECT_OK(builder.Finish(&out));
  return out;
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

std::shared_ptr<Table> Read(const std::shared_ptr<::arrow::Buffer>& file,
                            const ArrowReaderProperties& props = {}) {
  ::parquet::arrow::FileReaderBuilder builder;
  PARQUET_THROW_NOT_OK(builder.Open(std::make_shared<::arrow::io::BufferReader>(file)));
  builder.properties(props);
  std::unique_ptr<::parquet::arrow::FileReader> reader;
  PARQUET_THROW_NOT_OK(builder.Build(&reader));
  std::shared_ptr<Table> out;
  PARQUET_THROW_NOT_OK(reader->ReadTable(&out));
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
  ExpectChunkEncodings(file, Encoding::ONPAIR);
  // The writer checks the page size after each batch of 1,024 values, so a 6,000-row
  // group at 4 KiB pages has about six.
  ExpectOnPairPages(file, page_size == 4096 ? 5 : 1);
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
  std::shared_ptr<::arrow::Array> a, b;
  ARROW_EXPECT_OK(empty_values.Finish(&a));
  ARROW_EXPECT_OK(nulls.Finish(&b));
  for (const auto& values : {a, b, a->Slice(0, 0)}) {
    auto table = OneColumn(values);
    auto file = Write(*table, OnPairProperties(ParquetDataPageVersion::V1,
                                               Compression::UNCOMPRESSED, 1 << 20));
    ::arrow::AssertTablesEqual(*table, *Read(file));
  }
}

// Values OnPair cannot store smaller than PLAIN are written as PLAIN pages, with no
// dictionary page.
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

}  // namespace
}  // namespace parquet
