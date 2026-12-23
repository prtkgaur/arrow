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

// A string column through Parquet's own writer and reader, for each encoding: the
// file it writes, the time to write it and the time to read it back into an Arrow
// array. Unlike random_access_benchmark, which lays the pages out itself, every byte
// here is a real Parquet file, page headers, levels and metadata included, and OnPair
// trains with the library's defaults, as a writer would.
//
// Each corpus file on the command line becomes one required string column in one row
// group, with the writer's default 1 MiB pages, and registers, for every encoding
// below and for DICT and DICT+zstd, RLE_DICTIONARY falling back to PLAIN past the
// writer's 1 MiB dictionary page as by default,
//
//   Write/<corpus>/<encoding>   bytes_per_second of raw values; counters ratio,
//                               file_bytes and, for ONPAIR, onpair_tokens and
//                               wrote_onpair, 0 if the writer fell back to PLAIN
//   Read/<corpus>/<encoding>    bytes_per_second of raw values decoded into Arrow,
//                               opening the file and parsing its footer each time
//   ReadOpened/<corpus>/<encoding>
//                               the same from a reader opened once
//   Decode/<corpus>/<encoding>  bytes_per_second of raw values the typed column reader
//                               hands back as byte views: decompression and decoding,
//                               without page-to-Arrow building
//
// ONPAIR-8-16 is ONPAIR training every code width from 8 to 16 bits and keeping the
// smallest, against the writer's 12 and 16.
//
// Usage: onpair_parquet_benchmark [--onpair-hold-bytes=N] [--page-rows=N] <corpus>...
//        [Google Benchmark flags]
//
// --page-rows, given before the corpora, closes every data page at N rows instead of at
// the writer's default of 1 MiB or 20,000 rows, whichever comes first.
//
// --onpair-hold-bytes sets how many bytes of values the OnPair writer holds before it
// trains, 64 MiB by default; below a chunk's size, the dictionary is trained on the
// chunk's first values and the rest is coded against it.

#include <benchmark/benchmark.h>
#include <sys/resource.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "arrow/array/array_binary.h"
#include "arrow/buffer.h"
#include "arrow/io/memory.h"
#include "arrow/table.h"
#include "parquet/arrow/reader.h"
#include "parquet/arrow/writer.h"
#include "parquet/column_page.h"
#include "parquet/column_reader.h"
#include "parquet/file_reader.h"
#include "parquet/onpair/bench_common.h"
#include "parquet/onpair_encoding_internal.h"
#include "parquet/properties.h"

namespace {

constexpr size_t kDecodeBatch = 65536;

// Rows per data page when --page-rows is given, 0 for the writer's defaults.
int64_t g_page_rows = 0;

// The largest write batch of at most 1024 rows that divides `rows`, so that pages close
// at exactly `rows` rows.
int64_t BatchDividing(int64_t rows) {
  int64_t batch = std::min<int64_t>(rows, 1024);
  while (rows % batch != 0) --batch;
  return batch;
}

struct Setting {
  const char* name;
  parquet::Encoding::type encoding;
  parquet::Compression::type codec;
  // RLE_DICTIONARY first, falling back to `encoding` once the dictionary page passes
  // the writer's 1 MiB default, as Parquet's writer does by default.
  bool dictionary = false;
  // ONPAIR training every code width from 8 to 16 bits instead of 12 and 16.
  bool all_widths = false;
};

const Setting kSettings[] = {
    {"DICT", parquet::Encoding::PLAIN, parquet::Compression::UNCOMPRESSED, true},
    {"DICT+zstd", parquet::Encoding::PLAIN, parquet::Compression::ZSTD, true},
    {"PLAIN", parquet::Encoding::PLAIN, parquet::Compression::UNCOMPRESSED},
    {"PLAIN+zstd", parquet::Encoding::PLAIN, parquet::Compression::ZSTD},
    {"PLAIN+lz4", parquet::Encoding::PLAIN, parquet::Compression::LZ4},
    {"DLBA+zstd", parquet::Encoding::DELTA_LENGTH_BYTE_ARRAY, parquet::Compression::ZSTD},
    {"DLBA+lz4", parquet::Encoding::DELTA_LENGTH_BYTE_ARRAY, parquet::Compression::LZ4},
    {"DBA+zstd", parquet::Encoding::DELTA_BYTE_ARRAY, parquet::Compression::ZSTD},
    {"FSST", parquet::Encoding::FSST, parquet::Compression::UNCOMPRESSED},
    {"ONPAIR", parquet::Encoding::ONPAIR, parquet::Compression::UNCOMPRESSED},
    {"ONPAIR-8-16", parquet::Encoding::ONPAIR, parquet::Compression::UNCOMPRESSED, false,
     true},
};

struct Column {
  std::string name;
  int64_t raw_bytes;
  std::shared_ptr<arrow::Table> table;
};

Column Load(const std::string& path) {
  bench::Corpus c = bench::ReadCorpus(path);
  const int64_t n = static_cast<int64_t>(c.n_rows());
  auto data = arrow::Buffer::FromVector(std::move(c.bytes));
  std::vector<int32_t> offsets(c.offsets.begin(), c.offsets.end());
  auto values = std::make_shared<arrow::StringArray>(
      n, arrow::Buffer::FromVector(std::move(offsets)), data);
  auto schema = arrow::schema({arrow::field("s", arrow::utf8(), /*nullable=*/false)});
  return {c.name, data->size(), arrow::Table::Make(schema, {values})};
}

// The OnPair code widths are a process-wide setting, so every write sets them first.
void SetOnPairWidths(const Setting& s) {
  parquet::SetOnPairWidthsForTesting(
      s.all_widths ? std::vector<uint8_t>{8, 9, 10, 11, 12, 13, 14, 15, 16}
                   : std::vector<uint8_t>{});
}

std::shared_ptr<arrow::Buffer> Write(const Column& col, const Setting& s) {
  parquet::WriterProperties::Builder builder;
  if (s.dictionary) {
    builder.enable_dictionary();
  } else {
    builder.disable_dictionary();
  }
  if (g_page_rows > 0) {
    builder.max_rows_per_page(g_page_rows)
        ->write_batch_size(BatchDividing(g_page_rows))
        ->data_pagesize(int64_t{1} << 30);
  }
  auto props = builder.encoding(s.encoding)
                   ->compression(s.codec)
                   ->max_row_group_length(col.table->num_rows())
                   ->build();
  auto sink = parquet::CreateOutputStream();
  PARQUET_THROW_NOT_OK(parquet::arrow::WriteTable(
      *col.table, arrow::default_memory_pool(), sink, col.table->num_rows(), props));
  PARQUET_ASSIGN_OR_THROW(auto file, sink->Finish());
  return file;
}

// Tokens in the ONPAIR dictionary page of the file's first column chunk, 0 if it has
// none.
int64_t OnPairTokens(const std::shared_ptr<arrow::Buffer>& file) {
  auto reader =
      parquet::ParquetFileReader::Open(std::make_shared<arrow::io::BufferReader>(file));
  auto pages = reader->RowGroup(0)->GetColumnPageReader(0);
  std::shared_ptr<parquet::Page> page = pages->NextPage();
  if (page == nullptr || page->type() != parquet::PageType::DICTIONARY_PAGE) return 0;
  const auto& dict = static_cast<const parquet::DictionaryPage&>(*page);
  return dict.encoding() == parquet::Encoding::ONPAIR ? dict.num_values() : 0;
}

// True if every data page of the file's column chunk, bar the last, holds exactly
// `rows` values.
bool PagesHoldRows(const std::shared_ptr<arrow::Buffer>& file, int64_t rows) {
  auto reader =
      parquet::ParquetFileReader::Open(std::make_shared<arrow::io::BufferReader>(file));
  auto pages = reader->RowGroup(0)->GetColumnPageReader(0);
  int64_t previous = rows;
  while (std::shared_ptr<parquet::Page> page = pages->NextPage()) {
    if (page->type() == parquet::PageType::DICTIONARY_PAGE) continue;
    if (previous != rows) return false;
    previous = static_cast<const parquet::DataPage&>(*page).num_values();
    if (previous > rows) return false;
  }
  return true;
}

// Minor page faults the process has taken so far: the first write to freshly mapped
// memory.
int64_t MinorFaults() {
  rusage usage;
  getrusage(RUSAGE_SELF, &usage);
  return usage.ru_minflt;
}

std::shared_ptr<arrow::Table> Read(const std::shared_ptr<arrow::Buffer>& file) {
  std::unique_ptr<parquet::arrow::FileReader> reader;
  PARQUET_ASSIGN_OR_THROW(
      reader, parquet::arrow::OpenFile(std::make_shared<arrow::io::BufferReader>(file),
                                       arrow::default_memory_pool()));
  PARQUET_ASSIGN_OR_THROW(auto out, reader->ReadTable());
  return out;
}

// Reads every value of the file's column through the typed reader into `values`, a
// batch at a time, and returns the number of values and their total length. With
// `source`, also checks each value against the source column and exits on a mismatch.
std::pair<int64_t, int64_t> DecodeValues(parquet::ParquetFileReader& file,
                                         std::vector<parquet::ByteArray>* values,
                                         const arrow::StringArray* source = nullptr) {
  auto column =
      std::static_pointer_cast<parquet::ByteArrayReader>(file.RowGroup(0)->Column(0));
  int64_t rows = 0;
  int64_t bytes = 0;
  while (column->HasNext()) {
    int64_t read = 0;
    column->ReadBatch(static_cast<int64_t>(values->size()), nullptr, nullptr,
                      values->data(), &read);
    for (int64_t i = 0; i < read; ++i) {
      const parquet::ByteArray& v = (*values)[i];
      if (source != nullptr) {
        const std::string_view want = source->GetView(rows + i);
        if (v.len != want.size() ||
            (v.len > 0 && std::memcmp(v.ptr, want.data(), v.len) != 0)) {
          std::fprintf(stderr, "decoded value %lld differs from the source\n",
                       static_cast<long long>(rows + i));
          std::exit(1);
        }
      }
      bytes += v.len;
    }
    rows += read;
  }
  return {rows, bytes};
}

// True if the column chunk lists `encoding` among the encodings of its pages.
bool ChunkUses(const std::shared_ptr<arrow::Buffer>& file,
               parquet::Encoding::type encoding) {
  auto reader =
      parquet::ParquetFileReader::Open(std::make_shared<arrow::io::BufferReader>(file));
  const auto chunk = reader->metadata()->RowGroup(0)->ColumnChunk(0);
  for (parquet::Encoding::type e : chunk->encodings()) {
    if (e == encoding) return true;
  }
  return false;
}

void Register(std::shared_ptr<Column> col) {
  for (const Setting& s : kSettings) {
    if (!parquet::IsCodecSupported(s.codec)) continue;
    // Write once up front to check the round trip and record the file size.
    SetOnPairWidths(s);
    auto file = std::make_shared<std::shared_ptr<arrow::Buffer>>(Write(*col, s));
    if (!Read(*file)->column(0)->Equals(*col->table->column(0))) {
      std::fprintf(stderr, "%s %s: the file does not read back\n", col->name.c_str(),
                   s.name);
      std::exit(1);
    }
    auto reader =
        std::shared_ptr<parquet::ParquetFileReader>(parquet::ParquetFileReader::Open(
            std::make_shared<arrow::io::BufferReader>(*file)));
    auto values = std::make_shared<std::vector<parquet::ByteArray>>(kDecodeBatch);
    const auto* source =
        static_cast<const arrow::StringArray*>(col->table->column(0)->chunk(0).get());
    if (DecodeValues(*reader, values.get(), source) !=
        std::make_pair(col->table->num_rows(), col->raw_bytes)) {
      std::fprintf(stderr, "%s %s: the typed reader returns other values\n",
                   col->name.c_str(), s.name);
      std::exit(1);
    }
    // The writer falls back from ONPAIR to PLAIN by design when that stores the column
    // smaller, so ONPAIR reports which one it wrote; every other setting must have used
    // the encoding it names. Dictionary settings may end in either encoding.
    const bool used_encoding = ChunkUses(*file, s.encoding);
    if (!used_encoding && !s.dictionary && s.encoding != parquet::Encoding::ONPAIR) {
      std::fprintf(stderr, "%s %s: the file does not use the encoding\n",
                   col->name.c_str(), s.name);
      std::exit(1);
    }
    // A dictionary page falling back to plain closes a data page early, so the dictionary
    // settings are not checked for page size.
    if (g_page_rows > 0 && !s.dictionary && !PagesHoldRows(*file, g_page_rows)) {
      std::fprintf(stderr, "%s %s: the pages do not hold %lld rows\n", col->name.c_str(),
                   s.name, static_cast<long long>(g_page_rows));
      std::exit(1);
    }
    const double ratio =
        static_cast<double>(col->raw_bytes) / static_cast<double>((*file)->size());
    const double file_bytes = static_cast<double>((*file)->size());
    const double tokens = static_cast<double>(OnPairTokens(*file));
    benchmark::RegisterBenchmark(
        ("Write/" + col->name + "/" + s.name).c_str(),
        [col, s, ratio, file_bytes, tokens, used_encoding](benchmark::State& state) {
          SetOnPairWidths(s);
          for (auto _ : state) benchmark::DoNotOptimize(Write(*col, s));
          state.SetBytesProcessed(state.iterations() * col->raw_bytes);
          state.SetItemsProcessed(state.iterations() * col->table->num_rows());
          state.counters["ratio"] = ratio;
          state.counters["file_bytes"] = file_bytes;
          if (tokens > 0) state.counters["onpair_tokens"] = tokens;
          if (s.encoding == parquet::Encoding::ONPAIR) {
            state.counters["wrote_onpair"] = used_encoding ? 1 : 0;
          }
        });
    benchmark::RegisterBenchmark(
        ("Read/" + col->name + "/" + s.name).c_str(),
        [col, file](benchmark::State& state) {
          const int64_t faults = MinorFaults();
          for (auto _ : state) {
            benchmark::DoNotOptimize(Read(*file));
            benchmark::ClobberMemory();
          }
          state.SetBytesProcessed(state.iterations() * col->raw_bytes);
          state.SetItemsProcessed(state.iterations() * col->table->num_rows());
          state.counters["page_faults"] =
              benchmark::Counter(static_cast<double>(MinorFaults() - faults),
                                 benchmark::Counter::kAvgIterations);
        });
    benchmark::RegisterBenchmark(
        ("ReadOpened/" + col->name + "/" + s.name).c_str(),
        [col, file](benchmark::State& state) {
          std::unique_ptr<parquet::arrow::FileReader> reader;
          PARQUET_ASSIGN_OR_THROW(
              reader,
              parquet::arrow::OpenFile(std::make_shared<arrow::io::BufferReader>(*file),
                                       arrow::default_memory_pool()));
          const int64_t faults = MinorFaults();
          for (auto _ : state) {
            std::shared_ptr<arrow::ChunkedArray> out;
            PARQUET_THROW_NOT_OK(reader->ReadColumn(0, &out));
            benchmark::DoNotOptimize(out);
            benchmark::ClobberMemory();
          }
          state.SetBytesProcessed(state.iterations() * col->raw_bytes);
          state.SetItemsProcessed(state.iterations() * col->table->num_rows());
          state.counters["page_faults"] =
              benchmark::Counter(static_cast<double>(MinorFaults() - faults),
                                 benchmark::Counter::kAvgIterations);
        });
    benchmark::RegisterBenchmark(
        ("Decode/" + col->name + "/" + s.name).c_str(),
        [col, reader, values](benchmark::State& state) {
          for (auto _ : state) {
            benchmark::DoNotOptimize(DecodeValues(*reader, values.get()));
            benchmark::ClobberMemory();
          }
          state.SetBytesProcessed(state.iterations() * col->raw_bytes);
          state.SetItemsProcessed(state.iterations() * col->table->num_rows());
        });
  }
}

}  // namespace

int main(int argc, char** argv) {
  benchmark::Initialize(&argc, argv);
  const std::string hold = "--onpair-hold-bytes=";
  const std::string page_rows = "--page-rows=";
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg.rfind(hold, 0) == 0) {
      parquet::SetOnPairHoldLimitForTesting(std::stoll(arg.substr(hold.size())));
    } else if (arg.rfind(page_rows, 0) == 0) {
      g_page_rows = std::stoll(arg.substr(page_rows.size()));
    } else {
      Register(std::make_shared<Column>(Load(arg)));
    }
  }
  benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();
  return 0;
}
