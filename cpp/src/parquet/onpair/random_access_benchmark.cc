// Licensed to the Apache Software Foundation (ASF) under one or more
// contributor license agreements. See the NOTICE file distributed with this
// work for additional information regarding copyright ownership. The ASF
// licenses this file to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
// WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
// License for the specific language governing permissions and limitations
// under the License.

// What does it cost to read some rows of a string column, rather than all of them?
//
// A query engine often wants a few rows: a point lookup, a join probe, or the
// survivors of a filter on another column. This benchmark lays every codec out the
// way a Parquet column chunk is laid out and measures those reads, beside encoding
// and decoding the whole column.
//
// Layout. Every codec splits the column into the same pages: a page ends once its
// PLAIN encoding reaches 1 MiB, Parquet's default data page size. Anything
// column-wide -- an RLE_DICTIONARY dictionary page, an FSST symbol table, an
// OnPair dictionary -- is stored once per column chunk and charged once.
//
//   * Parquet pages (PLAIN, DELTA_LENGTH_BYTE_ARRAY, DELTA_BYTE_ARRAY,
//     RLE_DICTIONARY), alone or under zstd(1) / lz4, through libparquet's own
//     encoders and decoders. To read row r a reader decompresses r's page and
//     decodes the page's values up to r. Nothing in the format lets it start later.
//
//   * FSST and OnPair pages: the compressed rows, one bit-packed length per row
//     (compressed bytes for FSST, codes for OnPair), and an index that holds the
//     page offset of every 64th row. To read row r a reader takes the offset of
//     the nearest indexed row at or before r, adds at most 63 lengths, and decodes
//     r alone. The index costs about half a bit per row and is charged. OnPair's
//     dictionary and data pages are the stored format of onpair_page.h; FSST's
//     pages are laid out here.
//
// Every read starts from a resident column chunk: the bytes are in memory and the
// column-wide structure is already decoded, which is what a reader holds once it
// has opened the chunk. Building that state is timed on its own ("load").
//
// Measured per corpus and codec, each a median of repeated runs on one core:
//
//   ratio       raw bytes / stored bytes, with this paged layout
//   encode      MiB/s of raw input, training and page compression included; for
//               OnPair-auto that includes training every candidate budget
//   load        microseconds to turn the stored chunk-level structure into the
//               reader's form
//   scan        MiB/s reconstructing every row; OnPair's scan also checks each page
//               and writes its Arrow offsets, the other codecs write the bytes only
//   lookup      nanoseconds to read one row, drawn uniformly, with nothing reused
//               from the previous read
//   select_P    milliseconds to read a uniform random P% of the rows, in row order,
//               reusing work across rows of one page where the format allows it
//
// For OnPair, two other ways to store the dictionary page are priced beside the
// stored one, whose token lengths take 4 bits each: the sorted tokens as
// DELTA_BYTE_ARRAY values, and the tokens grouped by length behind one count per
// length. Both keep the version byte and token count. Timed per corpus:
//
//   dict_load_us      the stored dictionary page into the decoder's 16-byte slots
//   dict_dba_load_us  the same from the DELTA_BYTE_ARRAY form, through libparquet's
//                     decoder
//
// Build (from the repo root), with libparquet from an -O3 build in cpp/build-ra:
//   g++ -std=c++20 -O3 -march=native -Icpp/src -Icpp/build-ra/src -Icpp/thirdparty/fsst
//   cpp/thirdparty/fsst/libfsst.cpp cpp/thirdparty/fsst/fsst_avx512.cpp
//   cpp/src/parquet/onpair/onpair.cc cpp/src/parquet/onpair/random_access_benchmark.cc
//   cpp/build-ra/release/libparquet.so cpp/build-ra/release/libarrow.so
//   /usr/lib64/libzstd.so.1 /usr/lib64/liblz4.so.1
//   -Wl,-rpath,$PWD/cpp/build-ra/release -o /tmp/random_access_bench
//
//   plus the include directory and libbenchmark.a of a Google Benchmark install. The
//   CMake target, parquet-onpair-random-access-benchmark, links all of these.
//
// Run:  taskset -c <idle core> /tmp/random_access_bench <corpora_dir> [name filter]
// Output is one tab-separated line per measurement: corpus, codec, metric, value.
//
// --page-bytes=N cuts pages at N bytes of PLAIN instead of 1 MiB, and --codecs=a,b
// measures only the codecs with those labels, e.g. --codecs=PLAIN+zstd(1),OnPair-auto.
// Every codec is charged a page header per data page and per chunk-level page.
//
// With --gbench before the other arguments, the corpora matching the filter are
// encoded and checked the same way, and the whole-column scan and the single-row
// reads are then timed by Google Benchmark instead, as Scan/<corpus>/<codec> and
// Lookup/<corpus>/<codec>, so their medians come with a spread over repetitions;
// Google Benchmark's own flags follow. Each Lookup iteration reads kLookupBatch rows.

#include <benchmark/benchmark.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "arrow/buffer.h"
#include "fsst.h"
#include "parquet/encoding.h"
#include "parquet/onpair/bench_common.h"
#include "parquet/onpair/onpair.h"
#include "parquet/onpair/onpair_page.h"
#include "parquet/schema.h"
#include "parquet/types.h"

namespace op = parquet::onpair;

namespace {

using namespace bench;  // NOLINT(build/namespaces)

// A page ends once its PLAIN encoding reaches this size; --page-bytes=N changes it.
size_t g_page_bytes = size_t{1} << 20;
constexpr size_t kIndexStride = 64;

// Framing charged to every codec alike: a Parquet page header, with statistics left out
// about this size in thrift, for each data page and for each chunk-level page (the
// dictionary page, the FSST symbol table, the OnPair dictionary).
constexpr size_t kPageHeaderBytes = 24;

// Trailing bytes after every bit-packed array, so ReadBits can load a whole word.
constexpr size_t kBitPad = 8;

constexpr int kRepeats = 5;
constexpr double kMinTimedSeconds = 0.1;
constexpr size_t kLookupRows = 20000;
constexpr size_t kLookupBatch = 64;
constexpr size_t kCheckedLookups = 1000;
constexpr double kSelectFractions[] = {0.0001, 0.001, 0.01, 0.1};

// --- Pages and bit-packed side arrays ----------------------------------------

// Row ranges shared by every codec: page p holds rows [first[p], first[p + 1]).
struct Pages {
  std::vector<uint32_t> first;

  size_t count() const { return first.size() - 1; }
  size_t rows(size_t p) const { return first[p + 1] - first[p]; }
  size_t PageOf(size_t row) const {
    return static_cast<size_t>(std::upper_bound(first.begin(), first.end(), row) -
                               first.begin()) -
           1;
  }
};

Pages SplitPages(const Corpus& c) {
  Pages pages;
  pages.first.push_back(0);
  size_t plain = 0;
  for (size_t r = 0; r < c.n_rows(); ++r) {
    plain += 4 + (c.offsets[r + 1] - c.offsets[r]);
    if (plain >= g_page_bytes) {
      pages.first.push_back(static_cast<uint32_t>(r + 1));
      plain = 0;
    }
  }
  if (pages.first.back() != c.n_rows()) {
    pages.first.push_back(static_cast<uint32_t>(c.n_rows()));
  }
  return pages;
}

inline uint64_t ReadBits(const uint8_t* p, size_t bitpos, size_t bits) {
  uint64_t w;
  std::memcpy(&w, p + (bitpos >> 3), 8);
  return (w >> (bitpos & 7)) & ((uint64_t{1} << bits) - 1);
}

// A bit-packed array of unsigned values. `bytes` is the stored size; `data` keeps
// kBitPad more for the reader's word loads.
struct Packed {
  std::vector<uint8_t> data;
  size_t bits = 0;
  size_t bytes = 0;

  uint64_t operator[](size_t i) const { return ReadBits(data.data(), i * bits, bits); }
};

Packed Pack(const std::vector<uint64_t>& vals) {
  uint64_t max = 0;
  for (uint64_t v : vals) max = std::max(max, v);
  Packed out;
  out.bits = std::max<size_t>(1, BitWidth(max));
  out.bytes = BitPackedBytes(vals.size(), out.bits);
  out.data.assign(out.bytes + kBitPad, 0);
  for (size_t i = 0; i < vals.size(); ++i) {
    const size_t pos = i * out.bits;
    for (size_t b = 0; b < out.bits; ++b) {
      if ((vals[i] >> b) & 1) out.data[(pos + b) >> 3] |= uint8_t(1u << ((pos + b) & 7));
    }
  }
  return out;
}

// Per-row lengths within a page plus the offset of every kIndexStride-th row: how
// FSST pages find a row without decoding the rows before it.
struct RowLocator {
  Packed lengths;
  Packed index;

  size_t StoredBytes() const { return lengths.bytes + index.bytes; }

  // Offset (in the page's own unit) and length of the page's i-th row.
  std::pair<size_t, size_t> Locate(size_t i) const {
    const size_t block = i / kIndexStride;
    size_t offset = index[block];
    for (size_t k = block * kIndexStride; k < i; ++k) offset += lengths[k];
    return {offset, lengths[i]};
  }
};

RowLocator MakeLocator(const std::vector<uint64_t>& lengths) {
  std::vector<uint64_t> index;
  uint64_t offset = 0;
  for (size_t i = 0; i < lengths.size(); ++i) {
    if (i % kIndexStride == 0) index.push_back(offset);
    offset += lengths[i];
  }
  return RowLocator{Pack(lengths), Pack(index)};
}

// Rows of `rows` (ascending) that fall in page p: [begin, end) into `rows`.
template <typename Fn>
void ForEachPageRun(const Pages& pages, const uint32_t* rows, size_t n, Fn fn) {
  size_t i = 0;
  while (i < n) {
    const size_t p = pages.PageOf(rows[i]);
    size_t j = i + 1;
    while (j < n && rows[j] < pages.first[p + 1]) ++j;
    fn(p, i, j);
    i = j;
  }
}

// --- Codecs -------------------------------------------------------------------

class PagedCodec {
 public:
  virtual ~PagedCodec() = default;
  virtual std::string label() const = 0;
  // Encode the whole column chunk.
  virtual void Encode(const Corpus& c, const Pages& pages) = 0;
  virtual size_t StoredBytes() const = 0;
  // Decode the chunk-level structure into the reader's resident form.
  virtual void Load() = 0;
  // Reconstruct every row, concatenated, into `out`, which holds `cap` bytes.
  virtual size_t Scan(uint8_t* out, size_t cap) = 0;
  // Reconstruct the rows listed in `rows` (ascending), concatenated, into `out`, which
  // holds `cap` bytes.
  virtual size_t Fetch(const uint32_t* rows, size_t n, uint8_t* out, size_t cap) = 0;
  // Anything worth recording about the encoded form, as (metric, value) pairs.
  virtual std::vector<std::pair<std::string, double>> Notes() const { return {}; }
};

std::shared_ptr<parquet::ColumnDescriptor> ByteArrayDescr() {
  auto node = parquet::schema::PrimitiveNode::Make("ba", parquet::Repetition::REQUIRED,
                                                   parquet::Type::BYTE_ARRAY);
  return std::make_shared<parquet::ColumnDescriptor>(node, /*max_definition_level=*/0,
                                                     /*max_repetition_level=*/0);
}

std::vector<parquet::ByteArray> CorpusValues(const Corpus& c) {
  std::vector<parquet::ByteArray> vals(c.n_rows());
  for (size_t i = 0; i < c.n_rows(); ++i) {
    vals[i] = parquet::ByteArray(c.offsets[i + 1] - c.offsets[i],
                                 c.bytes.data() + c.offsets[i]);
  }
  return vals;
}

// One Parquet data page: its stored bytes and its size before the page compressor.
struct StoredPage {
  std::vector<uint8_t> bytes;
  size_t raw_size = 0;
};

// PLAIN, DELTA_LENGTH_BYTE_ARRAY and DELTA_BYTE_ARRAY data pages, and RLE_DICTIONARY
// index pages with their dictionary page. Decoded through libparquet, so the cost
// of reaching row r is whatever its decoders charge for the r values before it.
class ParquetCodec : public PagedCodec {
 public:
  ParquetCodec(parquet::Encoding::type enc, Generic g, const parquet::ColumnDescriptor* d)
      : enc_(enc), g_(g), descr_(d) {}

  std::string label() const override {
    const char* name = enc_ == parquet::Encoding::PLAIN                     ? "PLAIN"
                       : enc_ == parquet::Encoding::DELTA_LENGTH_BYTE_ARRAY ? "DLBA"
                       : enc_ == parquet::Encoding::DELTA_BYTE_ARRAY        ? "DBA"
                                                                            : "DICT";
    return std::string(name) + GenericSuffix(g_);
  }

  void Encode(const Corpus& c, const Pages& pages) override {
    pages_ = &pages;
    std::vector<parquet::ByteArray> vals = CorpusValues(c);
    data_.clear();
    max_raw_ = 0;
    if (enc_ == parquet::Encoding::RLE_DICTIONARY) {
      auto base =
          parquet::MakeEncoder(parquet::Type::BYTE_ARRAY, parquet::Encoding::PLAIN,
                               /*use_dictionary=*/true, descr_);
      auto* enc =
          dynamic_cast<parquet::TypedEncoder<parquet::ByteArrayType>*>(base.get());
      auto* dict =
          dynamic_cast<parquet::DictEncoder<parquet::ByteArrayType>*>(base.get());
      for (size_t p = 0; p < pages.count(); ++p) {
        enc->Put(vals.data() + pages.first[p], static_cast<int>(pages.rows(p)));
        std::vector<uint8_t> idx(static_cast<size_t>(enc->EstimatedDataEncodedSize()) +
                                 16);
        const int n = dict->WriteIndices(idx.data(), static_cast<int>(idx.size()));
        if (n <= 0) {
          std::fprintf(stderr, "RLE_DICTIONARY: WriteIndices failed\n");
          std::abort();
        }
        AddPage(idx.data(), static_cast<size_t>(n));
      }
      std::vector<uint8_t> page(static_cast<size_t>(dict->dict_encoded_size()));
      dict->WriteDict(page.data());
      dict_entries_ = dict->num_entries();
      dict_page_.raw_size = page.size();
      dict_page_.bytes = GenericCompress(page.data(), page.size(), g_);
      max_raw_ = std::max(max_raw_, page.size());
    } else {
      for (size_t p = 0; p < pages.count(); ++p) {
        auto enc = parquet::MakeTypedEncoder<parquet::ByteArrayType>(enc_);
        enc->Put(vals.data() + pages.first[p], static_cast<int>(pages.rows(p)));
        auto buf = enc->FlushValues();
        AddPage(buf->data(), static_cast<size_t>(buf->size()));
      }
    }
  }

  size_t StoredBytes() const override {
    size_t total = dict_page_.bytes.size();
    if (enc_ == parquet::Encoding::RLE_DICTIONARY) total += kPageHeaderBytes;
    for (const StoredPage& p : data_) total += p.bytes.size() + kPageHeaderBytes;
    return total;
  }

  void Load() override {
    scratch_.assign(max_raw_ + 64, 0);
    if (enc_ == parquet::Encoding::RLE_DICTIONARY) {
      // SetDict copies the entries, so the dictionary page scratch is free to reuse.
      GenericDecompress(dict_page_.bytes.data(), dict_page_.bytes.size(), scratch_.data(),
                        dict_page_.raw_size, g_);
      auto plain =
          parquet::MakeTypedDecoder<parquet::ByteArrayType>(parquet::Encoding::PLAIN);
      plain->SetData(dict_entries_, scratch_.data(),
                     static_cast<int>(dict_page_.raw_size));
      auto dec = parquet::MakeDictDecoder<parquet::ByteArrayType>(descr_);
      dec->SetDict(plain.get());
      decoder_ = std::move(dec);
    } else {
      decoder_ = parquet::MakeTypedDecoder<parquet::ByteArrayType>(enc_);
    }
    vals_.resize(MaxPageRows());
  }

  size_t Scan(uint8_t* out, size_t cap) override {
    size_t w = 0;
    for (size_t p = 0; p < pages_->count(); ++p) {
      const size_t n = pages_->rows(p);
      DecodePage(p, n);
      for (size_t i = 0; i < n; ++i) w = Append(vals_[i], out, cap, w);
    }
    return w;
  }

  size_t Fetch(const uint32_t* rows, size_t n, uint8_t* out, size_t cap) override {
    size_t w = 0;
    ForEachPageRun(*pages_, rows, n, [&](size_t p, size_t begin, size_t end) {
      const size_t first = pages_->first[p];
      DecodePage(p, rows[end - 1] - first + 1);
      for (size_t k = begin; k < end; ++k)
        w = Append(vals_[rows[k] - first], out, cap, w);
    });
    return w;
  }

 private:
  static size_t Append(const parquet::ByteArray& v, uint8_t* out, size_t cap, size_t w) {
    if (v.len > cap - w) {
      std::fprintf(stderr, "Parquet page decode overruns its output\n");
      std::abort();
    }
    std::memcpy(out + w, v.ptr, v.len);
    return w + v.len;
  }

  void AddPage(const uint8_t* p, size_t n) {
    data_.push_back(StoredPage{GenericCompress(p, n, g_), n});
    max_raw_ = std::max(max_raw_, n);
  }

  size_t MaxPageRows() const {
    size_t m = 0;
    for (size_t p = 0; p < pages_->count(); ++p) m = std::max(m, pages_->rows(p));
    return m;
  }

  // Decompress page p and decode its first `count` values into vals_.
  void DecodePage(size_t p, size_t count) {
    const StoredPage& page = data_[p];
    const uint8_t* src = page.bytes.data();
    if (g_ != Generic::kNone) {
      GenericDecompress(page.bytes.data(), page.bytes.size(), scratch_.data(),
                        page.raw_size, g_);
      src = scratch_.data();
    }
    decoder_->SetData(static_cast<int>(pages_->rows(p)), src,
                      static_cast<int>(page.raw_size));
    const int got = decoder_->Decode(vals_.data(), static_cast<int>(count));
    if (got != static_cast<int>(count)) {
      std::fprintf(stderr, "%s: short decode (%d of %zu)\n", label().c_str(), got, count);
      std::abort();
    }
  }

  parquet::Encoding::type enc_;
  Generic g_;
  const parquet::ColumnDescriptor* descr_;
  const Pages* pages_ = nullptr;
  std::vector<StoredPage> data_;
  StoredPage dict_page_;
  int dict_entries_ = 0;
  size_t max_raw_ = 0;

  std::unique_ptr<parquet::TypedDecoder<parquet::ByteArrayType>> decoder_;
  std::vector<uint8_t> scratch_;
  std::vector<parquet::ByteArray> vals_;
};

// FSST with one symbol table per column chunk. Pages hold the compressed rows back
// to back, a compressed length per row, and the row index.
class FsstCodec : public PagedCodec {
 public:
  std::string label() const override { return "FSST"; }

  void Encode(const Corpus& c, const Pages& pages) override {
    pages_ = &pages;
    const size_t n = c.n_rows();
    std::vector<size_t> len_in(n);
    std::vector<const unsigned char*> str_in(n);
    for (size_t i = 0; i < n; ++i) {
      len_in[i] = c.offsets[i + 1] - c.offsets[i];
      str_in[i] = c.bytes.data() + c.offsets[i];
    }
    fsst_encoder_t* enc = fsst_create(n, len_in.data(), str_in.data(), 0);
    std::vector<uint8_t> stream(7 * n + 2 * c.raw_bytes() + 16);
    std::vector<size_t> len_out(n);
    std::vector<unsigned char*> str_out(n);
    if (fsst_compress(enc, n, len_in.data(), str_in.data(), stream.size(), stream.data(),
                      len_out.data(), str_out.data()) != n) {
      std::fprintf(stderr, "FSST: compression ran out of space\n");
      std::abort();
    }
    unsigned char table[FSST_MAXHEADER];
    table_.assign(table, table + fsst_export(enc, table));
    fsst_destroy(enc);

    pages_data_.clear();
    for (size_t p = 0; p < pages.count(); ++p) {
      const size_t first = pages.first[p];
      const size_t rows = pages.rows(p);
      std::vector<uint64_t> lengths(len_out.begin() + first,
                                    len_out.begin() + first + rows);
      size_t bytes = 0;
      for (uint64_t l : lengths) bytes += l;
      Page page;
      // A row's compressed bytes start where the previous row's end, so the page's
      // stream is one contiguous slice of the column's.
      const uint8_t* begin = rows == 0 ? stream.data() : str_out[first];
      page.stream.assign(begin, begin + bytes);
      page.stream.resize(bytes + 8, 0);  // fsst_decompress reads ahead
      page.stream_bytes = bytes;
      page.locator = MakeLocator(lengths);
      pages_data_.push_back(std::move(page));
    }
  }

  size_t StoredBytes() const override {
    // Each page also stores the bit widths of its lengths and of its index, a byte each.
    size_t total = table_.size() + kPageHeaderBytes;
    for (const Page& p : pages_data_) {
      total += p.stream_bytes + p.locator.StoredBytes() + 2 + kPageHeaderBytes;
    }
    return total;
  }

  void Load() override { fsst_import(&decoder_, table_.data()); }

  size_t Scan(uint8_t* out, size_t cap) override {
    size_t w = 0;
    for (const Page& p : pages_data_) {
      w += fsst_decompress(&decoder_, p.stream_bytes, p.stream.data(), cap - w, out + w);
    }
    return w;
  }

  size_t Fetch(const uint32_t* rows, size_t n, uint8_t* out, size_t cap) override {
    size_t w = 0;
    for (size_t k = 0; k < n; ++k) {
      const size_t p = pages_->PageOf(rows[k]);
      const Page& page = pages_data_[p];
      const auto [offset, len] = page.locator.Locate(rows[k] - pages_->first[p]);
      w += fsst_decompress(&decoder_, len, page.stream.data() + offset, cap - w, out + w);
    }
    return w;
  }

 private:
  struct Page {
    std::vector<uint8_t> stream;
    size_t stream_bytes = 0;
    RowLocator locator;
  };

  const Pages* pages_ = nullptr;
  std::vector<uint8_t> table_;
  std::vector<Page> pages_data_;
  fsst_decoder_t decoder_;
};

// OnPair with one dictionary per column chunk, stored as the token bytes plus a
// bit-packed offset per token. Pages hold the bit-packed codes, a code count per row,
// and the row index. `auto_budget` trains the budgets of BudgetSearchOptions and keeps
// the one CompressAuto selects; otherwise the column trains at `cfg` alone.
class OnPairCodec : public PagedCodec {
 public:
  OnPairCodec(std::string label, op::Config cfg, bool auto_budget)
      : label_(std::move(label)), cfg_(cfg), auto_budget_(auto_budget) {}

  std::string label() const override { return label_; }

  void Encode(const Corpus& c, const Pages& pages) override {
    pages_ = &pages;
    op::Column col;
    if (auto_budget_) {
      op::BudgetSearchOptions opts;
      opts.base.threshold_fraction = cfg_.threshold_fraction;
      opts.base.seed = cfg_.seed;
      op::SelectionReport report;
      col = op::CompressAuto(c.bytes.data(), c.raw_bytes(), c.offsets.data(), c.n_rows(),
                             opts, &report);
      chosen_budget_ = report.candidates[report.chosen].budget;
    } else {
      col =
          op::Compress(c.bytes.data(), c.raw_bytes(), c.offsets.data(), c.n_rows(), cfg_);
      chosen_budget_ = cfg_.max_dict_bits;
    }
    num_tokens_ = col.dict.num_tokens();
    code_bits_ = op::CodeWidth(num_tokens_);
    dict_page_ = op::SerializeDictionary(col.dict);

    max_row_codes_ = 0;
    pages_data_.clear();
    for (size_t p = 0; p < pages.count(); ++p) {
      const size_t first = pages.first[p];
      const size_t rows = pages.rows(p);
      for (size_t i = 0; i < rows; ++i) {
        max_row_codes_ = std::max<size_t>(
            max_row_codes_, col.row_offsets[first + i + 1] - col.row_offsets[first + i]);
      }
      pages_data_.push_back(op::EncodePage(col, first, rows));
    }
    views_.clear();
    offsets_.resize(MaxPageRows() + 1);
  }

  // The dictionary page and the data pages as OnPairFormat.md lays them out, each with
  // a Parquet page header.
  size_t StoredBytes() const override {
    size_t total = dict_page_.size() + kPageHeaderBytes;
    for (const auto& p : pages_data_) total += p.size() + kPageHeaderBytes;
    return total;
  }

  // The dictionary into the decoder's form, and each page's header parsed once, as a
  // reader holds them after opening the chunk.
  void Load() override {
    view_.Build(op::ParseDictionary(dict_page_.data(), dict_page_.size()));
    views_.clear();
    for (const auto& p : pages_data_) {
      views_.push_back(op::ParsePage(p.data(), p.size(), view_.num_tokens()));
      op::CheckRowLocator(&views_.back());
    }
  }

  // A reader's whole-page decode: the page is checked, and the bytes and the Arrow
  // offsets of every value are written.
  size_t Scan(uint8_t* out, size_t cap) override {
    size_t w = 0;
    for (const auto& p : pages_data_) {
      w += op::DecodePage(view_, p.data(), p.size(), out + w, cap - w, offsets_.data());
    }
    return w;
  }

  size_t Fetch(const uint32_t* rows, size_t n, uint8_t* out, size_t cap) override {
    size_t w = 0;
    for (size_t k = 0; k < n; ++k) {
      const size_t p = pages_->PageOf(rows[k]);
      w += op::DecodeRow(view_, views_[p], rows[k] - pages_->first[p], out + w, cap - w);
    }
    return w;
  }

  std::vector<std::pair<std::string, double>> Notes() const override {
    return {{"budget", static_cast<double>(chosen_budget_)},
            {"code_bits", static_cast<double>(code_bits_)},
            {"tokens", static_cast<double>(num_tokens_)},
            {"dict_bytes", static_cast<double>(dict_page_.size())},
            {"dict_dba_bytes", static_cast<double>(dict_dba_.size() + dict_header_bytes_)},
            {"dict_by_length_bytes", static_cast<double>(dict_by_length_bytes_)}};
  }

  // The DELTA_BYTE_ARRAY form of the tokens, in their stored (sorted) order, and the
  // size of the form that groups them by length with one count per length instead of
  // a length per token. Kept out of Encode, which is timed.
  void PriceDictionaryForms() {
    const op::CompactDictionary dict =
        op::ParseDictionary(dict_page_.data(), dict_page_.size());
    const size_t n = dict.num_tokens();
    dict_header_bytes_ = 1 + VarintBytes(n);
    std::vector<parquet::ByteArray> tokens(n);
    std::vector<uint64_t> per_length(op::kMaxTokenSize + 1, 0);
    for (size_t t = 0; t < n; ++t) {
      tokens[t] = parquet::ByteArray(static_cast<uint32_t>(dict.token_len(t)),
                                     dict.token_ptr(t));
      ++per_length[dict.token_len(t)];
    }
    auto enc = parquet::MakeTypedEncoder<parquet::ByteArrayType>(
        parquet::Encoding::DELTA_BYTE_ARRAY);
    enc->Put(tokens.data(), static_cast<int>(n));
    auto buf = enc->FlushValues();
    dict_dba_.assign(buf->data(), buf->data() + buf->size());
    dict_by_length_bytes_ = dict_header_bytes_ + dict.logical_bytes();
    for (size_t len = 1; len <= op::kMaxTokenSize; ++len)
      dict_by_length_bytes_ += VarintBytes(per_length[len]);
  }

  // The stored dictionary page into the decoder's form, alone.
  void LoadDictionary() {
    view_.Build(op::ParseDictionary(dict_page_.data(), dict_page_.size()));
  }

  // The same from the DELTA_BYTE_ARRAY form, ending in the same decoder state.
  void LoadDictionaryFromDba() { view_.Build(DecodeDbaDictionary()); }

  // Whether the DELTA_BYTE_ARRAY form decodes back to the stored tokens.
  bool DbaDictionaryRoundTrips() const {
    const op::CompactDictionary stored =
        op::ParseDictionary(dict_page_.data(), dict_page_.size());
    const op::CompactDictionary dba = DecodeDbaDictionary();
    return stored.offsets == dba.offsets &&
           std::equal(stored.bytes.begin(), stored.bytes.begin() + stored.logical_bytes(),
                      dba.bytes.begin());
  }

  size_t max_row_codes() const { return max_row_codes_; }

 private:
  static size_t VarintBytes(uint64_t v) {
    size_t n = 1;
    while (v >= 0x80) {
      v >>= 7;
      ++n;
    }
    return n;
  }

  op::CompactDictionary DecodeDbaDictionary() const {
    auto dec = parquet::MakeTypedDecoder<parquet::ByteArrayType>(
        parquet::Encoding::DELTA_BYTE_ARRAY);
    dec->SetData(static_cast<int>(num_tokens_), dict_dba_.data(),
                 static_cast<int>(dict_dba_.size()));
    std::vector<parquet::ByteArray> tokens(num_tokens_);
    dec->Decode(tokens.data(), static_cast<int>(num_tokens_));
    op::CompactDictionary dict;
    dict.offsets.resize(num_tokens_ + 1);
    dict.offsets[0] = 0;
    for (size_t t = 0; t < num_tokens_; ++t)
      dict.offsets[t + 1] = dict.offsets[t] + tokens[t].len;
    dict.bytes.resize(dict.offsets[num_tokens_] + op::kMaxTokenSize, 0);
    for (size_t t = 0; t < num_tokens_; ++t)
      std::memcpy(dict.bytes.data() + dict.offsets[t], tokens[t].ptr, tokens[t].len);
    dict.RecomputeMaxTokenLen();
    return dict;
  }

  size_t MaxPageRows() const {
    size_t m = 0;
    for (size_t p = 0; p < pages_->count(); ++p) m = std::max(m, pages_->rows(p));
    return m;
  }

  std::string label_;
  op::Config cfg_;
  bool auto_budget_;
  const Pages* pages_ = nullptr;
  uint8_t chosen_budget_ = 0;
  size_t num_tokens_ = 0;
  size_t code_bits_ = 0;
  std::vector<uint8_t> dict_page_;
  std::vector<uint8_t> dict_dba_;
  size_t dict_header_bytes_ = 0;
  size_t dict_by_length_bytes_ = 0;
  std::vector<std::vector<uint8_t>> pages_data_;
  std::vector<int32_t> offsets_;
  std::vector<op::PageView> views_;
  size_t max_row_codes_ = 0;
  op::StridedDictionary view_;
};

// --- Measurement -----------------------------------------------------------------

double Seconds(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

// Seconds per call of `fn`, repeated until kMinTimedSeconds have passed, as the
// median of kRepeats such runs.
template <typename Fn>
double TimePerCall(Fn fn) {
  std::vector<double> runs;
  for (int r = 0; r < kRepeats; ++r) {
    size_t calls = 0;
    auto t0 = Clock::now();
    double dt = 0;
    do {
      fn();
      ++calls;
      dt = Seconds(t0);
    } while (dt < kMinTimedSeconds);
    runs.push_back(dt / static_cast<double>(calls));
  }
  return Median(std::move(runs));
}

void Emit(const std::string& corpus, const std::string& codec, const std::string& metric,
          double value) {
  std::printf("%s\t%s\t%s\t%.6g\n", corpus.c_str(), codec.c_str(), metric.c_str(), value);
}

// Concatenated source bytes of `rows`, for checking a Fetch.
std::vector<uint8_t> Expected(const Corpus& c, const std::vector<uint32_t>& rows) {
  std::vector<uint8_t> out;
  for (uint32_t r : rows) {
    out.insert(out.end(), c.bytes.begin() + c.offsets[r],
               c.bytes.begin() + c.offsets[r + 1]);
  }
  return out;
}

void Check(bool ok, const std::string& corpus, const std::string& codec,
           const char* what) {
  if (!ok) {
    std::fprintf(stderr, "%s on %s: %s mismatch\n", codec.c_str(), corpus.c_str(), what);
    std::abort();
  }
}

using Factory = std::function<std::unique_ptr<PagedCodec>()>;

void MeasureCodec(const Corpus& c, const Pages& pages, const Factory& make,
                  const std::vector<uint32_t>& lookups,
                  const std::vector<std::vector<uint32_t>>& selections, size_t out_cap) {
  std::unique_ptr<PagedCodec> codec = make();
  const std::string name = codec->label();

  std::vector<double> enc;
  for (int it = 0; it < kEncodeIters; ++it) {
    std::unique_ptr<PagedCodec> fresh = make();
    auto t0 = Clock::now();
    fresh->Encode(c, pages);
    enc.push_back(Mib(c.raw_bytes()) / Seconds(t0));
    if (it == 0) codec = std::move(fresh);
  }
  Emit(c.name, name, "ratio",
       static_cast<double>(c.raw_bytes()) / static_cast<double>(codec->StoredBytes()));
  Emit(c.name, name, "stored_bytes", static_cast<double>(codec->StoredBytes()));
  Emit(c.name, name, "encode_mibs", Median(std::move(enc)));
  if (auto* onpair = dynamic_cast<OnPairCodec*>(codec.get())) onpair->PriceDictionaryForms();
  for (const auto& [metric, value] : codec->Notes()) Emit(c.name, name, metric, value);

  Emit(c.name, name, "load_us", 1e6 * TimePerCall([&] { codec->Load(); }));

  std::vector<uint8_t> out(out_cap, 0);
  Check(codec->Scan(out.data(), out.size()) == c.raw_bytes() &&
            std::memcmp(out.data(), c.bytes.data(), c.raw_bytes()) == 0,
        c.name, name, "scan");
  Emit(c.name, name, "scan_mibs", Mib(c.raw_bytes()) / TimePerCall([&] {
                                    size_t w = codec->Scan(out.data(), out.size());
                                    asm volatile("" ::"r"(w) : "memory");
                                  }));

  // The first kCheckedLookups lookup rows, checked, before any is timed. Not all of
  // them: on a zstd page each read costs a millisecond.
  {
    const std::vector<uint32_t> checked(lookups.begin(),
                                        lookups.begin() + kCheckedLookups);
    std::vector<uint8_t> want = Expected(c, checked);
    size_t w = 0;
    for (uint32_t r : checked) w += codec->Fetch(&r, 1, out.data() + w, out.size() - w);
    Check(w == want.size() && std::memcmp(out.data(), want.data(), w) == 0, c.name, name,
          "lookup");
  }
  // Timed in batches so the clock is read once per kLookupBatch reads, not per read.
  size_t next = 0;
  const double batch_s = TimePerCall([&] {
    for (size_t k = 0; k < kLookupBatch; ++k) {
      const uint32_t r = lookups[next];
      next = next + 1 == lookups.size() ? 0 : next + 1;
      size_t w = codec->Fetch(&r, 1, out.data(), out.size());
      asm volatile("" ::"r"(w) : "memory");
    }
  });
  Emit(c.name, name, "lookup_ns", 1e9 * batch_s / kLookupBatch);

  for (size_t s = 0; s < selections.size(); ++s) {
    const std::vector<uint32_t>& rows = selections[s];
    std::vector<uint8_t> want = Expected(c, rows);
    const size_t w = codec->Fetch(rows.data(), rows.size(), out.data(), out.size());
    Check(w == want.size() && std::memcmp(out.data(), want.data(), w) == 0, c.name, name,
          "select");
    char metric[32];
    std::snprintf(metric, sizeof(metric), "select_%g_ms", 100.0 * kSelectFractions[s]);
    Emit(c.name, name, metric, 1e3 * TimePerCall([&] {
                                 size_t w = codec->Fetch(rows.data(), rows.size(),
                                                         out.data(), out.size());
                                 asm volatile("" ::"r"(w) : "memory");
                               }));
  }

  if (auto* onpair = dynamic_cast<OnPairCodec*>(codec.get())) {
    Check(onpair->DbaDictionaryRoundTrips(), c.name, name, "DELTA_BYTE_ARRAY dictionary");
    Emit(c.name, name, "dict_load_us",
         1e6 * TimePerCall([&] { onpair->LoadDictionary(); }));
    Emit(c.name, name, "dict_dba_load_us",
         1e6 * TimePerCall([&] { onpair->LoadDictionaryFromDba(); }));
  }
  std::fflush(stdout);
}

// One codec on one corpus, encoded, loaded and checked, for Google Benchmark to time.
struct Prepared {
  std::unique_ptr<PagedCodec> codec;
  std::vector<uint8_t> out;
};

void RegisterCodec(const Corpus& c, const Pages& pages, const Factory& make,
                   const std::vector<uint32_t>& lookups, size_t out_cap,
                   std::vector<std::unique_ptr<Prepared>>* keep) {
  auto prep = std::make_unique<Prepared>();
  prep->codec = make();
  prep->codec->Encode(c, pages);
  prep->codec->Load();
  prep->out.assign(out_cap, 0);
  const std::string name = prep->codec->label();
  Check(prep->codec->Scan(prep->out.data(), prep->out.size()) == c.raw_bytes() &&
            std::memcmp(prep->out.data(), c.bytes.data(), c.raw_bytes()) == 0,
        c.name, name, "scan");
  {
    const std::vector<uint32_t> checked(lookups.begin(),
                                        lookups.begin() + kCheckedLookups);
    std::vector<uint8_t> want = Expected(c, checked);
    size_t w = 0;
    for (uint32_t r : checked) {
      w += prep->codec->Fetch(&r, 1, prep->out.data() + w, prep->out.size() - w);
    }
    Check(w == want.size() && std::memcmp(prep->out.data(), want.data(), w) == 0, c.name,
          name, "lookup");
  }
  Prepared* p = prep.get();
  const size_t raw = c.raw_bytes();
  benchmark::RegisterBenchmark(
      ("Scan/" + c.name + "/" + name).c_str(), [p, raw](benchmark::State& state) {
        for (auto _ : state) {
          benchmark::DoNotOptimize(p->codec->Scan(p->out.data(), p->out.size()));
          benchmark::ClobberMemory();
        }
        state.SetBytesProcessed(static_cast<int64_t>(state.iterations() * raw));
      });
  const std::vector<uint32_t>* rows = &lookups;
  benchmark::RegisterBenchmark(
      ("Lookup/" + c.name + "/" + name).c_str(), [p, rows](benchmark::State& state) {
        size_t next = 0;
        for (auto _ : state) {
          for (size_t k = 0; k < kLookupBatch; ++k) {
            const uint32_t r = (*rows)[next];
            next = next + 1 == rows->size() ? 0 : next + 1;
            benchmark::DoNotOptimize(
                p->codec->Fetch(&r, 1, p->out.data(), p->out.size()));
          }
          benchmark::ClobberMemory();
        }
        state.SetItemsProcessed(static_cast<int64_t>(state.iterations() * kLookupBatch));
      });
  keep->push_back(std::move(prep));
}

}  // namespace

int main(int argc, char** argv) {
  bool gbench = false;
  if (argc > 1 && std::string(argv[1]) == "--gbench") {
    gbench = true;
    std::copy(argv + 2, argv + argc, argv + 1);
    --argc;
    benchmark::Initialize(&argc, argv);
  }
  // --page-bytes=N and --codecs=a,b,... may come anywhere; take them out first.
  std::vector<std::string> only;
  {
    int kept = 1;
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      if (a.rfind("--page-bytes=", 0) == 0) {
        g_page_bytes = std::stoull(a.substr(13));
      } else if (a.rfind("--codecs=", 0) == 0) {
        for (size_t at = 9; at < a.size();) {
          const size_t comma = std::min(a.find(',', at), a.size());
          only.push_back(a.substr(at, comma - at));
          at = comma + 1;
        }
      } else {
        argv[kept++] = argv[i];
      }
    }
    argc = kept;
  }
  // Kept alive until Google Benchmark has run: the codecs point at their pages.
  std::vector<std::unique_ptr<Corpus>> corpora;
  std::vector<std::unique_ptr<Pages>> all_pages;
  std::vector<std::unique_ptr<std::vector<uint32_t>>> all_lookups;
  std::vector<std::unique_ptr<Prepared>> prepared;
  const std::string dir = CorpusDir(argc, argv);
  const std::string filter = argc > 2 ? argv[2] : "";
  std::vector<std::filesystem::path> files = CorpusFiles(dir);
  if (files.empty()) {
    std::fprintf(stderr, "no .txt corpora in %s\n", dir.c_str());
    return 1;
  }
  auto descr = ByteArrayDescr();

  for (const auto& path : files) {
    if (!filter.empty() && path.stem().string().find(filter) == std::string::npos)
      continue;
    corpora.push_back(std::make_unique<Corpus>(ReadCorpus(path)));
    const Corpus& c = *corpora.back();
    all_pages.push_back(std::make_unique<Pages>(SplitPages(c)));
    const Pages& pages = *all_pages.back();
    const double threshold = ThresholdFor(c.name);
    Emit(c.name, "-", "rows", static_cast<double>(c.n_rows()));
    Emit(c.name, "-", "raw_bytes", static_cast<double>(c.raw_bytes()));
    Emit(c.name, "-", "pages", static_cast<double>(pages.count()));

    // The same rows for every codec: uniform lookups, and one selection per
    // fraction, drawn independently and kept in row order.
    std::mt19937_64 rng(20261022);
    all_lookups.push_back(std::make_unique<std::vector<uint32_t>>(kLookupRows));
    std::vector<uint32_t>& lookups = *all_lookups.back();
    std::uniform_int_distribution<uint32_t> pick(0,
                                                 static_cast<uint32_t>(c.n_rows() - 1));
    for (uint32_t& r : lookups) r = pick(rng);
    std::vector<std::vector<uint32_t>> selections;
    for (double f : kSelectFractions) {
      std::bernoulli_distribution keep(f);
      std::vector<uint32_t> rows;
      for (size_t r = 0; r < c.n_rows(); ++r) {
        if (keep(rng)) rows.push_back(static_cast<uint32_t>(r));
      }
      if (rows.empty()) rows.push_back(pick(rng));
      selections.push_back(std::move(rows));
    }

    // Room for the whole column, plus the decoders' fixed over-store on the row
    // that ends last. OnPair's range decode asks for a whole row of maximal tokens.
    size_t max_row = 0;
    for (size_t r = 0; r < c.n_rows(); ++r) {
      max_row = std::max<size_t>(max_row, c.offsets[r + 1] - c.offsets[r]);
    }
    const size_t out_cap = c.raw_bytes() + max_row * op::kMaxTokenSize + 1024;

    using E = parquet::Encoding;
    std::vector<Factory> codecs = {
        [&] {
          return std::make_unique<ParquetCodec>(E::PLAIN, Generic::kNone, descr.get());
        },
        [&] {
          return std::make_unique<ParquetCodec>(E::PLAIN, Generic::kZstd1, descr.get());
        },
        [&] {
          return std::make_unique<ParquetCodec>(E::PLAIN, Generic::kLz4, descr.get());
        },
        [&] {
          return std::make_unique<ParquetCodec>(E::DELTA_LENGTH_BYTE_ARRAY,
                                                Generic::kZstd1, descr.get());
        },
        [&] {
          return std::make_unique<ParquetCodec>(E::DELTA_BYTE_ARRAY, Generic::kZstd1,
                                                descr.get());
        },
        [&] {
          return std::make_unique<ParquetCodec>(E::DELTA_BYTE_ARRAY, Generic::kLz4,
                                                descr.get());
        },
        [&] {
          return std::make_unique<ParquetCodec>(E::RLE_DICTIONARY, Generic::kNone,
                                                descr.get());
        },
        [&] {
          return std::make_unique<ParquetCodec>(E::RLE_DICTIONARY, Generic::kZstd1,
                                                descr.get());
        },
        [&] { return std::make_unique<FsstCodec>(); },
        [&] {
          return std::make_unique<OnPairCodec>("OnPair16", op::Config{16, threshold, 42},
                                               /*auto_budget=*/false);
        },
        [&] {
          return std::make_unique<OnPairCodec>("OnPair-auto",
                                               op::Config{16, threshold, 42},
                                               /*auto_budget=*/true);
        },
    };
    for (const Factory& make : codecs) {
      if (!only.empty() &&
          std::find(only.begin(), only.end(), make()->label()) == only.end()) {
        continue;
      }
      if (gbench) {
        RegisterCodec(c, pages, make, lookups, out_cap, &prepared);
      } else {
        MeasureCodec(c, pages, make, lookups, selections, out_cap);
      }
    }
  }
  if (gbench) {
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
  }
  return 0;
}
