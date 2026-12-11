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

// Tests of the stored OnPair format: round trips at every code width and page shape,
// a fixed page whose bytes the format document determines, and a malformed page for
// every field a reader checks. Pages and dictionaries are decoded from heap blocks of
// exactly their size, so under AddressSanitizer a read past one is caught.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "parquet/onpair/onpair.h"
#include "parquet/onpair/onpair_page.h"

namespace op = parquet::onpair;

namespace {

int g_failures = 0;

void Fail(const std::string& name, const std::string& what) {
  std::printf("  FAIL %s: %s\n", name.c_str(), what.c_str());
  ++g_failures;
}

template <typename F>
void ExpectThrow(const std::string& name, F f) {
  try {
    f();
    Fail(name, "accepted malformed input");
  } catch (const std::invalid_argument&) {
  }
}

// A heap block holding exactly `bytes`, nothing after it.
struct Exact {
  explicit Exact(const std::vector<uint8_t>& bytes)
      : data(new uint8_t[bytes.empty() ? 1 : bytes.size()]), size(bytes.size()) {
    if (!bytes.empty()) std::memcpy(data.get(), bytes.data(), size);
  }
  std::unique_ptr<uint8_t[]> data;
  size_t size;
};

// The values of rows [first, first + n) of `col`, decoded from its codes directly.
std::vector<std::string> Expected(const op::Column& col, size_t first, size_t n) {
  std::vector<std::string> out;
  for (size_t r = first; r < first + n; ++r) {
    std::string v;
    for (uint32_t c = col.row_offsets[r]; c < col.row_offsets[r + 1]; ++c) {
      v.append(reinterpret_cast<const char*>(col.dict.token_ptr(col.codes[c])),
               col.dict.token_len(col.codes[c]));
    }
    out.push_back(std::move(v));
  }
  return out;
}

// Write the column as one dictionary page and pages of `rows_per_page` rows, read it
// back the way a reader would, and compare every page and every row with the column.
void RoundTrip(const std::string& name, const op::Column& col, size_t rows_per_page) {
  const Exact dict_page(op::SerializeDictionary(col.dict));
  if (dict_page.size != op::SerializedDictionaryBytes(col.dict))
    Fail(name, "dictionary size estimate is wrong");
  const op::CompactDictionary dict =
      op::ParseDictionary(dict_page.data.get(), dict_page.size);
  if (dict.offsets != col.dict.offsets ||
      std::memcmp(dict.bytes.data(), col.dict.bytes.data(), dict.logical_bytes()) != 0) {
    Fail(name, "dictionary does not round-trip");
    return;
  }
  op::StridedDictionary view;
  view.Build(dict);
  const size_t rows = col.num_rows();
  for (size_t first = 0; first < rows || first == 0; first += rows_per_page) {
    const size_t n = std::min(rows_per_page, rows - first);
    const Exact page(op::EncodePage(col, first, n));
    if (page.size != op::EncodedPageBytes(col, first, n))
      Fail(name, "page size estimate is wrong");
    const std::vector<std::string> want = Expected(col, first, n);
    size_t total = 0;
    for (const auto& v : want) total += v.size();
    std::vector<uint8_t> out(total + op::kDecodePadding);
    std::vector<int32_t> offsets(n + 1);
    const size_t w = op::DecodePage(view, page.data.get(), page.size, out.data(),
                                    out.size(), offsets.data());
    if (w != total) {
      Fail(name, "page at row " + std::to_string(first) + " decodes the wrong size");
      return;
    }
    for (size_t i = 0; i < n; ++i) {
      const std::string got(reinterpret_cast<const char*>(out.data()) + offsets[i],
                            offsets[i + 1] - offsets[i]);
      if (got != want[i]) {
        Fail(name, "row " + std::to_string(first + i) + " decodes wrong in its page");
        return;
      }
      std::vector<uint8_t> one(
          (col.row_offsets[first + i + 1] - col.row_offsets[first + i]) *
              op::kMaxTokenSize +
          op::kDecodePadding);
      const size_t len =
          op::DecodeRow(view, page.data.get(), page.size, i, one.data(), one.size());
      if (std::string(reinterpret_cast<const char*>(one.data()), len) != want[i]) {
        Fail(name, "row " + std::to_string(first + i) + " read alone is wrong");
        return;
      }
    }
    if (rows == 0) break;
  }
}

// A dictionary of `ntok` tokens, token t being 1 + t % 16 bytes, and `rows` rows of
// random codes, 0 to 40 codes each. Exercises every code width without training.
op::Column Synthetic(size_t ntok, size_t rows, uint32_t seed) {
  std::mt19937 rng(seed);
  op::Column col;
  col.dict.offsets.push_back(0);
  for (size_t t = 0; t < ntok; ++t) {
    const size_t len = 1 + t % op::kMaxTokenSize;
    for (size_t k = 0; k < len; ++k)
      col.dict.bytes.push_back(static_cast<uint8_t>(rng()));
    col.dict.offsets.push_back(static_cast<uint32_t>(col.dict.bytes.size()));
  }
  col.dict.bytes.resize(col.dict.bytes.size() + op::kMaxTokenSize, 0);
  col.dict.RecomputeMaxTokenLen();
  col.row_offsets.push_back(0);
  for (size_t r = 0; r < rows; ++r) {
    const size_t n = rng() % 41;
    for (size_t k = 0; k < n; ++k)
      col.codes.push_back(static_cast<uint16_t>(rng() % ntok));
    col.row_offsets.push_back(static_cast<uint32_t>(col.codes.size()));
  }
  return col;
}

void TestWidthsAndShapes() {
  // Token counts that give every code width from 1 to 16, at the edges of each.
  std::vector<size_t> counts{1, 2, 3, 4, 5};
  for (size_t b = 3; b <= 16; ++b) {
    counts.push_back((size_t{1} << (b - 1)) + 1);
    counts.push_back(size_t{1} << b);
  }
  for (size_t ntok : counts) {
    const op::Column col = Synthetic(ntok, 300, static_cast<uint32_t>(ntok));
    for (size_t per_page :
         {size_t{1}, size_t{63}, size_t{64}, size_t{65}, size_t{129}, size_t{300}}) {
      RoundTrip("width " + std::to_string(op::CodeWidth(ntok)) + " tokens " +
                    std::to_string(ntok) + " page " + std::to_string(per_page),
                col, per_page);
    }
  }
  RoundTrip("no rows", Synthetic(7, 0, 1), 10);
}

void TestTrainedColumns() {
  std::vector<std::string> rows;
  for (int i = 0; i < 5000; ++i) {
    switch (i % 4) {
      case 0:
        rows.push_back("");
        break;
      case 1:
        rows.push_back(std::string(1, static_cast<char>(i % 256)));
        break;
      case 2:
        rows.push_back("https://example.com/item/" + std::to_string(i));
        break;
      default:
        rows.push_back(std::string(300 + i % 200, static_cast<char>('a' + i % 3)));
    }
  }
  std::vector<uint8_t> bytes;
  std::vector<uint32_t> offsets{0};
  for (const auto& s : rows) {
    bytes.insert(bytes.end(), s.begin(), s.end());
    offsets.push_back(static_cast<uint32_t>(bytes.size()));
  }
  const op::Column col =
      op::CompressAuto(bytes.data(), bytes.size(), offsets.data(), rows.size(), {});
  RoundTrip("trained, empty, binary and long values", col, 1000);
  RoundTrip("trained, one page", col, rows.size());
}

// The page format document determines these bytes. Dictionary: version 1, 3 tokens,
// lengths 1, 2, 3 packed as 4-bit (length - 1) values, then "a", "bc", "def". Data page:
// three values "abc", "" and "defa", that is codes [0, 1], [] and [2, 0]; code width 2,
// count width 2 (largest count 2), index width 1 (one entry, 0).
const std::vector<uint8_t> kGoldenDictionary = {0x01, 0x03, 0x10, 0x02, 'a',
                                                'b',  'c',  'd',  'e',  'f'};
const std::vector<uint8_t> kGoldenPage = {
    0x01, 0x02, 0x01,  // version, count width, index width
    0x03, 0x04, 0x07,  // 3 values, 4 codes, 7 bytes
    0x22,              // counts 2, 0, 2 at 2 bits: 10 00 10 -> 0b00100010
    0x00,              // index entry 0
    0x24,              // codes 0, 1, 2, 0 at 2 bits: 00 01 10 00 -> 0b00100100
};

void TestGolden() {
  op::Column col;
  col.dict.offsets = {0, 1, 3, 6};
  col.dict.bytes = {'a', 'b', 'c', 'd', 'e', 'f'};
  col.dict.bytes.resize(col.dict.bytes.size() + op::kMaxTokenSize, 0);
  col.dict.RecomputeMaxTokenLen();
  col.codes = {0, 1, 2, 0};
  col.row_offsets = {0, 2, 2, 4};
  if (op::SerializeDictionary(col.dict) != kGoldenDictionary)
    Fail("golden", "the writer's dictionary page differs from the documented bytes");
  if (op::EncodePage(col, 0, 3) != kGoldenPage)
    Fail("golden", "the writer's data page differs from the documented bytes");
  const Exact d(kGoldenDictionary), p(kGoldenPage);
  op::StridedDictionary view;
  view.Build(op::ParseDictionary(d.data.get(), d.size));
  std::vector<uint8_t> out(7 + op::kDecodePadding);
  std::vector<int32_t> offsets(4);
  op::DecodePage(view, p.data.get(), p.size, out.data(), out.size(), offsets.data());
  if (std::string(reinterpret_cast<const char*>(out.data()), 7) != "abcdefa" ||
      offsets != std::vector<int32_t>{0, 3, 3, 7}) {
    Fail("golden", "the documented page decodes wrong");
  }
}

void TestMalformed() {
  const Exact d(kGoldenDictionary);
  op::StridedDictionary view;
  view.Build(op::ParseDictionary(d.data.get(), d.size));
  std::vector<uint8_t> out(64);
  std::vector<int32_t> offsets(16);
  auto page = [&](const std::string& name, std::vector<uint8_t> bytes) {
    const Exact p(bytes);
    ExpectThrow(name + " (page)", [&] {
      op::DecodePage(view, p.data.get(), p.size, out.data(), out.size(), offsets.data());
    });
  };
  auto dict = [&](const std::string& name, std::vector<uint8_t> bytes) {
    const Exact p(bytes);
    ExpectThrow(name, [&] { op::ParseDictionary(p.data.get(), p.size); });
  };
  auto with = [](std::vector<uint8_t> b, size_t i, uint8_t v) {
    b[i] = v;
    return b;
  };
  const std::vector<uint8_t>& g = kGoldenPage;

  dict("dictionary: empty", {});
  dict("dictionary: version", with(kGoldenDictionary, 0, 2));
  dict("dictionary: too many tokens", {0x01, 0x81, 0x80, 0x04});
  dict("dictionary: varint too long",
       {0x01, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x01});
  dict("dictionary: lengths truncated", {0x01, 0x03, 0x10});
  dict("dictionary: bytes short",
       std::vector<uint8_t>(kGoldenDictionary.begin(), kGoldenDictionary.end() - 1));
  {
    auto extra = kGoldenDictionary;
    extra.push_back('g');
    dict("dictionary: trailing byte", extra);
  }

  page("version", with(g, 0, 2));
  page("count width 0", with(g, 1, 0));
  page("count width 33", with(g, 1, 33));
  page("index width 0", with(g, 2, 0));
  page("index width 33", with(g, 2, 33));
  page("truncated header", std::vector<uint8_t>(g.begin(), g.begin() + 5));
  page("value count past the sections", with(g, 3, 0x05));
  page("code count past the stream", with(g, 4, 0x05));
  page("decoded size below the code count", with(g, 5, 0x03));
  page("decoded size above 16 per code", with(g, 5, 0x41));
  page("decoded size does not match the tokens", with(g, 5, 0x08));
  page("counts do not sum to the code count", with(g, 6, 0x12));
  page("index entry is wrong", with(g, 7, 0x01));
  page("code past the dictionary", with(g, 8, 0x27));
  page("page one byte short", std::vector<uint8_t>(g.begin(), g.end() - 1));
  {
    auto extra = g;
    extra.push_back(0);
    page("trailing byte", extra);
  }
  {
    std::vector<uint8_t> huge = {0x01, 0x01, 0x01, 0xFF, 0xFF,
                                 0xFF, 0xFF, 0x0F, 0x00, 0x00};
    page("too many values", huge);
  }

  const Exact p(g);
  ExpectThrow("output too small", [&] {
    op::DecodePage(view, p.data.get(), p.size, out.data(), 7, offsets.data());
  });
  ExpectThrow("null output", [&] {
    op::DecodePage(view, p.data.get(), p.size, nullptr, 64, offsets.data());
  });
  ExpectThrow("null offsets", [&] {
    op::DecodePage(view, p.data.get(), p.size, out.data(), out.size(), nullptr);
  });
  ExpectThrow("row out of range", [&] {
    op::DecodeRow(view, p.data.get(), p.size, 3, out.data(), out.size());
  });
  ExpectThrow("row output too small",
              [&] { op::DecodeRow(view, p.data.get(), p.size, 0, out.data(), 16); });
  {
    // A single-row read walks the counts from its index entry; a count that runs past
    // the codes must be caught there.
    const Exact bad(with(g, 6, 0x23));
    ExpectThrow("row read past the codes", [&] {
      op::DecodeRow(view, bad.data.get(), bad.size, 2, out.data(), out.size());
    });
  }
  {
    // A row read must not return another row's bytes from a page whose index
    // disagrees with its counts, nor read through a page nobody checked.
    const Exact bad(with(g, 7, 0x01));
    ExpectThrow("row read with a wrong index entry", [&] {
      op::DecodeRow(view, bad.data.get(), bad.size, 0, out.data(), out.size());
    });
    const op::PageView unchecked = op::ParsePage(p.data.get(), p.size, view.num_tokens());
    ExpectThrow("row read of an unchecked page",
                [&] { op::DecodeRow(view, unchecked, 0, out.data(), out.size()); });
  }
  ExpectThrow("page with codes for an empty dictionary",
              [&] { op::ParsePage(p.data.get(), p.size, 0); });
}

// The writer refuses columns it would otherwise store wrongly.
void TestWriterRejects() {
  op::Column col = Synthetic(5, 10, 3);
  ExpectThrow("rows past the column", [&] { op::EncodePage(col, 5, 6); });
  op::Column bad = col;
  bad.codes[0] = 5;
  ExpectThrow("code past the dictionary", [&] { op::EncodePage(bad, 0, 10); });
  bad = col;
  bad.dict.offsets[2] = bad.dict.offsets[1];
  ExpectThrow("empty token", [&] { op::SerializeDictionary(bad.dict); });
  bad = col;
  bad.dict.offsets.clear();
  ExpectThrow("no offsets", [&] { op::SerializeDictionary(bad.dict); });
}

// Columns with no values, or only empty ones, train no tokens, and still store and
// read back: a 2-byte dictionary and pages without codes.
void TestEmptyColumns() {
  for (size_t rows : {size_t{0}, size_t{1}, size_t{100}}) {
    const std::vector<uint8_t> bytes;
    const std::vector<uint32_t> offsets(rows + 1, 0);
    const op::Column col = op::CompressAuto(bytes.data(), 0, offsets.data(), rows, {});
    const std::string name = "empty values, " + std::to_string(rows) + " rows";
    if (op::SerializeDictionary(col.dict).size() != 2)
      Fail(name, "dictionary is not 2 bytes");
    RoundTrip(name, col, 64);
  }
}

// --- Frozen fixtures ----------------------------------------------------------------
//
// fixtures/ holds chunks this writer produced once, as files: <name>.dictionary, the
// pages <name>.page0, <name>.page1, ..., and <name>.values with one value per line in
// hex after an "=", so an empty value is still a visible line. The test decodes those
// bytes, not freshly written ones, so a change to the writer cannot hide a change to
// the reader; onpair_reference_decoder.py, written from OnPairFormat.md alone,
// decodes the same files. `--write-fixtures <dir>` rewrites them.

#ifndef ONPAIR_FIXTURE_DIR
#  define ONPAIR_FIXTURE_DIR ""
#endif

struct Fixture {
  std::string name;
  op::Column col;
  size_t rows_per_page;
};

op::Column FromRows(const std::vector<std::string>& rows) {
  std::vector<uint8_t> bytes;
  std::vector<uint32_t> offsets{0};
  for (const auto& r : rows) {
    bytes.insert(bytes.end(), r.begin(), r.end());
    offsets.push_back(static_cast<uint32_t>(bytes.size()));
  }
  return op::CompressAuto(bytes.data(), bytes.size(), offsets.data(), rows.size(), {});
}

std::vector<Fixture> Fixtures() {
  std::vector<Fixture> out;
  op::Column documented;
  documented.dict.offsets = {0, 1, 3, 6};
  documented.dict.bytes = {'a', 'b', 'c', 'd', 'e', 'f'};
  documented.dict.bytes.resize(documented.dict.bytes.size() + op::kMaxTokenSize, 0);
  documented.dict.RecomputeMaxTokenLen();
  documented.codes = {0, 1, 2, 0};
  documented.row_offsets = {0, 2, 2, 4};
  out.push_back({"documented", documented, 3});

  std::vector<std::string> mixed;
  for (int i = 0; i < 300; ++i) {
    switch (i % 5) {
      case 0:
        mixed.push_back("");
        break;
      case 1:
        mixed.push_back("https://example.com/item/" + std::to_string(i * 37));
        break;
      case 2:
        mixed.push_back(std::string(1, static_cast<char>(i)));
        break;
      case 3:
        mixed.push_back("the quick brown fox " + std::to_string(i));
        break;
      default:
        mixed.push_back(std::string(40 + i % 30, static_cast<char>('a' + i % 4)));
    }
  }
  out.push_back({"mixed", FromRows(mixed), 100});
  out.push_back({"width11", Synthetic(1500, 100, 11), 40});
  out.push_back({"empty", FromRows(std::vector<std::string>(70, "")), 64});
  return out;
}

std::string Hex(const std::string& v) {
  static const char* kDigits = "0123456789abcdef";
  std::string h;
  for (unsigned char c : v) {
    h.push_back(kDigits[c >> 4]);
    h.push_back(kDigits[c & 15]);
  }
  return h;
}

bool ReadFile(const std::string& path, std::vector<uint8_t>* out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  out->assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
  return true;
}

void WriteFile(const std::string& path, const std::vector<uint8_t>& bytes) {
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char*>(bytes.data()),
          static_cast<std::streamsize>(bytes.size()));
}

void WriteFixtures(const std::string& dir) {
  for (const Fixture& fx : Fixtures()) {
    const std::string base = dir + "/" + fx.name;
    WriteFile(base + ".dictionary", op::SerializeDictionary(fx.col.dict));
    size_t k = 0;
    for (size_t first = 0; first < fx.col.num_rows(); first += fx.rows_per_page, ++k) {
      const size_t n = std::min(fx.rows_per_page, fx.col.num_rows() - first);
      WriteFile(base + ".page" + std::to_string(k), op::EncodePage(fx.col, first, n));
    }
    std::ofstream values(base + ".values");
    for (const std::string& v : Expected(fx.col, 0, fx.col.num_rows()))
      values << "=" << Hex(v) << "\n";
  }
}

// Fuzz seeds for onpair_page_fuzz: each fixture page after its dictionary, behind the
// dictionary's size in two bytes.
void WriteFuzzSeeds(const std::string& dir) {
  for (const Fixture& fx : Fixtures()) {
    const std::vector<uint8_t> dict = op::SerializeDictionary(fx.col.dict);
    size_t k = 0;
    for (size_t first = 0; first < fx.col.num_rows(); first += fx.rows_per_page, ++k) {
      const size_t n = std::min(fx.rows_per_page, fx.col.num_rows() - first);
      std::vector<uint8_t> seed{static_cast<uint8_t>(dict.size()),
                                static_cast<uint8_t>(dict.size() >> 8)};
      seed.insert(seed.end(), dict.begin(), dict.end());
      const std::vector<uint8_t> page = op::EncodePage(fx.col, first, n);
      seed.insert(seed.end(), page.begin(), page.end());
      WriteFile(dir + "/" + fx.name + "." + std::to_string(k), seed);
    }
  }
}

void TestFixtures(const std::string& dir) {
  if (dir.empty()) {
    Fail("fixtures", "ONPAIR_FIXTURE_DIR is not set");
    return;
  }
  for (const Fixture& fx : Fixtures()) {
    const std::string base = dir + "/" + fx.name;
    std::vector<uint8_t> d;
    if (!ReadFile(base + ".dictionary", &d)) {
      Fail(fx.name, "fixture is missing");
      continue;
    }
    const Exact dict_page(d);
    op::StridedDictionary view;
    view.Build(op::ParseDictionary(dict_page.data.get(), dict_page.size));
    std::vector<std::string> want;
    {
      std::ifstream values(base + ".values");
      for (std::string line; std::getline(values, line);) {
        if (line.empty() || line[0] != '=') {
          Fail(fx.name, "values file line does not start with '='");
          break;
        }
        want.push_back(line.substr(1));
      }
    }
    std::vector<std::string> got;
    std::vector<uint8_t> bytes;
    for (size_t k = 0; ReadFile(base + ".page" + std::to_string(k), &bytes); ++k) {
      const Exact page(bytes);
      op::PageView v = op::ParsePage(page.data.get(), page.size, view.num_tokens());
      op::CheckRowLocator(&v);
      std::vector<uint8_t> out(v.decoded_bytes + op::kDecodePadding);
      std::vector<int32_t> offsets(v.num_rows + 1);
      op::DecodePage(view, page.data.get(), page.size, out.data(), out.size(),
                     offsets.data());
      for (size_t i = 0; i < v.num_rows; ++i) {
        const std::string value(reinterpret_cast<const char*>(out.data()) + offsets[i],
                                offsets[i + 1] - offsets[i]);
        got.push_back(Hex(value));
        std::vector<uint8_t> one(value.size() * op::kMaxTokenSize + op::kDecodePadding);
        const size_t len = op::DecodeRow(view, v, i, one.data(), one.size());
        if (std::string(reinterpret_cast<const char*>(one.data()), len) != value)
          Fail(fx.name, "row " + std::to_string(i) + " of page " + std::to_string(k) +
                            " read alone differs from its page");
      }
    }
    if (got != want) Fail(fx.name, "fixture pages do not decode to its values");
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::string(argv[1]) == "--write-fixtures") {
    WriteFixtures(argv[2]);
    return 0;
  }
  if (argc == 3 && std::string(argv[1]) == "--write-fuzz-seeds") {
    WriteFuzzSeeds(argv[2]);
    return 0;
  }
  TestFixtures(ONPAIR_FIXTURE_DIR);
  TestWidthsAndShapes();
  TestTrainedColumns();
  TestGolden();
  TestMalformed();
  TestWriterRejects();
  TestEmptyColumns();
  if (g_failures != 0) {
    std::printf("%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("all OnPair page checks passed\n");
  return 0;
}
