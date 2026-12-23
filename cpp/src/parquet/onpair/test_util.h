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

// Column builders shared by the OnPair tests and the generator of their fixtures and
// fuzz seeds.

#pragma once

#include <cstdint>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "parquet/onpair/onpair.h"
#include "parquet/onpair/onpair_page.h"

namespace parquet::onpair::test {

// Values laid out as Compress takes them: value i is bytes[offsets[i], offsets[i + 1]).
struct Rows {
  Rows() = default;
  explicit Rows(const std::vector<std::string>& values) {
    for (const auto& v : values) Add(v);
  }

  void Add(std::string_view v) {
    bytes.insert(bytes.end(), v.begin(), v.end());
    offsets.push_back(static_cast<uint32_t>(bytes.size()));
  }
  size_t size() const { return offsets.size() - 1; }

  std::vector<uint8_t> bytes;
  std::vector<uint32_t> offsets{0};
};

inline Column Compress(const Rows& rows, const Config& config) {
  return ::parquet::onpair::Compress(rows.bytes.data(), rows.bytes.size(),
                                     rows.offsets.data(), rows.size(), config);
}

inline Column CompressAuto(const Rows& rows, const BudgetSearchOptions& options = {},
                           SelectionReport* report = nullptr) {
  return ::parquet::onpair::CompressAuto(rows.bytes.data(), rows.bytes.size(),
                                         rows.offsets.data(), rows.size(), options,
                                         report);
}

// The decoder copies a fixed 16 bytes per token, so the dictionary's bytes carry
// kMaxTokenSize bytes of padding after the last token.
inline CompactDictionary MakeDictionary(const std::vector<std::string>& tokens) {
  CompactDictionary dict;
  dict.offsets.push_back(0);
  for (const auto& t : tokens) {
    dict.bytes.insert(dict.bytes.end(), t.begin(), t.end());
    dict.offsets.push_back(static_cast<uint32_t>(dict.bytes.size()));
  }
  dict.bytes.resize(dict.bytes.size() + kMaxTokenSize, 0);
  dict.RecomputeMaxTokenLen();
  return dict;
}

// A dictionary of `num_tokens` random tokens, token t being 1 + t % 16 bytes, and
// `num_rows` rows of 0 to 40 random codes each. Reaches every code width without
// training.
inline Column SyntheticColumn(size_t num_tokens, size_t num_rows, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<std::string> tokens(num_tokens);
  for (size_t t = 0; t < num_tokens; ++t) {
    tokens[t].resize(1 + t % kMaxTokenSize);
    for (char& c : tokens[t]) c = static_cast<char>(rng());
  }
  Column col;
  col.dict = MakeDictionary(tokens);
  col.row_offsets.push_back(0);
  for (size_t r = 0; r < num_rows; ++r) {
    const size_t n = rng() % 41;
    for (size_t k = 0; k < n; ++k) {
      col.codes.push_back(static_cast<uint16_t>(rng() % num_tokens));
    }
    col.row_offsets.push_back(static_cast<uint32_t>(col.codes.size()));
  }
  return col;
}

// The column whose pages OnPairFormat.md spells out byte by byte: tokens "a", "bc"
// and "def", and the values "abc", "" and "defa".
inline Column DocumentedColumn() {
  Column col;
  col.dict = MakeDictionary({"a", "bc", "def"});
  col.codes = {0, 1, 2, 0};
  col.row_offsets = {0, 2, 2, 4};
  return col;
}

// Values of rows [first, first + n) of `col`, read from its codes and dictionary.
inline std::vector<std::string> RowValues(const Column& col, size_t first, size_t n) {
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

// Lower-case hex, the encoding of the fixtures' .values files.
inline std::string Hex(std::string_view v) {
  static constexpr char kDigits[] = "0123456789abcdef";
  std::string h;
  for (unsigned char c : v) {
    h.push_back(kDigits[c >> 4]);
    h.push_back(kDigits[c & 15]);
  }
  return h;
}

// fixtures/ holds the chunks below, written once and committed: <name>.dictionary,
// the pages <name>.page0, <name>.page1, ..., and <name>.values with one value per line
// in hex after an "=", so an empty value is still a visible line. The tests decode the
// committed bytes rather than freshly written ones, so a change to the writer cannot
// hide a change to the reader; onpair_reference_decoder.py, written from
// OnPairFormat.md alone, decodes the same files. The mixed chunk is trained, so
// rewriting the fixtures after a change to the trainer changes its bytes.
inline constexpr const char* kFixtureNames[] = {"documented", "mixed", "width11",
                                                "empty"};

struct Fixture {
  std::string name;
  Column col;
  size_t rows_per_page;
};

inline std::vector<Fixture> Fixtures() {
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
  std::vector<Fixture> out;
  out.push_back({kFixtureNames[0], DocumentedColumn(), 3});
  out.push_back({kFixtureNames[1], CompressAuto(Rows(mixed)), 100});
  out.push_back({kFixtureNames[2], SyntheticColumn(1500, 100, 11), 40});
  out.push_back(
      {kFixtureNames[3], CompressAuto(Rows(std::vector<std::string>(70, ""))), 64});
  return out;
}

}  // namespace parquet::onpair::test
