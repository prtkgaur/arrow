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

// Standalone roundtrip validation for the OnPair C++ port. No Arrow deps.
// Build:  g++ -std=c++17 -O2 -I cpp/src onpair.cc onpair_test_standalone.cc -o t
//         (run from repo root, adjust -I to reach parquet/onpair/onpair.h)

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "parquet/onpair/onpair.h"

namespace op = parquet::onpair;

namespace {

int g_failures = 0;

// Pack a set of rows into (bytes, offsets) and roundtrip through OnPair.
bool Roundtrip(const std::vector<std::string>& rows, uint8_t bits, const char* name) {
  std::vector<uint8_t> bytes;
  std::vector<uint32_t> offsets;
  offsets.push_back(0);
  for (const auto& r : rows) {
    bytes.insert(bytes.end(), r.begin(), r.end());
    offsets.push_back(static_cast<uint32_t>(bytes.size()));
  }
  op::Config cfg;
  cfg.max_dict_bits = bits;
  cfg.threshold_fraction = 0.5;
  cfg.seed = 42;

  op::Column col =
      op::Compress(bytes.data(), bytes.size(), offsets.data(), rows.size(), cfg);

  // Whole-column decode.
  size_t dlen = op::DecodedLen(col);
  std::vector<uint8_t> out(dlen + op::kDecodePadding, 0);
  size_t w = op::DecompressInto(col, out.data(), out.size());
  bool ok = (w == bytes.size()) &&
            (bytes.empty() || std::memcmp(out.data(), bytes.data(), bytes.size()) == 0);
  if (!ok) {
    std::printf("  FAIL %-22s bits=%2u: decoded %zu vs raw %zu%s\n", name, bits, w,
                bytes.size(), (w == bytes.size() ? " (content mismatch)" : ""));
    ++g_failures;
    return false;
  }
  // Sanity: every code indexes the dictionary.
  for (uint16_t c : col.codes) {
    if (c >= col.dict.num_tokens()) {
      std::printf("  FAIL %-22s bits=%2u: code out of range\n", name, bits);
      ++g_failures;
      return false;
    }
  }

  // Every row on its own, from the packed stream at the stored width and at 16 bits,
  // which puts row starts at every bit offset in the first case and on bytes in the
  // second.
  if (col.dict.num_tokens() == 0) return true;
  op::StridedDictionary view;
  view.Build(col.dict);
  std::vector<uint32_t> wide(col.codes.begin(), col.codes.end());
  for (size_t width :
       {static_cast<size_t>(op::CodeWidth(col.dict.num_tokens())), size_t{16}}) {
    std::vector<uint8_t> packed = op::PackValues(wide.data(), wide.size(), width);
    for (size_t r = 0; r < rows.size(); ++r) {
      const size_t first = col.row_offsets[r];
      const size_t n = col.row_offsets[r + 1] - first;
      std::vector<uint8_t> row(n * op::kMaxTokenSize + op::kDecodePadding, 0);
      const size_t got = op::DecompressPackedRange(
          view, packed.data(), packed.size(), first, n, width, row.data(), row.size());
      if (got != rows[r].size() || std::memcmp(row.data(), rows[r].data(), got) != 0) {
        std::printf("  FAIL %-22s bits=%2u: row %zu at width %zu\n", name, bits, r,
                    width);
        ++g_failures;
        return false;
      }
    }
  }
  return true;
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
    std::string s = hosts[(x) % 5];
    s += paths[(x >> 16) % 5];
    s += std::to_string(static_cast<uint16_t>(x >> 48));
    out.push_back(std::move(s));
  }
  return out;
}

template <typename Fn>
void ExpectInvalid(Fn&& fn, const char* name) {
  try {
    fn();
    std::printf("  FAIL %-22s: expected invalid_argument\n", name);
    ++g_failures;
  } catch (const std::invalid_argument&) {
  }
}

void ValidateRejectedInputs() {
  const std::vector<uint8_t> bytes{'a', 'b'};
  const std::vector<uint32_t> offsets{0, 2};
  op::Config cfg;

  cfg.max_dict_bits = 7;
  ExpectInvalid([&] { op::Compress(bytes.data(), bytes.size(), offsets.data(), 1, cfg); },
                "dictionary width");

  cfg.max_dict_bits = 9;
  const std::vector<uint32_t> bad_offsets{0, 3};
  ExpectInvalid(
      [&] { op::Compress(bytes.data(), bytes.size(), bad_offsets.data(), 1, cfg); },
      "input offsets");

  const std::vector<uint8_t> oversized_token(17, 'x');
  const std::vector<uint32_t> oversized_offsets{0, 17};
  ExpectInvalid(
      [&] {
        op::CompressWithTokens(bytes.data(), bytes.size(), offsets.data(), 1,
                               oversized_token, oversized_offsets);
      },
      "oversized token");

  op::Column col = op::Compress(bytes.data(), bytes.size(), offsets.data(), 1, cfg);
  std::vector<uint32_t> codes(col.codes.begin(), col.codes.end());
  std::vector<uint8_t> packed =
      op::PackValues(codes.data(), codes.size(), op::CodeWidth(col.dict.num_tokens()));
  std::vector<uint8_t> output(op::DecodedLen(col) + op::kDecodePadding);
  const size_t width = op::CodeWidth(col.dict.num_tokens());

  ExpectInvalid(
      [&] {
        op::DecompressPacked(col.dict, packed.data(), 1, col.codes.size(), width,
                             output.data(), output.size());
      },
      "truncated packed input");
  ExpectInvalid(
      [&] {
        op::DecompressPacked(col.dict, packed.data(), packed.size(), col.codes.size(),
                             width, output.data(), op::DecodedLen(col) - 1);
      },
      "undersized output");
  ExpectInvalid([&] { op::DecompressInto(col, output.data(), output.size() - 1); },
                "undersized plain output");

  op::StridedDictionary view;
  view.Build(col.dict);
  // Through the view, the decode loop checks the output as it writes: a buffer of
  // exactly the decoded bytes plus kDecodePadding decodes, one smaller than the decoded
  // bytes is rejected.
  {
    std::vector<uint8_t> exact(op::DecodedLen(col) + op::kDecodePadding);
    const size_t w =
        op::DecompressPacked(view, packed.data(), packed.size(), col.codes.size(), width,
                             exact.data(), exact.size());
    if (w != bytes.size() || std::memcmp(exact.data(), bytes.data(), w) != 0) {
      std::printf("  FAIL %-22s: exact-size output decodes the wrong bytes\n",
                  "view exact output");
      ++g_failures;
    }
    ExpectInvalid(
        [&] {
          op::DecompressPacked(view, packed.data(), packed.size(), col.codes.size(),
                               width, exact.data(), op::DecodedLen(col) - 1);
        },
        "undersized view output");
  }
  const size_t range_capacity =
      col.codes.size() * view.max_token_len + op::kDecodePadding;
  ExpectInvalid(
      [&] {
        // Eight codes past the end is past the stream's four-byte read padding too.
        op::DecompressPackedRange(view, packed.data(), packed.size(), 8, col.codes.size(),
                                  width, output.data(), range_capacity);
      },
      "range past the stream");
  ExpectInvalid(
      [&] {
        op::DecompressPackedRange(view, packed.data(), packed.size(), 0, col.codes.size(),
                                  width, output.data(), range_capacity - 1);
      },
      "undersized range output");
  const std::vector<uint32_t> outside{static_cast<uint32_t>(col.dict.num_tokens())};
  // At 16 bits a code one past the dictionary always fits the stored width.
  const std::vector<uint8_t> bad = op::PackValues(outside.data(), 1, 16);
  std::vector<uint8_t> one(op::kMaxTokenSize + op::kDecodePadding);
  ExpectInvalid(
      [&] {
        op::DecompressPackedRange(view, bad.data(), bad.size(), 0, 1, 16, one.data(),
                                  one.size());
      },
      "range code outside the dictionary");
  ExpectInvalid(
      [&] {
        op::DecompressPacked(view, bad.data(), bad.size(), 1, 16, one.data(), one.size());
      },
      "view code outside the dictionary");
  ExpectInvalid(
      [&] {
        op::DecompressPacked(col.dict, bad.data(), bad.size(), 1, 16, one.data(),
                             one.size());
      },
      "code outside the dictionary");

  // A dictionary that does not fill its code width: 3 tokens, so 2-bit codes, and the
  // code 3 fits the width but names no token. The strided view now has an entry for
  // every 2-bit code, so the decode loop must find the bad code itself, with no
  // separate pass over the stream to catch it first.
  op::CompactDictionary three;
  three.bytes = {'a', 'b', 'c'};
  three.offsets = {0, 1, 2, 3};
  three.bytes.resize(three.bytes.size() + op::kMaxTokenSize, 0);
  three.RecomputeMaxTokenLen();
  op::StridedDictionary three_view;
  three_view.Build(three);
  if (three_view.num_tokens() != 3) {
    std::printf("  FAIL %-22s: padded view reports %zu tokens\n", "padded view tokens",
                three_view.num_tokens());
    ++g_failures;
  }
  std::vector<uint8_t> decoded(64 + op::kDecodePadding);
  const std::vector<uint32_t> valid{0, 1, 2, 1, 0, 2, 2, 1, 0};
  const std::vector<uint8_t> valid_packed = op::PackValues(valid.data(), valid.size(), 2);
  const size_t got =
      op::DecompressPacked(three_view, valid_packed.data(), valid_packed.size(),
                           valid.size(), 2, decoded.data(), decoded.size());
  if (got != valid.size() || std::memcmp(decoded.data(),
                                         "abcbacc"
                                         "ba",
                                         got) != 0) {
    std::printf("  FAIL %-22s: decoded the wrong bytes\n", "narrow width roundtrip");
    ++g_failures;
  }
  for (size_t at : {size_t{0}, size_t{4}, size_t{8}}) {
    std::vector<uint32_t> with_bad = valid;
    with_bad[at] = 3;
    const std::vector<uint8_t> bad_packed =
        op::PackValues(with_bad.data(), with_bad.size(), 2);
    ExpectInvalid(
        [&] {
          op::DecompressPacked(three_view, bad_packed.data(), bad_packed.size(),
                               with_bad.size(), 2, decoded.data(), decoded.size());
        },
        "narrow width code past the dictionary");
    ExpectInvalid(
        [&] {
          op::DecompressPacked(three, bad_packed.data(), bad_packed.size(),
                               with_bad.size(), 2, decoded.data(), decoded.size());
        },
        "narrow width code past the blob dictionary");
  }
}

// An enum column: each value trains into one token, and the letters and merge steps it
// was built from go unused. The search must store only the used tokens, at the width
// they need, and decode the same bytes; plain Compress keeps every token by default.
void PruneUnusedTokensTest() {
  const char* values[] = {"AUTOMOBILE", "BUILDING", "FURNITURE", "HOUSEHOLD",
                          "MACHINERY"};
  std::vector<uint8_t> bytes;
  std::vector<uint32_t> offsets{0};
  uint64_t x = 7;
  for (size_t i = 0; i < 20000; ++i) {
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    const char* v = values[(x >> 33) % 5];
    bytes.insert(bytes.end(), v, v + std::strlen(v));
    offsets.push_back(static_cast<uint32_t>(bytes.size()));
  }
  const size_t n = offsets.size() - 1;
  const op::Column col =
      op::CompressAuto(bytes.data(), bytes.size(), offsets.data(), n, {});
  std::vector<uint8_t> used(col.dict.num_tokens(), 0);
  for (uint16_t c : col.codes) used[c] = 1;
  if (std::find(used.begin(), used.end(), 0) != used.end()) {
    std::printf("  FAIL %-22s: the searched column keeps an unused token\n",
                "prune unused");
    ++g_failures;
  }
  if (col.dict.num_tokens() != 5 || op::CodeWidth(col.dict.num_tokens()) != 3) {
    std::printf("  FAIL %-22s: %zu tokens, expected the 5 values at 3 bits\n",
                "prune unused", col.dict.num_tokens());
    ++g_failures;
  }
  std::vector<uint8_t> out(bytes.size() + op::kDecodePadding);
  const size_t w = op::DecompressInto(col, out.data(), out.size());
  if (w != bytes.size() || std::memcmp(out.data(), bytes.data(), w) != 0) {
    std::printf("  FAIL %-22s: pruned column decodes the wrong bytes\n", "prune unused");
    ++g_failures;
  }
  op::Config cfg;
  cfg.max_dict_bits = 12;
  cfg.prune_absent_literals = true;
  const op::Column kept =
      op::Compress(bytes.data(), bytes.size(), offsets.data(), n, cfg);
  if (kept.dict.num_tokens() <= col.dict.num_tokens()) {
    std::printf("  FAIL %-22s: Compress pruned with the option off\n", "prune default");
    ++g_failures;
  }
}

// Output buffers from the contract's size, the decoded bytes plus kDecodePadding, down
// to nothing, through the strided view at every width and at stream lengths around the
// group sizes. Each call must either decode the right bytes or reject the buffer, and
// must reject every buffer smaller than the decoded bytes. Each buffer is a heap block
// of exactly that size, so under AddressSanitizer a store past it is caught.
void TightOutputTest() {
  for (size_t bits = 1; bits <= 16; ++bits) {
    const size_t ntok = size_t{1} << bits;
    op::CompactDictionary dict;
    for (size_t t = 0; t < ntok; ++t) {
      const size_t len = 1 + (t * 7) % op::kMaxTokenSize;
      dict.offsets.push_back(static_cast<uint32_t>(dict.bytes.size()));
      for (size_t k = 0; k < len; ++k) dict.bytes.push_back(static_cast<uint8_t>(t + k));
    }
    dict.offsets.push_back(static_cast<uint32_t>(dict.bytes.size()));
    dict.bytes.resize(dict.bytes.size() + op::kMaxTokenSize, 0);
    dict.RecomputeMaxTokenLen();
    op::StridedDictionary view;
    view.Build(dict);
    for (size_t n : {1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 33, 100}) {
      std::vector<uint32_t> codes(n);
      uint64_t x = bits * 1000 + n;
      std::vector<uint8_t> expect;
      for (auto& c : codes) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        c = static_cast<uint32_t>((x >> 33) % ntok);
        const uint8_t* t = dict.token_ptr(static_cast<op::Token>(c));
        expect.insert(expect.end(), t, t + dict.token_len(static_cast<op::Token>(c)));
      }
      const size_t want = expect.size();
      const std::vector<uint8_t> packed = op::PackValues(codes.data(), n, bits);
      for (size_t cap = want + op::kDecodePadding + 1; cap-- > 0;) {
        std::unique_ptr<uint8_t[]> out(new uint8_t[cap == 0 ? 1 : cap]);
        bool threw = false;
        size_t w = 0;
        try {
          w = op::DecompressPacked(view, packed.data(), packed.size(), n, bits, out.get(),
                                   cap);
        } catch (const std::invalid_argument&) {
          threw = true;
        }
        const bool right =
            !threw && w == want && std::memcmp(out.get(), expect.data(), want) == 0;
        if ((!threw && !right) || (cap < want && !threw) ||
            (cap == want + op::kDecodePadding && threw)) {
          std::printf("  FAIL %-22s: %zu bits, %zu codes, capacity %zu of %zu\n",
                      "tight output", bits, n, cap, want);
          ++g_failures;
        }
      }
    }
  }
}

// Values whose long tokens share their first 8 bytes. With long_token_trie off training
// keeps at most 128 tokens of 9 bytes or more per 8-byte prefix, as the paper's OnPair16
// does; on, it keeps more. Both decode the input.
void LongTokenCapTest() {
  std::vector<uint8_t> bytes;
  std::vector<uint32_t> offsets{0};
  for (size_t i = 0; i < 60000; ++i) {
    const std::string v = "Customer#" + std::to_string(100000000 + (i * 7919) % 1000000);
    bytes.insert(bytes.end(), v.begin(), v.end());
    offsets.push_back(static_cast<uint32_t>(bytes.size()));
  }
  const size_t n = offsets.size() - 1;
  size_t most[2] = {0, 0};
  for (bool trie : {false, true}) {
    op::Config cfg = op::Config::Dict16();
    cfg.long_token_trie = trie;
    const op::Column col =
        op::Compress(bytes.data(), bytes.size(), offsets.data(), n, cfg);
    std::map<std::string, size_t> per_prefix;
    for (size_t t = 0; t < col.dict.num_tokens(); ++t) {
      const op::Token id = static_cast<op::Token>(t);
      if (col.dict.token_len(id) > 8) {
        ++per_prefix[std::string(reinterpret_cast<const char*>(col.dict.token_ptr(id)),
                                 8)];
      }
    }
    for (const auto& [prefix, count] : per_prefix)
      most[trie] = std::max(most[trie], count);
    std::vector<uint8_t> out(bytes.size() + op::kDecodePadding);
    const size_t w = op::DecompressInto(col, out.data(), out.size());
    if (w != bytes.size() || std::memcmp(out.data(), bytes.data(), w) != 0) {
      std::printf("  FAIL %-22s: trie=%d decodes the wrong bytes\n", "long token cap",
                  trie);
      ++g_failures;
    }
  }
  if (most[0] > 128 || most[1] <= 128) {
    std::printf("  FAIL %-22s: %zu long tokens per prefix capped, %zu with the trie\n",
                "long token cap", most[0], most[1]);
    ++g_failures;
  }
}

// max_training_bytes stops training early: a tiny budget trains fewer tokens, and the
// column still decodes. A zero budget is rejected.
void TrainingBudgetTest() {
  const std::vector<std::string> rows = SyntheticUrls(20000);
  std::vector<uint8_t> bytes;
  std::vector<uint32_t> offsets{0};
  for (const auto& r : rows) {
    bytes.insert(bytes.end(), r.begin(), r.end());
    offsets.push_back(static_cast<uint32_t>(bytes.size()));
  }
  const size_t n = rows.size();
  op::Config cfg = op::Config::Dict16();
  const size_t full =
      op::Compress(bytes.data(), bytes.size(), offsets.data(), n, cfg).dict.num_tokens();
  cfg.max_training_bytes = 2000;
  const op::Column col = op::Compress(bytes.data(), bytes.size(), offsets.data(), n, cfg);
  std::vector<uint8_t> out(bytes.size() + op::kDecodePadding);
  const size_t w = op::DecompressInto(col, out.data(), out.size());
  if (w != bytes.size() || std::memcmp(out.data(), bytes.data(), w) != 0 ||
      col.dict.num_tokens() >= full) {
    std::printf("  FAIL %-22s: %zu tokens at 2,000 bytes against %zu, or wrong bytes\n",
                "training budget", col.dict.num_tokens(), full);
    ++g_failures;
  }
  cfg.max_training_bytes = 0;
  ExpectInvalid([&] { op::Compress(bytes.data(), bytes.size(), offsets.data(), n, cfg); },
                "zero training budget");
}

// A dictionary trained on the first rows with every literal kept codes later rows,
// including bytes the training never saw, through DictionaryTokenizer.
void PrefixDictionaryTest() {
  const std::vector<std::string> head = SyntheticUrls(5000);
  std::vector<uint8_t> bytes;
  std::vector<uint32_t> offsets{0};
  for (const auto& r : head) {
    bytes.insert(bytes.end(), r.begin(), r.end());
    offsets.push_back(static_cast<uint32_t>(bytes.size()));
  }
  op::Config cfg = op::Config::Dict12();
  cfg.prune_unused_tokens = true;
  cfg.prune_keeps_literals = true;
  const op::Column trained =
      op::Compress(bytes.data(), bytes.size(), offsets.data(), head.size(), cfg);
  std::vector<uint8_t> tail_bytes;
  std::vector<uint32_t> tail_offsets{0};
  for (int i = 0; i < 300; ++i) {
    std::string v = "https://new.example/" + std::to_string(i);
    v.push_back(static_cast<char>(i % 256));
    tail_bytes.insert(tail_bytes.end(), v.begin(), v.end());
    tail_offsets.push_back(static_cast<uint32_t>(tail_bytes.size()));
  }
  const op::DictionaryTokenizer tokenizer(trained.dict);
  op::Column tail;
  tail.dict = trained.dict;
  tokenizer.Tokenize(tail_bytes.data(), tail_bytes.size(), tail_offsets.data(), 300,
                     &tail.codes, &tail.row_offsets);
  std::vector<uint8_t> out(tail_bytes.size() + op::kDecodePadding);
  const size_t w = op::DecompressInto(tail, out.data(), out.size());
  if (w != tail_bytes.size() || std::memcmp(out.data(), tail_bytes.data(), w) != 0) {
    std::printf("  FAIL %-22s: later rows decode wrong\n", "prefix dictionary");
    ++g_failures;
  }
  // Without the literals, a byte training never saw cannot be coded.
  cfg.prune_keeps_literals = false;
  cfg.prune_absent_literals = true;
  const op::Column narrow =
      op::Compress(bytes.data(), bytes.size(), offsets.data(), head.size(), cfg);
  const op::DictionaryTokenizer narrow_tokenizer(narrow.dict);
  ExpectInvalid(
      [&] {
        narrow_tokenizer.Tokenize(tail_bytes.data(), tail_bytes.size(),
                                  tail_offsets.data(), 300, &tail.codes,
                                  &tail.row_offsets);
      },
      "byte missing from the dictionary");
}

}  // namespace

int main() {
  std::printf("OnPair C++ port roundtrip tests\n");
  ValidateRejectedInputs();
  PruneUnusedTokensTest();
  TightOutputTest();
  LongTokenCapTest();
  TrainingBudgetTest();
  PrefixDictionaryTest();

  for (uint8_t bits = 9; bits <= 16; ++bits) {
    // Mixed lengths incl. empty, 1-byte, boundary 8/9, 16, >16.
    Roundtrip({"", "a", "ab", "12345678", "123456789", "0123456789abcdef",
               "0123456789abcdefGHIJ", "hello world hello world"},
              bits, "mixed_lengths");

    // Binary with NUL bytes.
    std::vector<std::string> bin;
    for (int i = 0; i < 40; ++i) {
      std::string s;
      for (int j = 0; j < 30; ++j) s.push_back(static_cast<char>((i * 7 + j * 3) & 0xFF));
      bin.push_back(std::move(s));
    }
    Roundtrip(bin, bits, "binary_nul");

    // Homogeneous (heavy merges).
    Roundtrip(std::vector<std::string>(50, std::string(40, 'a')), bits, "homogeneous");

    // Shared long prefix (exercises long bucket / trie promotion).
    std::vector<std::string> shared;
    for (int i = 0; i < 300; ++i) shared.push_back("https://prefix/" + std::to_string(i));
    Roundtrip(shared, bits, "shared_long_prefix");

    // Synthetic URLs.
    Roundtrip(SyntheticUrls(20000), bits, "synthetic_urls");

    // All-empty and single-empty edge cases.
    Roundtrip({"", "", ""}, bits, "all_empty");
    Roundtrip({}, bits, "no_rows");
  }

  if (g_failures == 0) {
    std::printf("ALL PASS\n");
    return 0;
  }
  std::printf("%d FAILURES\n", g_failures);
  return 1;
}
