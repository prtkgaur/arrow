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

// OnPair compresses short strings against a dictionary of up to 2^16 tokens of 1 to
// 16 bytes each (arXiv:2508.02280). Training differs from the paper in three ways:
// the merge threshold follows the rate at which the dictionary fills, a group of
// long tokens sharing their first 8 bytes can become a trie instead of being capped,
// and the training sample is a seeded shuffle of the rows. Packed code streams are
// least-significant-bit first on any host. The functions here need the input and
// output padding each one documents; onpair_page.h reads and writes the stored
// format, which needs none.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace parquet::onpair {

/// A token's index in the dictionary, which is also its code in a code stream.
using Token = uint16_t;

/// Maximum byte length of any dictionary token, and the fixed width the decoder
/// over-reads per token.
constexpr size_t kMaxTokenSize = 16;

/// Trailing slack an output buffer needs beyond the decoded length: the decoder
/// over-stores a fixed 16-byte chunk for the final token.
constexpr size_t kDecodePadding = kMaxTokenSize;

/// Training configuration.
struct Config {
  /// At most 2^max_dict_bits tokens, with max_dict_bits in 8..16. A budget of 8
  /// needs prune_absent_literals: the 256 single-byte tokens fill a 256-code space
  /// and leave no code for a pair.
  uint8_t max_dict_bits = 12;
  /// Fraction of the column's bytes training reads, in (0, 1].
  double threshold_fraction = 0.15;
  /// Seed of the training-sample shuffle.
  uint64_t seed = 42;
  /// Start the dictionary with only the byte values the column contains, instead of
  /// all 256. Every byte that occurs still has a single-byte token, so every value
  /// can be tokenized without an escape code.
  bool prune_absent_literals = false;
  /// After tokenizing, remove every token the codes do not use, single bytes
  /// included, and renumber the rest in order, so the codes can be narrower. The
  /// dictionary can then tokenize only bytes this column contains: leave this off, or
  /// set prune_keeps_literals, for a dictionary that will code more values.
  bool prune_unused_tokens = false;
  /// When set, a group of more than 128 tokens of 9 or more bytes that share their
  /// first 8 bytes is stored as a trie and keeps every token. When unset, training
  /// makes no merge that would add a token to a full group, as the paper's OnPair16
  /// does; columns with many long tokens sharing a prefix then store larger and train
  /// slower. Matching against a finished dictionary finds every token either way.
  bool long_token_trie = true;
  /// Upper bound on the bytes training reads, whatever threshold_fraction allows, so
  /// that training time is bounded on a large chunk. With the default
  /// threshold_fraction it applies only to chunks above about 427 MiB.
  uint64_t max_training_bytes = uint64_t{64} << 20;
  /// Pruning keeps every single-byte token, used or not, so the dictionary can still
  /// tokenize any input. This is for a dictionary trained on part of a column that
  /// will code the rest; train it with prune_absent_literals unset.
  bool prune_keeps_literals = false;

  static Config Dict12() { return Config{12, 0.15, 42}; }
  static Config Dict16() { return Config{16, 0.15, 42}; }
};

/// The token table a code stream indexes into: Arrow-binary layout (flat bytes +
/// u32 offsets). `bytes` is read-padded by kMaxTokenSize so the decoder's fixed
/// 16-byte over-read stays in bounds.
struct CompactDictionary {
  std::vector<uint8_t> bytes;     // read-padded
  std::vector<uint32_t> offsets;  // length num_tokens + 1

  /// Length of the longest token. The decoder copies a fixed width chosen from it,
  /// so it must not be smaller than the true maximum. The default is safe until
  /// RecomputeMaxTokenLen is called.
  size_t max_token_len = kMaxTokenSize;

  /// Derive max_token_len from `offsets`. Call after building or replacing them.
  void RecomputeMaxTokenLen() {
    size_t m = 0;
    for (size_t t = 0; t + 1 < offsets.size(); ++t) {
      const size_t len = offsets[t + 1] - offsets[t];
      if (len > m) m = len;
    }
    // An empty dictionary keeps the default.
    max_token_len = m == 0 ? kMaxTokenSize : m;
  }

  size_t num_tokens() const { return offsets.empty() ? 0 : offsets.size() - 1; }
  const uint8_t* token_ptr(Token id) const { return bytes.data() + offsets[id]; }
  size_t token_len(Token id) const { return offsets[id + 1] - offsets[id]; }
  /// Token bytes without the read padding.
  size_t logical_bytes() const { return offsets.empty() ? 0 : offsets.back(); }
};

/// Decode-side dictionary with fixed-width slots and a parallel length array.
/// This is derived from CompactDictionary and is not part of the stored format.
struct StridedDictionary {
  /// One slot per token. Also the decoder's fixed over-read width, and a power of
  /// two <= 64, so a 64-byte-aligned base puts every slot inside a single line.
  static constexpr size_t kStride = kMaxTokenSize;

  std::vector<uint8_t> storage;  ///< backing bytes; `slots` is aligned into this
  uint8_t* slots = nullptr;      ///< kStride bytes per token, 64-byte aligned
  /// Parallel token lengths, one byte each. Holds an entry for every code the
  /// dictionary's width can express; the entries past the last token are 0.
  std::vector<uint8_t> lens;
  size_t token_count = 0;  ///< tokens in the dictionary, without the empty entries
  /// As CompactDictionary::max_token_len.
  size_t max_token_len = kMaxTokenSize;

  size_t num_tokens() const { return token_count; }

  void Build(const CompactDictionary& dict);
};

/// A compressed string column. `codes` is the row-concatenated code stream;
/// row k is codes[row_offsets[k] .. row_offsets[k+1]].
struct Column {
  CompactDictionary dict;
  std::vector<uint16_t> codes;
  std::vector<uint32_t> row_offsets;  // length num_rows + 1

  size_t num_rows() const { return row_offsets.empty() ? 0 : row_offsets.size() - 1; }
};

/// Wall-clock seconds spent in each phase of Compress. The three sum to the
/// whole call. Only for attributing encode cost; pass null in a timed run.
struct EncodeProfile {
  double train_s = 0;     ///< greedy pairing pass over the shuffled sample
  double rebuild_s = 0;   ///< sort the dictionary, rebuild the matcher over it
  double tokenize_s = 0;  ///< tokenize every row against the frozen dictionary
};

/// Train a dictionary against (bytes, offsets) and greedily tokenize every row.
///
/// Memory, besides the input: 4 bytes per row for the training order and 4 for the
/// row offsets, up to 2 bytes per input byte for the codes, and the dictionary, at
/// most 1 MiB of tokens and its matcher. Training stops after max_training_bytes;
/// tokenizing is one pass over the input. Allocation failure throws std::bad_alloc
/// and malformed arguments std::invalid_argument; neither leaves partial output.
/// `offsets` has length num_rows + 1; row i is bytes[offsets[i]..offsets[i+1]].
Column Compress(const uint8_t* bytes, size_t bytes_len, const uint32_t* offsets,
                size_t num_rows, const Config& cfg, EncodeProfile* profile = nullptr);

/// Tokenize every row against a token set trained elsewhere, skipping OnPair's
/// own training. `token_bytes`/`token_offsets` are a raw token list in the same
/// layout as CompactDictionary but without the read padding; the returned
/// column's dictionary is its canonical (sorted, padded) form, so token ids are
/// reassigned and the caller's numbering is not preserved.
///
/// This exists so an alternative dictionary trainer can be measured against
/// OnPair's with the parsing pass and the decode pass held literally identical.
/// The token set must contain all 256 single bytes, which is what lets both
/// tokenize without an escape mechanism.
Column CompressWithTokens(const uint8_t* bytes, size_t bytes_len, const uint32_t* offsets,
                          size_t num_rows, const std::vector<uint8_t>& token_bytes,
                          const std::vector<uint32_t>& token_offsets);

/// Exact decoded byte length of the whole column (sum of token lengths).
size_t DecodedLen(const Column& col);

/// Decode the whole column into `out`, returning bytes written.
/// `out_capacity` must include kDecodePadding beyond the decoded bytes.
size_t DecompressInto(const Column& col, uint8_t* out, size_t out_capacity);

/// The 4 bytes at `p` as a little-endian value, on a host of either byte order.
inline uint32_t LoadLe32(const uint8_t* p) {
  uint32_t w;
  std::memcpy(&w, p, sizeof(w));
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
  w = __builtin_bswap32(w);
#endif
  return w;
}

/// Read `nbits` (<=25) at bit offset `bitpos`, little-endian / LSB-first.
/// `p` must have 4 readable bytes at the containing word.
inline uint32_t GetBits(const uint8_t* p, size_t size, size_t bitpos, size_t nbits) {
  const size_t byte_offset = bitpos >> 3;
  if (p == nullptr || nbits == 0 || nbits > 25 || byte_offset > size ||
      size - byte_offset < sizeof(uint32_t)) {
    throw std::invalid_argument("Invalid OnPair bit range");
  }
  const uint32_t w = LoadLe32(p + byte_offset);
  return (w >> (bitpos & 7)) & (nbits >= 32 ? 0xFFFFFFFFu : ((1u << nbits) - 1));
}

/// Pack `n` values (each < 2^bits, bits in 1..=25) LSB-first. The result has 4
/// trailing pad bytes (so a 4-byte window at the last value is in bounds); the
/// logical size is (n*bits+7)/8.
std::vector<uint8_t> PackValues(const uint32_t* vals, size_t n, size_t bits);

/// Decode a bit-packed code stream: read `bits` per code and gather-copy the
/// token. `packed_size` must include the final four-byte read window, and the
/// decoded bytes plus kDecodePadding always fit `out_capacity`.
///
/// Builds a StridedDictionary for the call. To decode several streams against one
/// dictionary, build the view once and use the overload below.
size_t DecompressPacked(const CompactDictionary& dict, const uint8_t* packed,
                        size_t packed_size, size_t ncodes, size_t bits, uint8_t* out,
                        size_t out_capacity);

/// The same against a prebuilt view. Throws before any store that would pass
/// `out_capacity`; the decoded bytes plus kDecodePadding always fit.
size_t DecompressPacked(const StridedDictionary& dict, const uint8_t* packed,
                        size_t packed_size, size_t ncodes, size_t bits, uint8_t* out,
                        size_t out_capacity);

/// Same, and writes to before[i] the bytes decoded before code i, so a caller that
/// knows where each value's codes start can find where its bytes start. `before` must
/// hold `ncodes` entries.
size_t DecompressPackedRecording(const StridedDictionary& dict, const uint8_t* packed,
                                 size_t packed_size, size_t ncodes, size_t bits,
                                 uint8_t* out, size_t out_capacity, uint32_t* before);

/// Decode codes [first_code, first_code + ncodes) of a bit-packed stream without
/// reading the codes before them; the range need not start on a byte. Each code is
/// checked against the dictionary as it is read. `out_capacity` must hold `ncodes`
/// tokens of kMaxTokenSize bytes plus kDecodePadding.
size_t DecompressPackedRange(const StridedDictionary& dict, const uint8_t* packed,
                             size_t packed_size, size_t first_code, size_t ncodes,
                             size_t bits, uint8_t* out, size_t out_capacity);

/// One trained dictionary-budget candidate.
struct BudgetCandidate {
  uint8_t budget = 0;      ///< Config::max_dict_bits used for this candidate
  uint8_t code_width = 0;  ///< bits per stored code, ceil(log2(num_tokens))
  uint32_t num_tokens = 0;
  uint64_t num_codes = 0;
  uint64_t stored_bytes = 0;  ///< ChunkStoredBytes of the candidate, pruned as stored
};

/// Bits per stored code for a dictionary of `num_tokens` tokens: ceil(log2), at
/// least 1. This is narrower than the budget when training stops short of it.
uint8_t CodeWidth(size_t num_tokens);

/// Stored bytes of the column as one dictionary page and one data page in the format
/// of OnPairFormat.md, their headers included and Parquet's page headers not. Cutting
/// the column into more pages adds a header and some row-locator bytes per page,
/// about the same for every budget candidate.
uint64_t ChunkStoredBytes(const Column& col);

/// Which dictionary budgets to train.
struct BudgetSearchOptions {
  /// Budgets to train, each in 8..16. A 12-bit and a 16-bit dictionary, each pruned
  /// to the tokens its codes use, store most columns about as small as the best of
  /// all nine budgets.
  std::vector<uint8_t> budgets = {12, 16};

  /// Everything except the budget, which is set for each candidate. Candidates are
  /// measured after pruning, as they are stored.
  Config base = Config{/*max_dict_bits=*/12, /*threshold_fraction=*/0.15, /*seed=*/42,
                       /*prune_absent_literals=*/true, /*prune_unused_tokens=*/true};
};

/// The candidates and the choice, for logging and tests.
struct SelectionReport {
  /// One entry per budget of BudgetSearchOptions::budgets, in that order.
  std::vector<BudgetCandidate> candidates;
  size_t chosen = 0;  ///< index into `candidates`
  /// Distinct dictionaries among the candidates. Two budgets train to the same
  /// dictionary when training stops below the smaller one; the second reuses the
  /// first one's measurements instead of tokenizing again.
  size_t distinct_dictionaries = 0;
  double encode_s = 0;  ///< whole call, both passes
};

/// Train each requested budget and return the column of the candidate with the
/// smallest ChunkStoredBytes, the narrower budget on a tie.
///
/// The first pass trains and tokenizes each candidate to measure it. The selected
/// budget is then trained and encoded again by Compress, to avoid retaining every
/// candidate's code stream, so n budgets cost n + 1 training passes.
Column CompressAuto(const uint8_t* bytes, size_t bytes_len, const uint32_t* offsets,
                    size_t num_rows, const BudgetSearchOptions& opts,
                    SelectionReport* report = nullptr);

/// The column with only the tokens its codes use, renumbered in their original order,
/// so a dictionary of n used tokens takes CodeWidth(n)-bit codes. Lossless: decoding
/// gives the same bytes. See Config::prune_unused_tokens for when not to.
Column PruneUnusedTokens(Column col, bool keep_literals = false);

/// Tokenizes rows against a fixed dictionary and keeps its token ids, so values that
/// arrive after a dictionary is written can be coded with it. Every byte of the input
/// must have a single-byte token in the dictionary.
class DictionaryTokenizer {
 public:
  explicit DictionaryTokenizer(const CompactDictionary& dict);
  ~DictionaryTokenizer();
  DictionaryTokenizer(const DictionaryTokenizer&) = delete;
  DictionaryTokenizer& operator=(const DictionaryTokenizer&) = delete;

  /// The codes of rows (bytes, offsets) into `codes`, and where each row's codes
  /// start, num_rows + 1 entries, into `row_offsets`; both are replaced.
  void Tokenize(const uint8_t* bytes, size_t bytes_len, const uint32_t* offsets,
                size_t num_rows, std::vector<uint16_t>* codes,
                std::vector<uint32_t>* row_offsets) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace parquet::onpair
