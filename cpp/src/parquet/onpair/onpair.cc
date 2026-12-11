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

#include "parquet/onpair/onpair.h"
#include "parquet/onpair/onpair_page.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

// The decode loop stores exactly one token's length per iteration when a
// predicated store is available, which removes the fixed over-copy entirely. This
// is a compile-time guard on purpose: the portable path below is byte-identical
// and only slower, so a build without SVE loses speed and nothing else.
#if defined(__ARM_FEATURE_SVE) && defined(__BYTE_ORDER__) && \
    __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#  define ONPAIR_SVE 1
#  include <arm_sve.h>
#endif

namespace parquet::onpair {
namespace {

constexpr size_t kBucketPrefixLen = 8;
constexpr size_t kPromoteThreshold = 128;

void ValidateConfig(const Config& cfg) {
  if (cfg.max_dict_bits < 8 || cfg.max_dict_bits > 16) {
    throw std::invalid_argument("OnPair dictionary width must be between 8 and 16 bits");
  }
  if (!std::isfinite(cfg.threshold_fraction) || cfg.threshold_fraction <= 0.0 ||
      cfg.threshold_fraction > 1.0) {
    throw std::invalid_argument("OnPair threshold fraction must be in (0, 1]");
  }
  if (cfg.max_training_bytes == 0) {
    throw std::invalid_argument("OnPair training needs a positive byte budget");
  }
}

void ValidateRows(const uint8_t* bytes, size_t bytes_len, const uint32_t* offsets,
                  size_t num_rows) {
  if (offsets == nullptr) {
    throw std::invalid_argument("OnPair offsets must not be null");
  }
  if (bytes == nullptr && bytes_len != 0) {
    throw std::invalid_argument("OnPair bytes must not be null");
  }
  if (offsets[0] != 0 || offsets[num_rows] > bytes_len) {
    throw std::invalid_argument("OnPair offsets are outside the input buffer");
  }
  for (size_t i = 0; i < num_rows; ++i) {
    if (offsets[i] > offsets[i + 1]) {
      throw std::invalid_argument("OnPair offsets must be nondecreasing");
    }
  }
}

void ValidateDictionary(const CompactDictionary& dict) {
  if (dict.offsets.empty() || dict.offsets.front() != 0 ||
      dict.offsets.back() > dict.bytes.size()) {
    throw std::invalid_argument("Invalid OnPair dictionary offsets");
  }
  size_t actual_max = 0;
  for (size_t i = 0; i + 1 < dict.offsets.size(); ++i) {
    if (dict.offsets[i] >= dict.offsets[i + 1] ||
        dict.offsets[i + 1] - dict.offsets[i] > kMaxTokenSize) {
      throw std::invalid_argument(
          "OnPair dictionary tokens must contain between 1 and 16 bytes");
    }
    actual_max = std::max<size_t>(actual_max, dict.offsets[i + 1] - dict.offsets[i]);
  }
  if (dict.num_tokens() > 65536 || dict.max_token_len < actual_max ||
      dict.max_token_len > kMaxTokenSize ||
      dict.bytes.size() - dict.offsets.back() < kMaxTokenSize) {
    throw std::invalid_argument("Invalid OnPair dictionary metadata or padding");
  }
}

void ValidateCodes(const CompactDictionary& dict, const uint16_t* codes, size_t count) {
  ValidateDictionary(dict);
  for (size_t i = 0; i < count; ++i) {
    if (codes[i] >= dict.num_tokens()) {
      throw std::invalid_argument("OnPair code is outside the dictionary");
    }
  }
}

void ValidatePackedArguments(size_t num_tokens, size_t bits) {
  if (bits == 0 || bits > 16 || bits < CodeWidth(num_tokens)) {
    throw std::invalid_argument("Invalid OnPair packed code width");
  }
}

size_t RequiredPackedSize(size_t count, size_t bits) {
  if (count == 0) return 0;
  if (count - 1 > std::numeric_limits<size_t>::max() / bits) {
    throw std::invalid_argument("OnPair packed stream is too large");
  }
  const size_t last_byte = ((count - 1) * bits) / 8;
  if (last_byte > std::numeric_limits<size_t>::max() - sizeof(uint32_t)) {
    throw std::invalid_argument("OnPair packed stream is too large");
  }
  return last_byte + sizeof(uint32_t);
}

size_t RequiredOutputSize(size_t decoded_size) {
  if (decoded_size > std::numeric_limits<size_t>::max() - kDecodePadding) {
    throw std::invalid_argument("OnPair decoded output is too large");
  }
  return decoded_size == 0 ? 0 : decoded_size + kDecodePadding;
}

// Little-endian packing helpers

/// Pack the low min(len, data_len, 8) bytes of `data` into a little-endian u64;
/// higher bytes read as zero.
inline uint64_t LoadLeU64(const uint8_t* data, size_t data_len, size_t len) {
  size_t n = (len >= kBucketPrefixLen && data_len >= kBucketPrefixLen)
                 ? kBucketPrefixLen
                 : std::min(len, data_len);
  uint64_t v = 0;
  std::memcpy(&v, data, n);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
  v = __builtin_bswap64(v);
#endif
  return v;
}

/// Mask of the low len*8 bits in a u64.
inline uint64_t MaskU64(size_t len) {
  return len >= 8 ? ~uint64_t{0} : ((uint64_t{1} << (len * 8)) - 1);
}

/// Count of matching low bytes between two packed suffixes.
inline size_t MatchingLowBytes(uint64_t x) {
  return x == 0 ? 8 : (static_cast<size_t>(__builtin_ctzll(x)) >> 3);
}

// Flat u64 -> u32 hash table
//
// The tokenizer probes its lookup tables several times per token, so probe cost
// dominates encode time. std::unordered_map is the wrong shape for that: the
// bucket array load and the node load are dependent, so every miss costs two
// serialized cache misses, and at tens of thousands of tokens neither fits in
// cache. Open addressing with the key and value in one 16-byte slot makes the
// common case a single load. Insert order still decides which of two equal keys
// wins, so swapping this in cannot change the tokenization.

constexpr uint32_t kFlatEmpty = ~uint32_t{0};

inline uint64_t MixU64(uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33;
  return x;
}

class FlatU64Map {
 public:
  FlatU64Map() : slots_(kMinSlots), mask_(kMinSlots - 1) {}

  bool empty() const { return size_ == 0; }

  /// Value for `key`, or kFlatEmpty when absent.
  uint32_t Find(uint64_t key) const {
    size_t i = MixU64(key) & mask_;
    for (;;) {
      const Slot& s = slots_[i];
      if (s.val == kFlatEmpty) return kFlatEmpty;
      if (s.key == key) return s.val;
      i = (i + 1) & mask_;
    }
  }

  /// Insert `key`, or overwrite the value already stored under it.
  void Put(uint64_t key, uint32_t val) {
    size_t i = MixU64(key) & mask_;
    for (;;) {
      Slot& s = slots_[i];
      if (s.val == kFlatEmpty) {
        s.key = key;
        s.val = val;
        ++size_;
        // Linear probing degrades sharply past half full; grow well before then.
        if (size_ * 2 > slots_.size()) Grow();
        return;
      }
      if (s.key == key) {
        s.val = val;
        return;
      }
      i = (i + 1) & mask_;
    }
  }

 private:
  struct Slot {
    uint64_t key = 0;
    uint32_t val = kFlatEmpty;
  };
  static constexpr size_t kMinSlots = 64;

  void Grow() {
    std::vector<Slot> old(slots_.size() * 2);
    old.swap(slots_);
    mask_ = slots_.size() - 1;
    for (const Slot& s : old) {
      if (s.val == kFlatEmpty) continue;
      size_t i = MixU64(s.key) & mask_;
      while (slots_[i].val != kFlatEmpty) i = (i + 1) & mask_;
      slots_[i] = s;
    }
  }

  std::vector<Slot> slots_;
  size_t mask_;
  size_t size_ = 0;
};

// Flat pair-frequency counter for the training loop
//
// The trainer touches this once per token boundary, so it sits on the same hot
// path as the matcher and wants the same treatment. Deleting a promoted pair is a
// reset to zero rather than a real erase: a caller cannot tell an absent key from
// a zero count, so the two are equivalent, and it keeps linear probing free of
// tombstones (promotions are also rare - at most one per dictionary entry).

inline uint32_t MixU32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  x *= 0x846ca68bU;
  x ^= x >> 16;
  return x;
}

class FlatFreqMap {
 public:
  FlatFreqMap() : slots_(kMinSlots), mask_(kMinSlots - 1) {}

  /// Saturating increment of `key`'s count (absent == 0), returning the new value.
  uint8_t Bump(uint32_t key) {
    size_t i = MixU32(key) & mask_;
    for (;;) {
      Slot& s = slots_[i];
      if (s.count == kEmptyCount) {
        s.key = key;
        s.count = 1;
        ++size_;
        if (size_ * 2 > slots_.size()) Grow();
        return 1;
      }
      if (s.key == key) {
        if (s.count < 255) ++s.count;
        return static_cast<uint8_t>(s.count);
      }
      i = (i + 1) & mask_;
    }
  }

  /// Forget `key`'s count. Precondition: Bump(key) was called at least once.
  void Reset(uint32_t key) {
    size_t i = MixU32(key) & mask_;
    for (;;) {
      Slot& s = slots_[i];
      if (s.count == kEmptyCount) return;
      if (s.key == key) {
        s.count = 0;
        return;
      }
      i = (i + 1) & mask_;
    }
  }

 private:
  struct Slot {
    uint32_t key = 0;
    uint16_t count = kEmptyCount;
  };
  static constexpr uint16_t kEmptyCount = 0xFFFF;
  static constexpr size_t kMinSlots = 1024;

  void Grow() {
    std::vector<Slot> old(slots_.size() * 2);
    old.swap(slots_);
    mask_ = slots_.size() - 1;
    for (const Slot& s : old) {
      if (s.count == kEmptyCount) continue;
      size_t i = MixU32(s.key) & mask_;
      while (slots_[i].count != kEmptyCount) i = (i + 1) & mask_;
      slots_[i] = s;
    }
  }

  std::vector<Slot> slots_;
  size_t mask_;
  size_t size_ = 0;
};

// Longest-prefix matcher
// Two-tier index per the paper (sec 3.4.1): a hash map for tokens <=8 bytes, and
// 8-byte-prefix buckets (suffixes sorted descending) for 9..16-byte tokens.
// DEVIATION FROM PAPER (D3): the paper's OnPair16 caps each long bucket at 128
// suffixes (sec 3.4.4, dropping extras); this port instead promotes an over-full
// bucket to a trie (PROMOTE_THRESHOLD), keeping all suffixes. Also, the paper's
// static parsing phase (sec 3.4.3) finalizes long-pattern lookup with a minimal
// perfect hash; this port keeps an ordinary hash table (the paper notes the
// perfect-hash path is Rust-only). Encode-time behavior only.

// Prefix filter
//
// One byte per possible two-byte prefix of the data: bit (len-1) is set when some
// token of exactly `len` bytes (2..kBucketPrefixLen) starts with those two bytes,
// and bit 0 when some token longer than kBucketPrefixLen does. Length 1 is left
// out, since a single-byte match always exists and is probed anyway. Packing the
// eight live bits into a byte rather than a u16 halves the table to 64 KB.
//
// Folding the prefix into fewer slots would stay correct - the filter only ever
// SKIPS work, so a collision costs a wasted probe and can never change the answer
// - but measurably loses: at 16 KB and below the index arithmetic costs more than
// the smaller footprint saves, because the live prefix set is already small.

constexpr size_t kPrefixSlots = size_t{1} << 16;
constexpr uint8_t kMaskLongBit = 1;

struct LongEntry {
  uint64_t suffix;
  uint8_t slen;
  Token token;
};

struct TrieNode {
  int token = -1;  // -1 == none
  std::vector<std::pair<uint8_t, uint32_t>> children;
};

struct Bucket {
  std::vector<LongEntry> entries;
  int32_t trie_root = -1;  // >=0 once promoted
};

class LongestPrefixMatcher {
 public:
  /// Empty matcher pre-loaded with the 256 single-byte tokens (ids 0..255). With
  /// `capped`, a group of long tokens sharing their first 8 bytes holds at most
  /// kPromoteThreshold of them: see HasRoom.
  static LongestPrefixMatcher New(bool capped) {
    LongestPrefixMatcher m;
    m.capped_ = capped;
    for (uint16_t i = 0; i <= 255; ++i) {
      m.one_[i] = i;
    }
    m.next_id_ = 256;
    return m;
  }

  /// Empty matcher pre-loaded with `lits` only, ids assigned in the given order.
  /// The ids are positions in `lits`, not the byte values themselves, so
  /// FindLongestMatch's fallback would report a wrong id rather than report
  /// nothing. Callers must seed every byte the data contains; ChooseLiterals does.
  static LongestPrefixMatcher NewWithLiterals(const std::vector<uint8_t>& lits,
                                              bool capped) {
    LongestPrefixMatcher m;
    m.capped_ = capped;
    for (size_t i = 0; i < lits.size(); ++i) {
      m.one_[lits[i]] = static_cast<uint32_t>(i);
    }
    m.next_id_ = static_cast<uint32_t>(lits.size());
    return m;
  }

  /// Build from a complete dictionary: token at index i receives id i.
  static LongestPrefixMatcher FromDictionary(const CompactDictionary& dict) {
    LongestPrefixMatcher m;
    size_t n = dict.num_tokens();
    for (size_t i = 0; i < n; ++i) {
      m.InsertInternal(dict.token_ptr(static_cast<Token>(i)),
                       dict.token_len(static_cast<Token>(i)), static_cast<Token>(i));
    }
    m.next_id_ = static_cast<uint32_t>(n);
    return m;
  }

  /// Insert `data` (len bytes) and assign it the next available token id.
  Token Insert(const uint8_t* data, size_t len) {
    Token id = static_cast<Token>(next_id_++);
    InsertInternal(data, len, id);
    return id;
  }

  size_t size() const { return next_id_; }

  /// Whether Insert may add these bytes: always, unless the matcher is capped and
  /// the token is long and its group of tokens sharing the first 8 bytes is full.
  bool HasRoom(const uint8_t* data, size_t len) const {
    if (!capped_ || len <= kBucketPrefixLen) return true;
    const uint32_t bi = long_map_.Find(LoadLeU64(data, len, kBucketPrefixLen));
    return bi == kFlatEmpty || buckets_[bi].entries.size() < kPromoteThreshold;
  }

  /// Longest token whose bytes are a prefix of `data`, with its length.
  std::pair<Token, size_t> FindLongestMatch(const uint8_t* data, size_t data_len) const {
    size_t max_len = std::min(data_len, kMaxTokenSize);
    uint64_t low64 = LoadLeU64(data, data_len, std::min(max_len, kBucketPrefixLen));

    // Every token of 2 bytes or more shares its first two bytes with the data, so
    // one array read rules out the lengths at which no token can possibly match.
    uint32_t present = max_len >= 2 ? prefix_mask_[low64 & 0xFFFF] : 0;

    if (max_len > kBucketPrefixLen && (present & kMaskLongBit) != 0) {
      uint32_t bucket = long_map_.Find(low64);
      if (bucket != kFlatEmpty) {
        const uint8_t* suf = data + kBucketPrefixLen;
        size_t suf_len = max_len - kBucketPrefixLen;
        const Bucket& b = buckets_[bucket];
        std::pair<Token, size_t> hit{0, 0};
        bool found;
        if (b.trie_root < 0) {
          found =
              SearchLinear(b.entries, LoadLeU64(suf, suf_len, suf_len), suf_len, &hit);
        } else {
          found = SearchTrie(static_cast<uint32_t>(b.trie_root), suf, suf_len, &hit);
        }
        if (found) {
          return {hit.first, kBucketPrefixLen + hit.second};
        }
      }
    }

    // Descend only through the occupied lengths of 3 or more. Bit (len-1) holds
    // length `len`, so clearing bit 0 also drops the long-token bit; lengths 1 and 2
    // have direct tables below.
    size_t short_max = std::min(max_len, kBucketPrefixLen);
    uint32_t cand = present & (((uint32_t{1} << short_max) - 1) & ~uint32_t{3});
    while (cand != 0) {
      size_t len = 32 - static_cast<size_t>(__builtin_clz(cand));
      cand &= ~(uint32_t{1} << (len - 1));
      uint32_t tok = short_by_len_[len].Find(low64 & MaskU64(len));
      if (tok != kFlatEmpty) {
        return {static_cast<Token>(tok), len};
      }
    }
    if (max_len >= 2) {
      uint32_t two = two_[low64 & 0xFFFF];
      if (two != kFlatEmpty) return {static_cast<Token>(two), 2};
    }
    uint32_t one = one_[data[0]];
    if (one != kFlatEmpty) return {static_cast<Token>(one), 1};
    // Precondition: every byte the data contains has a single-byte token, so the
    // probe above hits. Reachable only for a byte outside the seed set, where the
    // id below would be wrong -- see NewWithLiterals.
    return {static_cast<Token>(data[0]), 1};
  }

 private:
  // short_by_len_[len] maps the low-`len`-byte packed key to a token, for len 3..8.
  // Lengths 1 and 2 have dense key spaces, so a direct table indexed by the bytes
  // replaces the hash probe on the most common matches, the literal and the pair.
  FlatU64Map short_by_len_[kBucketPrefixLen + 1];
  std::vector<uint32_t> one_ = std::vector<uint32_t>(256, kFlatEmpty);
  std::vector<uint32_t> two_ = std::vector<uint32_t>(kPrefixSlots, kFlatEmpty);
  FlatU64Map long_map_;  // 8-byte prefix -> index into buckets_
  std::vector<Bucket> buckets_;
  std::vector<TrieNode> pool_;
  std::vector<uint8_t> prefix_mask_ = std::vector<uint8_t>(kPrefixSlots, 0);
  uint32_t next_id_ = 0;
  bool capped_ = false;

  void InsertInternal(const uint8_t* data, size_t len, Token id) {
    if (len == 1) {
      one_[data[0]] = id;
      return;
    }
    if (len >= 2) {
      uint32_t p = static_cast<uint32_t>(data[0]) | (static_cast<uint32_t>(data[1]) << 8);
      uint32_t bit = len <= kBucketPrefixLen ? (uint32_t{1} << (len - 1)) : kMaskLongBit;
      prefix_mask_[p] |= static_cast<uint8_t>(bit);
      if (len == 2) {
        two_[p] = id;
        return;
      }
    }
    if (len <= kBucketPrefixLen) {
      uint64_t key = LoadLeU64(data, len, len);
      short_by_len_[len].Put(key, id);
      return;
    }
    uint64_t prefix = LoadLeU64(data, len, kBucketPrefixLen);
    size_t slen = len - kBucketPrefixLen;
    uint64_t suffix = LoadLeU64(data + kBucketPrefixLen, slen, slen);
    uint32_t bi = long_map_.Find(prefix);
    if (bi == kFlatEmpty) {
      bi = static_cast<uint32_t>(buckets_.size());
      buckets_.emplace_back();
      long_map_.Put(prefix, bi);
    }
    Bucket& b = buckets_[bi];
    if (b.trie_root < 0) {
      // Keep descending-by-length order so the first linear match is longest. The
      // bucket is already ordered, so place the new entry rather than re-sorting
      // the whole thing on every insert - this runs inside the training loop.
      // Two entries can only share a length if they also share a suffix, i.e. if
      // the same token bytes were inserted twice, so where equal lengths land
      // relative to each other is not observable.
      LongEntry e{suffix, static_cast<uint8_t>(slen), id};
      auto by_len_desc = [](const LongEntry& a, const LongEntry& c) {
        return a.slen > c.slen;
      };
      auto at = std::upper_bound(b.entries.begin(), b.entries.end(), e, by_len_desc);
      b.entries.insert(at, e);
      if (b.entries.size() > kPromoteThreshold) {
        BuildTrie(&b);
      }
    } else {
      uint8_t buf[8];
      std::memcpy(buf, &suffix, 8);
      TrieInsert(static_cast<uint32_t>(b.trie_root), buf, slen, id);
    }
  }

  bool SearchLinear(const std::vector<LongEntry>& entries, uint64_t val, size_t max_slen,
                    std::pair<Token, size_t>* out) const {
    for (const LongEntry& e : entries) {
      size_t elen = e.slen;
      if (elen <= max_slen && MatchingLowBytes(val ^ e.suffix) >= elen) {
        *out = {e.token, elen};
        return true;
      }
    }
    return false;
  }

  bool SearchTrie(uint32_t root, const uint8_t* suf, size_t suf_len,
                  std::pair<Token, size_t>* out) const {
    bool have = false;
    uint32_t cur = root;
    for (size_t pos = 0; pos < suf_len; ++pos) {
      uint32_t child;
      if (!TrieFindChild(cur, suf[pos], &child)) break;
      cur = child;
      if (pool_[cur].token >= 0) {
        *out = {static_cast<Token>(pool_[cur].token), pos + 1};
        have = true;
      }
    }
    return have;
  }

  bool TrieFindChild(uint32_t node, uint8_t byte, uint32_t* out) const {
    for (const auto& kv : pool_[node].children) {
      if (kv.first == byte) {
        *out = kv.second;
        return true;
      }
    }
    return false;
  }

  uint32_t TrieAlloc() {
    uint32_t idx = static_cast<uint32_t>(pool_.size());
    pool_.emplace_back();
    return idx;
  }

  void TrieInsert(uint32_t root, const uint8_t* suf, size_t slen, Token token) {
    uint32_t cur = root;
    for (size_t i = 0; i < slen; ++i) {
      uint32_t child;
      if (TrieFindChild(cur, suf[i], &child)) {
        cur = child;
      } else {
        uint32_t new_idx = TrieAlloc();
        pool_[cur].children.emplace_back(suf[i], new_idx);
        cur = new_idx;
      }
    }
    pool_[cur].token = static_cast<int>(token);
  }

  void BuildTrie(Bucket* b) {
    uint32_t root = TrieAlloc();
    for (const LongEntry& e : b->entries) {
      uint8_t buf[8];
      std::memcpy(buf, &e.suffix, 8);
      TrieInsert(root, buf, e.slen, e.token);
    }
    b->entries.clear();
    b->entries.shrink_to_fit();
    b->trie_root = static_cast<int32_t>(root);
  }
};

// Merge-threshold controller - DEVIATION FROM PAPER (D1; see onpair.h)

class DynamicThresholdController {
 public:
  DynamicThresholdController(size_t capacity, uint64_t scan_budget)
      : capacity_(capacity),
        scan_budget_(static_cast<size_t>(scan_budget)),
        check_interval_(std::max<size_t>(capacity / 128, 64)),
        next_checkpoint_(check_interval_) {}

  uint8_t get() const { return threshold_; }
  bool budget_exhausted() const { return bytes_scanned_ > scan_budget_; }
  void on_bytes_scanned(size_t n) { bytes_scanned_ += n; }

  void on_entry_created() {
    ++entries_created_;
    if (entries_created_ >= next_checkpoint_) Rebalance();
  }

 private:
  size_t capacity_;
  size_t scan_budget_;
  size_t check_interval_;
  uint8_t threshold_ = 2;
  size_t entries_created_ = 0;
  size_t bytes_scanned_ = 0;
  size_t entries_at_check_ = 0;
  size_t bytes_at_check_ = 0;
  size_t next_checkpoint_;

  void Rebalance() {
    size_t delta_e = entries_created_ - entries_at_check_;
    size_t delta_b = bytes_scanned_ - bytes_at_check_;
    double recent_rate =
        delta_b > 0 ? static_cast<double>(delta_e) / static_cast<double>(delta_b) : 1e9;
    size_t e_rem = capacity_ > entries_created_ ? capacity_ - entries_created_ : 1;
    size_t b_rem = scan_budget_ > bytes_scanned_ ? scan_budget_ - bytes_scanned_ : 1;
    double target_rate = static_cast<double>(e_rem) / static_cast<double>(b_rem);
    double ratio = target_rate > 0.0 ? recent_rate / target_rate : 1e9;

    if (ratio > 2.0 && threshold_ < 255) {
      ++threshold_;
    } else if (ratio < 0.5 && threshold_ > 2) {
      --threshold_;
    }
    entries_at_check_ = entries_created_;
    bytes_at_check_ = bytes_scanned_;
    next_checkpoint_ = entries_created_ + check_interval_;
  }
};

// Seeded PRNG for training-sample shuffle - DEVIATION FROM PAPER (D4)

inline uint64_t SplitMix64(uint64_t* state) {
  uint64_t z = (*state += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

// Dictionary finalization

/// Sort tokens bytewise-lexicographically, returning fresh (bytes, offsets).
void SortTokens(const std::vector<uint8_t>& bytes, const std::vector<uint32_t>& offsets,
                std::vector<uint8_t>* out_bytes, std::vector<uint32_t>* out_offsets) {
  size_t n = offsets.size() - 1;
  auto tok_begin = [&](size_t id) { return bytes.data() + offsets[id]; };
  auto tok_len = [&](size_t id) { return offsets[id + 1] - offsets[id]; };

  std::vector<size_t> perm(n);
  std::iota(perm.begin(), perm.end(), 0);
  std::sort(perm.begin(), perm.end(), [&](size_t a, size_t b) {
    size_t la = tok_len(a), lb = tok_len(b);
    int cmp = std::memcmp(tok_begin(a), tok_begin(b), std::min(la, lb));
    if (cmp != 0) return cmp < 0;
    return la < lb;
  });

  out_bytes->clear();
  out_bytes->reserve(bytes.size());
  out_offsets->clear();
  out_offsets->reserve(n + 1);
  out_offsets->push_back(0);
  for (size_t old : perm) {
    out_bytes->insert(out_bytes->end(), tok_begin(old), tok_begin(old) + tok_len(old));
    out_offsets->push_back(static_cast<uint32_t>(out_bytes->size()));
  }
}

/// Append zero padding so the fixed 16-byte over-read of any token is in bounds.
void PadRaw(std::vector<uint8_t>* bytes, const std::vector<uint32_t>& offsets) {
  size_t need = static_cast<size_t>(offsets.back()) + kMaxTokenSize;
  if (bytes->size() < need) bytes->resize(need, 0);
}

// Dictionary construction / training (paper sec 3.2)

struct TrainResult {
  CompactDictionary dict;
  LongestPrefixMatcher lpm;
};

/// The single-byte tokens to seed: the byte values the column actually contains.
///
/// An absent byte costs a code for nothing, and at a narrow budget those codes are
/// the whole game. This set never overflows the budget -- there are at most 256 byte
/// values and the narrowest budget holds exactly 256 codes -- so no occurring byte
/// ever goes without a token and the tokenizer stays total with no escape code.
std::vector<uint8_t> ChooseLiterals(const uint8_t* data, size_t total_bytes,
                                    size_t budget) {
  bool present[256] = {};
  for (size_t i = 0; i < total_bytes; ++i) present[data[i]] = true;

  std::vector<uint8_t> lits;
  for (int b = 0; b < 256; ++b) {
    if (present[b]) lits.push_back(static_cast<uint8_t>(b));
  }
  assert(lits.size() <= budget && "a byte alphabet cannot outgrow a 256-code budget");
  (void)budget;
  return lits;
}

TrainResult Train(const uint8_t* data, const uint32_t* offsets, size_t n,
                  const Config& cfg, EncodeProfile* profile) {
  using Clock = std::chrono::steady_clock;
  auto t0 = Clock::now();
  size_t dict_capacity = size_t{1} << cfg.max_dict_bits;

  size_t total_bytes = n == 0 ? 0 : offsets[n];

  std::vector<uint8_t> lits;
  if (cfg.prune_absent_literals) {
    lits = ChooseLiterals(data, total_bytes, dict_capacity);
  } else {
    lits.resize(256);
    for (int i = 0; i < 256; ++i) lits[i] = static_cast<uint8_t>(i);
  }

  std::vector<uint8_t> dict_bytes;
  dict_bytes.reserve(dict_capacity * kMaxTokenSize);
  std::vector<uint32_t> dict_offsets;
  dict_offsets.reserve(dict_capacity + 1);
  dict_offsets.push_back(0);
  for (uint8_t b : lits) {
    dict_bytes.push_back(b);
    dict_offsets.push_back(static_cast<uint32_t>(dict_bytes.size()));
  }
  LongestPrefixMatcher lpm =
      cfg.prune_absent_literals
          ? LongestPrefixMatcher::NewWithLiterals(lits, !cfg.long_token_trie)
          : LongestPrefixMatcher::New(!cfg.long_token_trie);

  size_t capacity = dict_capacity - lits.size();
  DynamicThresholdController ctrl(
      capacity,
      std::min<uint64_t>(static_cast<uint64_t>(static_cast<double>(total_bytes) *
                                               cfg.threshold_fraction),
                         cfg.max_training_bytes));
  uint8_t threshold = ctrl.get();

  std::vector<uint32_t> order(n);
  std::iota(order.begin(), order.end(), 0u);
  // Full Fisher-Yates shuffle of the entire training order (D4 in onpair.h). The
  // dynamic byte budget still stops scanning well before the end, so only a
  // sample is trained on - but drawing that sample from a *full* shuffle avoids
  // skew on sequentially-ordered columns. (The Rust reference crate partial-shuffles
  // only ~0.3n rows and leaves them in the slice's TAIL while the trainer reads from
  // the head, so on ordered data like Customer#000... it trains mostly on
  // low-numbered rows and builds a skewed dictionary. This port already shuffles
  // into the head; a full shuffle matches the reference C++ std::shuffle over all
  // rows and removes any doubt.)
  //
  // Fisher-Yates fixes position i at its i-th swap, so shuffling only the rows
  // training reads gives the same sample as shuffling all of them. The budget stops
  // training after about threshold_fraction of the bytes, so shuffle a little past
  // that share of the rows up front and extend one swap at a time if training reads
  // further.
  uint64_t shuffle_state = cfg.seed;
  size_t shuffled = 0;
  auto shuffle_to = [&](size_t k) {
    for (; shuffled < k; ++shuffled) {
      size_t j =
          shuffled + static_cast<size_t>(SplitMix64(&shuffle_state) % (n - shuffled));
      std::swap(order[shuffled], order[j]);
    }
  };
  shuffle_to(
      std::min(n, static_cast<size_t>(static_cast<double>(n) *
                                      std::min(1.0, cfg.threshold_fraction * 1.1)) +
                      1024));

  FlatFreqMap freq;

  // The literals can fill the budget outright -- 256 of them at an 8-bit budget --
  // in which case the check inside the loop is already true and would let the first
  // insert overrun.
  bool full_dictionary = capacity == 0;
  bool budget_exhausted = false;

  for (size_t sample = 0; sample < n; ++sample) {
    if (full_dictionary || budget_exhausted) break;
    shuffle_to(sample + 1);
    const uint32_t idx = order[sample];

    size_t s_start = offsets[idx];
    size_t s_end = offsets[idx + 1];
    if (s_end == s_start) continue;
    const uint8_t* str = data + s_start;
    size_t len = s_end - s_start;

    auto [prev_id, prev_len] = lpm.FindLongestMatch(str, len);
    size_t pos = prev_len;

    ctrl.on_bytes_scanned(prev_len);
    if (ctrl.budget_exhausted()) {
      budget_exhausted = true;
      break;
    }

    while (pos < len) {
      auto [curr_id, curr_len] = lpm.FindLongestMatch(str + pos, len - pos);
      ctrl.on_bytes_scanned(curr_len);
      if (ctrl.budget_exhausted()) {
        budget_exhausted = true;
        break;
      }

      size_t pair_len = prev_len + curr_len;
      if (pair_len <= kMaxTokenSize) {
        uint32_t key =
            (static_cast<uint32_t>(prev_id) << 16) | static_cast<uint32_t>(curr_id);
        uint8_t count = freq.Bump(key);
        const size_t pair_start = pos - prev_len;
        if (count >= threshold && lpm.HasRoom(str + pair_start, pair_len)) {
          Token new_id = lpm.Insert(str + pair_start, pair_len);
          dict_bytes.insert(dict_bytes.end(), str + pair_start, str + pos + curr_len);
          dict_offsets.push_back(static_cast<uint32_t>(dict_bytes.size()));

          if (lpm.size() == dict_capacity) {
            full_dictionary = true;
            break;
          }
          ctrl.on_entry_created();
          threshold = ctrl.get();

          freq.Reset(key);
          prev_id = new_id;
          prev_len = pair_len;
          pos += curr_len;
          continue;
        }
      }
      prev_id = curr_id;
      prev_len = curr_len;
      pos += curr_len;
    }
  }

  std::vector<uint8_t> sorted_bytes;
  std::vector<uint32_t> sorted_offsets;
  auto t1 = Clock::now();
  SortTokens(dict_bytes, dict_offsets, &sorted_bytes, &sorted_offsets);
  PadRaw(&sorted_bytes, sorted_offsets);

  CompactDictionary dict;
  dict.bytes = std::move(sorted_bytes);
  dict.offsets = std::move(sorted_offsets);
  dict.RecomputeMaxTokenLen();
  LongestPrefixMatcher final_lpm = LongestPrefixMatcher::FromDictionary(dict);
  if (profile != nullptr) {
    profile->train_s = std::chrono::duration<double>(t1 - t0).count();
    profile->rebuild_s = std::chrono::duration<double>(Clock::now() - t1).count();
  }
  return TrainResult{std::move(dict), std::move(final_lpm)};
}

// Parsing: greedy longest-prefix tokenization (paper sec 3.3)

void EncodeStrings(const uint8_t* data, const uint32_t* offsets, size_t n,
                   const LongestPrefixMatcher& lpm, std::vector<uint16_t>* codes,
                   std::vector<uint32_t>* row_offsets) {
  row_offsets->push_back(0);
  for (size_t i = 0; i < n; ++i) {
    size_t s = offsets[i];
    size_t e = offsets[i + 1];
    size_t pos = s;
    while (pos < e) {
      auto [tok, mlen] = lpm.FindLongestMatch(data + pos, e - pos);
      codes->push_back(tok);
      pos += mlen;
    }
    row_offsets->push_back(static_cast<uint32_t>(codes->size()));
  }
}

}  // namespace

// Public API

Column Compress(const uint8_t* bytes, size_t bytes_len, const uint32_t* offsets,
                size_t num_rows, const Config& cfg, EncodeProfile* profile) {
  ValidateConfig(cfg);
  ValidateRows(bytes, bytes_len, offsets, num_rows);
  TrainResult tr = Train(bytes, offsets, num_rows, cfg, profile);
  Column col;
  col.dict = std::move(tr.dict);
  col.codes.reserve(num_rows == 0 ? 0 : offsets[num_rows]);
  col.row_offsets.reserve(num_rows + 1);
  auto t0 = std::chrono::steady_clock::now();
  EncodeStrings(bytes, offsets, num_rows, tr.lpm, &col.codes, &col.row_offsets);
  if (profile != nullptr) {
    profile->tokenize_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  if (cfg.prune_unused_tokens)
    col = PruneUnusedTokens(std::move(col), cfg.prune_keeps_literals);
  return col;
}

Column PruneUnusedTokens(Column col, bool keep_literals) {
  const size_t n = col.dict.num_tokens();
  std::vector<uint8_t> used(n, 0);
  for (uint16_t c : col.codes) used[c] = 1;
  if (keep_literals) {
    for (size_t t = 0; t < n; ++t) {
      if (col.dict.token_len(static_cast<Token>(t)) == 1) used[t] = 1;
    }
  }
  std::vector<uint16_t> remap(n, 0);
  CompactDictionary dict;
  dict.offsets.push_back(0);
  for (size_t t = 0; t < n; ++t) {
    if (!used[t]) continue;
    remap[t] = static_cast<uint16_t>(dict.offsets.size() - 1);
    dict.bytes.insert(dict.bytes.end(), col.dict.bytes.begin() + col.dict.offsets[t],
                      col.dict.bytes.begin() + col.dict.offsets[t + 1]);
    dict.offsets.push_back(static_cast<uint32_t>(dict.bytes.size()));
  }
  if (dict.num_tokens() == n) return col;
  dict.bytes.resize(dict.bytes.size() + kMaxTokenSize, 0);  // read padding
  dict.RecomputeMaxTokenLen();
  for (uint16_t& c : col.codes) c = remap[c];
  col.dict = std::move(dict);
  return col;
}

Column CompressWithTokens(const uint8_t* bytes, size_t bytes_len, const uint32_t* offsets,
                          size_t num_rows, const std::vector<uint8_t>& token_bytes,
                          const std::vector<uint32_t>& token_offsets) {
  if (token_offsets.empty() || token_offsets.front() != 0 ||
      token_offsets.back() != token_bytes.size() || token_offsets.size() > 65537) {
    throw std::invalid_argument("Invalid OnPair token offsets");
  }
  std::array<bool, 256> has_literal{};
  for (size_t i = 0; i + 1 < token_offsets.size(); ++i) {
    const size_t length = token_offsets[i + 1] - token_offsets[i];
    if (token_offsets[i] > token_offsets[i + 1] || length == 0 ||
        length > kMaxTokenSize) {
      throw std::invalid_argument("OnPair tokens must contain between 1 and 16 bytes");
    }
    if (token_offsets[i + 1] - token_offsets[i] == 1) {
      has_literal[token_bytes[token_offsets[i]]] = true;
    }
  }
  if (!std::all_of(has_literal.begin(), has_literal.end(),
                   [](bool present) { return present; })) {
    throw std::invalid_argument("OnPair token set must contain every byte literal");
  }
  ValidateRows(bytes, bytes_len, offsets, num_rows);
  std::vector<uint8_t> sorted_bytes;
  std::vector<uint32_t> sorted_offsets;
  SortTokens(token_bytes, token_offsets, &sorted_bytes, &sorted_offsets);
  PadRaw(&sorted_bytes, sorted_offsets);

  Column col;
  col.dict.bytes = std::move(sorted_bytes);
  col.dict.offsets = std::move(sorted_offsets);
  col.dict.RecomputeMaxTokenLen();
  LongestPrefixMatcher lpm = LongestPrefixMatcher::FromDictionary(col.dict);

  col.codes.reserve(num_rows == 0 ? 0 : offsets[num_rows]);
  col.row_offsets.reserve(num_rows + 1);
  EncodeStrings(bytes, offsets, num_rows, lpm, &col.codes, &col.row_offsets);
  return col;
}

struct DictionaryTokenizer::Impl {
  CompactDictionary dict;
  LongestPrefixMatcher lpm;
  std::array<bool, 256> has_literal{};
};

DictionaryTokenizer::DictionaryTokenizer(const CompactDictionary& dict)
    : impl_(new Impl{dict, LongestPrefixMatcher{}, {}}) {
  ValidateDictionary(impl_->dict);
  impl_->lpm = LongestPrefixMatcher::FromDictionary(impl_->dict);
  for (size_t t = 0; t < impl_->dict.num_tokens(); ++t) {
    const Token id = static_cast<Token>(t);
    if (impl_->dict.token_len(id) == 1)
      impl_->has_literal[*impl_->dict.token_ptr(id)] = true;
  }
}

DictionaryTokenizer::~DictionaryTokenizer() = default;

void DictionaryTokenizer::Tokenize(const uint8_t* bytes, size_t bytes_len,
                                   const uint32_t* offsets, size_t num_rows,
                                   std::vector<uint16_t>* codes,
                                   std::vector<uint32_t>* row_offsets) const {
  ValidateRows(bytes, bytes_len, offsets, num_rows);
  for (size_t i = offsets[0]; i < offsets[num_rows]; ++i) {
    if (!impl_->has_literal[bytes[i]]) {
      throw std::invalid_argument("OnPair dictionary has no token for an input byte");
    }
  }
  codes->clear();
  row_offsets->clear();
  codes->reserve(offsets[num_rows] - offsets[0]);
  row_offsets->reserve(num_rows + 1);
  EncodeStrings(bytes, offsets, num_rows, impl_->lpm, codes, row_offsets);
}

size_t DecodedLen(const Column& col) {
  ValidateCodes(col.dict, col.codes.data(), col.codes.size());
  size_t sum = 0;
  for (uint16_t c : col.codes) {
    const size_t length = col.dict.token_len(c);
    if (sum > std::numeric_limits<size_t>::max() - length) {
      throw std::invalid_argument("OnPair decoded output is too large");
    }
    sum += length;
  }
  return sum;
}

void StridedDictionary::Build(const CompactDictionary& dict) {
  ValidateDictionary(dict);
  // Align `slots` to a cache line so that a kStride-byte slot, kStride being a
  // power of two no larger than a line, never straddles two lines. std::vector
  // only promises alignment for its element type, so over-allocate by one line
  // and point into `storage` at the first aligned byte.
  constexpr size_t kAlign = 64;
  const size_t ntokens = dict.num_tokens();
  // One entry for every code the dictionary's width can express, the ones past the
  // last token empty, so a decoder can look up any code a stream of that width holds
  // without reading past the view, and check the codes as it decodes them.
  const size_t entries = ntokens == 0 ? 0 : size_t{1} << CodeWidth(ntokens);
  const size_t slot_bytes = (entries * kStride + kAlign - 1) / kAlign * kAlign;
  storage.assign(slot_bytes + kAlign, 0);
  const size_t misalign = reinterpret_cast<uintptr_t>(storage.data()) % kAlign;
  slots = storage.data() + (misalign == 0 ? 0 : kAlign - misalign);
  lens.assign(entries, 0);
  token_count = ntokens;
  for (size_t t = 0; t < ntokens; ++t) {
    // Tokens are capped at kMaxTokenSize == kStride by training, so a token fills
    // at most its own slot and a length always fits in a byte. The zero-fill above
    // is what makes the unused tail of a slot well-defined for a fixed-width read.
    const size_t len = dict.offsets[t + 1] - dict.offsets[t];
    std::memcpy(slots + t * kStride, dict.bytes.data() + dict.offsets[t], len);
    lens[t] = static_cast<uint8_t>(len);
  }
  max_token_len = dict.max_token_len;
}

namespace {

// Shared body of DecompressInto over the strided view, parameterised on the copy
// width for the same reason the packed kernels are. See max_token_len.
template <size_t kCopy>
size_t DecompressIntoStrided(const StridedDictionary& dict, const Column& col,
                             uint8_t* out) {
  const uint8_t* slots = dict.slots;
  const uint8_t* lens = dict.lens.data();
  size_t w = 0;
  for (uint16_t code : col.codes) {
    std::memcpy(out + w, slots + size_t{code} * StridedDictionary::kStride, kCopy);
    w += lens[code];
  }
  return w;
}

#if defined(ONPAIR_SVE)
// As above, storing exactly the token's length. One predicate serves both sides:
// the load cannot read past the slot and the store writes no byte it does not own,
// so there is no over-copy and no width dispatch.
size_t DecompressIntoStridedExact(const StridedDictionary& dict, const Column& col,
                                  uint8_t* out) {
  const uint8_t* slots = dict.slots;
  const uint8_t* lens = dict.lens.data();
  size_t w = 0;
  for (uint16_t code : col.codes) {
    const uint8_t* src = slots + size_t{code} * StridedDictionary::kStride;
    const uint32_t len = lens[code];
    svbool_t pg = svwhilelt_b8_u32(0u, len);
    svst1_u8(pg, out + w, svld1_u8(pg, src));
    w += len;
  }
  return w;
}
#endif

}  // namespace

size_t DecompressInto(const Column& col, uint8_t* out, size_t out_capacity) {
  ValidateCodes(col.dict, col.codes.data(), col.codes.size());
  const size_t decoded_size = DecodedLen(col);
  if ((out == nullptr && decoded_size != 0) ||
      out_capacity < RequiredOutputSize(decoded_size)) {
    throw std::invalid_argument("OnPair output buffer is too small");
  }
  StridedDictionary view;
  view.Build(col.dict);
#if defined(ONPAIR_SVE)
  return DecompressIntoStridedExact(view, col, out);
#else
  const size_t maxlen = col.dict.max_token_len;
  if (maxlen <= 4) return DecompressIntoStrided<4>(view, col, out);
  if (maxlen <= 8) return DecompressIntoStrided<8>(view, col, out);
  return DecompressIntoStrided<kMaxTokenSize>(view, col, out);
#endif
}

std::vector<uint8_t> PackValues(const uint32_t* vals, size_t n, size_t bits) {
  if (bits == 0 || bits > 25 || (vals == nullptr && n != 0) ||
      n > (std::numeric_limits<size_t>::max() - 7) / bits) {
    throw std::invalid_argument("Invalid OnPair bit-packing arguments");
  }
  std::vector<uint8_t> out((n * bits + 7) / 8 + 4, 0);
  // Accumulate in a register and store each byte once it is complete, rather than
  // reading back and rewriting four output bytes per value.
  uint64_t pending = 0;
  size_t pending_bits = 0, byte = 0;
  for (size_t i = 0; i < n; ++i) {
    if (vals[i] >= (uint32_t{1} << bits)) {
      throw std::invalid_argument("OnPair value does not fit the packed width");
    }
    pending |= static_cast<uint64_t>(vals[i]) << pending_bits;  // pending_bits < 8
    pending_bits += bits;
    while (pending_bits >= 8) {
      out[byte++] = static_cast<uint8_t>(pending);
      pending >>= 8;
      pending_bits -= 8;
    }
  }
  if (pending_bits != 0) out[byte] = static_cast<uint8_t>(pending);
  return out;
}

namespace {

// Random dictionary access, rather than output stores, limits these loops. Each token
// sits in a fixed slot of the strided view and its length in a dense byte array small
// enough to stay resident, so decoding a code costs one unpredictable payload lookup.
// Block prefetching cannot hide a lookup whose index becomes available only one code
// before use, and would add another pass.
// Each loop iteration decodes a group of at least kGroupCodesRequest codes, rounded
// up to a whole phase period (below): eight codes at the widths whose period is
// eight, and four at 14 and 16. Four is the smallest request that benefits both
// predicated and portable stores; larger ones increase code size and leave longer
// scalar remainders without a consistent throughput gain.
constexpr size_t kGroupCodesRequest = 4;

// Group unroll on the bit cursor's phase period.
//
// At a fixed code width the (byte offset, intra-byte shift) pair a code is read
// with repeats with period 8 / gcd(kBits, 8) codes: 8 at the widths coprime with 8,
// 4 at 10 and 14, 2 at 12, 1 at 16. Unrolling by that period turns every offset and
// every shift into a compile-time constant and advances the stream pointer once per
// group instead of once per code, so the cursor arithmetic a per-code loop does
// disappears.
//
// Any multiple of the period preserves constant offsets. A minimum group size also
// exposes independent dictionary reads when the period is one, as it is at 16 bits.
// The implementation remains a single pass with no staging or prefetch traffic.
//
// A group's last code is read by a 4-byte load at a constant offset, which runs at
// most 3 bytes past the group at every width and group size used here. PackValues
// carries 4 zero-filled tail bytes, which covers it.
template <size_t kBits, size_t kRequest>
struct PackedCodeGroup {
  static constexpr size_t Gcd(size_t a, size_t b) { return b == 0 ? a : Gcd(b, a % b); }
  static constexpr size_t kPeriod = 8 / Gcd(kBits, 8);
  // A group has to consume a whole number of bytes so the next group starts at bit
  // offset zero again. That holds for any multiple of the period, so round up.
  static constexpr size_t kCodes =
      kRequest == 0 ? kPeriod : ((kRequest + kPeriod - 1) / kPeriod) * kPeriod;
  static constexpr size_t kBytes = kBits * kCodes / 8;
  static_assert(kBytes * 8 == kBits * kCodes, "a group must be a whole number of bytes");
};

template <size_t kBits, size_t J>
inline uint32_t GroupCodeAt(const uint8_t* p) {
  constexpr size_t kOff = (J * kBits) / 8;
  constexpr size_t kShift = (J * kBits) % 8;
  static_assert(kBits >= 1 && kBits <= 25, "the mask below would overflow");
  static_assert(kShift + kBits <= 32, "one 4-byte load must cover the code");
  constexpr uint32_t kMask = (uint32_t{1} << kBits) - 1;
  const uint32_t word = LoadLe32(p + kOff);
  return (word >> kShift) & kMask;
}

// One call per code in the group, in stream order. A fold over the comma operator
// is sequenced left to right, which the callers rely on: the write cursor advances
// by each token's own length in turn.
template <size_t kBits, typename Emit, size_t... J>
__attribute__((always_inline)) inline void ForEachCodeInGroup(const uint8_t* p, Emit emit,
                                                              std::index_sequence<J...>) {
  (emit(GroupCodeAt<kBits, J>(p)), ...);
}

// The strided portable loop, group-unrolled.
template <size_t kCopy, size_t kBits, bool kRecord>
size_t DecompressStridedGroupBits(const StridedDictionary& dict, const uint8_t* packed,
                                  size_t ncodes, uint8_t* out, size_t cap,
                                  uint32_t* max_code, uint32_t* before) {
  using Group = PackedCodeGroup<kBits, kGroupCodesRequest>;
  const uint8_t* slots = dict.slots;
  const uint8_t* lens = dict.lens.data();
  const uint8_t* p = packed;
  size_t w = 0;
  uint32_t mc = 0;
  // Forced inline: with the largest-code update in it, GCC 11 otherwise outlines this
  // lambda at some widths (9 and 11 among them) and calls it once per code.
  auto emit = [&](uint32_t code) __attribute__((always_inline)) {
    mc = code > mc ? code : mc;
    if constexpr (kRecord) *before++ = static_cast<uint32_t>(w);
    std::memcpy(out + w, slots + size_t{code} * StridedDictionary::kStride, kCopy);
    w += lens[code];
  };
  // A group writes at most kGroupBound bytes past where it starts. The output bound is
  // checked once per block of about 64 codes while a block's worth of room is left,
  // then once per group, then per code in the tail.
  constexpr size_t kGroupBound = Group::kCodes * kMaxTokenSize;
  constexpr size_t kBlock = Group::kCodes >= 64 ? 1 : 64 / Group::kCodes;
  const size_t ngroups = ncodes / Group::kCodes;
  size_t g = 0;
  for (; g + kBlock <= ngroups && cap - w >= kBlock * kGroupBound; g += kBlock) {
    for (size_t k = 0; k < kBlock; ++k) {
      ForEachCodeInGroup<kBits>(p, emit, std::make_index_sequence<Group::kCodes>{});
      p += Group::kBytes;
    }
  }
  for (; g < ngroups && cap - w >= kGroupBound; ++g) {
    ForEachCodeInGroup<kBits>(p, emit, std::make_index_sequence<Group::kCodes>{});
    p += Group::kBytes;
  }
  // A whole number of groups consumes a whole number of bytes, so the cursor is
  // byte aligned here and the tail starts its own bit offset from zero.
  constexpr uint32_t kMask = (uint32_t{1} << kBits) - 1;
  size_t bitpos = 0;
  for (size_t i = g * Group::kCodes; i < ncodes; ++i) {
    const uint32_t word = LoadLe32(p + (bitpos >> 3));
    uint32_t code = (word >> (bitpos & 7)) & kMask;
    bitpos += kBits;
    if (cap - w < kMaxTokenSize)
      throw std::invalid_argument("OnPair output buffer is too small");
    emit(code);
  }
  *max_code = mc > *max_code ? mc : *max_code;
  return w;
}

#if defined(ONPAIR_SVE)
// And with a predicated store. One predicate covers the load and the store, so the
// loop reads only the token's own bytes and writes only the bytes it owns: there is no
// fixed over-copy, and no reason to dispatch on max_token_len.
template <size_t kBits, bool kRecord>
size_t DecompressStridedGroupExactBits(const StridedDictionary& dict,
                                       const uint8_t* packed, size_t ncodes, uint8_t* out,
                                       size_t cap, uint32_t* max_code, uint32_t* before) {
  using Group = PackedCodeGroup<kBits, kGroupCodesRequest>;
  const uint8_t* slots = dict.slots;
  const uint8_t* lens = dict.lens.data();
  const uint8_t* p = packed;
  size_t w = 0;
  uint32_t mc = 0;
  // Forced inline, for the reason given in DecompressStridedGroupBits.
  auto emit = [&](uint32_t code) __attribute__((always_inline)) {
    mc = code > mc ? code : mc;
    if constexpr (kRecord) *before++ = static_cast<uint32_t>(w);
    const uint32_t len = lens[code];
    svbool_t pg = svwhilelt_b8_u32(0u, len);
    svst1_u8(pg, out + w,
             svld1_u8(pg, slots + size_t{code} * StridedDictionary::kStride));
    w += len;
  };
  // The output bound as in DecompressStridedGroupBits.
  constexpr size_t kGroupBound = Group::kCodes * kMaxTokenSize;
  constexpr size_t kBlock = Group::kCodes >= 64 ? 1 : 64 / Group::kCodes;
  const size_t ngroups = ncodes / Group::kCodes;
  size_t g = 0;
  for (; g + kBlock <= ngroups && cap - w >= kBlock * kGroupBound; g += kBlock) {
    for (size_t k = 0; k < kBlock; ++k) {
      ForEachCodeInGroup<kBits>(p, emit, std::make_index_sequence<Group::kCodes>{});
      p += Group::kBytes;
    }
  }
  for (; g < ngroups && cap - w >= kGroupBound; ++g) {
    ForEachCodeInGroup<kBits>(p, emit, std::make_index_sequence<Group::kCodes>{});
    p += Group::kBytes;
  }
  constexpr uint32_t kMask = (uint32_t{1} << kBits) - 1;
  size_t bitpos = 0;
  for (size_t i = g * Group::kCodes; i < ncodes; ++i) {
    const uint32_t word = LoadLe32(p + (bitpos >> 3));
    uint32_t code = (word >> (bitpos & 7)) & kMask;
    bitpos += kBits;
    if (cap - w < kMaxTokenSize)
      throw std::invalid_argument("OnPair output buffer is too small");
    emit(code);
  }
  *max_code = mc > *max_code ? mc : *max_code;
  return w;
}
#endif

// Runtime fallback for valid widths that training does not produce.
template <size_t kCopy, bool kRecord>
size_t DecompressStridedFixed(const StridedDictionary& dict, const uint8_t* packed,
                              size_t ncodes, size_t bits, uint8_t* out, size_t cap,
                              uint32_t* max_code, uint32_t* before) {
  const uint8_t* slots = dict.slots;
  const uint8_t* lens = dict.lens.data();
  const uint32_t mask = (bits >= 32) ? 0xFFFFFFFFu : ((1u << bits) - 1);
  size_t bitpos = 0, w = 0;
  uint32_t mc = 0;
  for (size_t i = 0; i < ncodes; ++i) {
    const uint32_t word = LoadLe32(packed + (bitpos >> 3));
    uint32_t code = (word >> (bitpos & 7)) & mask;
    bitpos += bits;
    mc = code > mc ? code : mc;
    if (cap - w < kMaxTokenSize)
      throw std::invalid_argument("OnPair output buffer is too small");
    if constexpr (kRecord) *before++ = static_cast<uint32_t>(w);
    std::memcpy(out + w, slots + size_t{code} * StridedDictionary::kStride, kCopy);
    w += lens[code];
  }
  *max_code = mc > *max_code ? mc : *max_code;
  return w;
}

// Resolve `bits` to a constant for the widths a trained dictionary can produce,
// falling back to the runtime-width loop otherwise so no input is rejected.
//
// Seeding only observed bytes permits dictionaries below 256 tokens, so dispatch
// every width that training can produce rather than sending narrow widths through
// the runtime fallback.
#define ONPAIR_DISPATCH_BITS(bits, CALL, FALLBACK) \
  switch (bits) {                                  \
    case 1:                                        \
      return CALL(1);                              \
    case 2:                                        \
      return CALL(2);                              \
    case 3:                                        \
      return CALL(3);                              \
    case 4:                                        \
      return CALL(4);                              \
    case 5:                                        \
      return CALL(5);                              \
    case 6:                                        \
      return CALL(6);                              \
    case 7:                                        \
      return CALL(7);                              \
    case 8:                                        \
      return CALL(8);                              \
    case 9:                                        \
      return CALL(9);                              \
    case 10:                                       \
      return CALL(10);                             \
    case 11:                                       \
      return CALL(11);                             \
    case 12:                                       \
      return CALL(12);                             \
    case 13:                                       \
      return CALL(13);                             \
    case 14:                                       \
      return CALL(14);                             \
    case 15:                                       \
      return CALL(15);                             \
    case 16:                                       \
      return CALL(16);                             \
    default:                                       \
      return FALLBACK;                             \
  }

template <size_t kCopy, bool kRecord>
size_t DecompressStridedDispatchBits(const StridedDictionary& dict, const uint8_t* packed,
                                     size_t ncodes, size_t bits, uint8_t* out, size_t cap,
                                     uint32_t* max_code, uint32_t* before) {
#define ONPAIR_STRIDED(B)                                                       \
  DecompressStridedGroupBits<kCopy, B, kRecord>(dict, packed, ncodes, out, cap, \
                                                max_code, before)
  ONPAIR_DISPATCH_BITS(bits, ONPAIR_STRIDED,
                       (DecompressStridedFixed<kCopy, kRecord>(
                           dict, packed, ncodes, bits, out, cap, max_code, before)))
#undef ONPAIR_STRIDED
}

// Decode through a view, choosing the exact-length store where the target has one.
//
// `max_code` receives the largest code decoded, so the caller can reject a stream with a
// code past the last token without a separate pass over it. The kernels check `cap`, the
// bytes `out` holds, as they write, and throw before a store that would not fit.
template <bool kRecord>
size_t DecompressThroughView(const StridedDictionary& dict, const uint8_t* packed,
                             size_t ncodes, size_t bits, uint8_t* out, size_t cap,
                             uint32_t* max_code, uint32_t* before) {
#if defined(ONPAIR_SVE)
#  define ONPAIR_STRIDED_EXACT(B)                                               \
    DecompressStridedGroupExactBits<B, kRecord>(dict, packed, ncodes, out, cap, \
                                                max_code, before)
  ONPAIR_DISPATCH_BITS(bits, ONPAIR_STRIDED_EXACT,
                       (DecompressStridedFixed<kMaxTokenSize, kRecord>(
                           dict, packed, ncodes, bits, out, cap, max_code, before)))
#  undef ONPAIR_STRIDED_EXACT
#else
  // Read the width, do not scan for it: an O(tokens) scan here costs 1-3% on
  // dictionaries of 20-60k tokens, which is charged to decode for something a
  // stored format keeps in its header. See CompactDictionary::max_token_len.
  //
  // Only widths a single store can carry, for the reason recorded above: a 12-byte
  // copy moves 25% fewer bytes than 16 but needs two stores and lost 4-6% wherever
  // it applied. Narrowing to 8 is worth 25-28% on the corpora that allow it.
  //
  // `out` needs kDecodePadding of slack either way, and a slot is zero-filled out
  // to kStride, so every width here is in bounds and reads defined bytes.
  const size_t maxlen = dict.max_token_len;
  if (maxlen <= 4)
    return DecompressStridedDispatchBits<4, kRecord>(dict, packed, ncodes, bits, out, cap,
                                                     max_code, before);
  if (maxlen <= 8)
    return DecompressStridedDispatchBits<8, kRecord>(dict, packed, ncodes, bits, out, cap,
                                                     max_code, before);
  return DecompressStridedDispatchBits<kMaxTokenSize, kRecord>(
      dict, packed, ncodes, bits, out, cap, max_code, before);
#endif
}

// The checks DecompressPacked owes its caller before decoding, made with plain word
// loads after one bounds check on the whole stream. Every code must index the
// dictionary, which needs a pass only when `scan_codes` asks for it and the width can
// express a code past the last token. The output bound is the decode loop's to check.
void CheckPackedStream(const uint8_t* packed, size_t packed_size, size_t ncodes,
                       size_t bits, size_t num_tokens, const uint8_t* out,
                       bool scan_codes) {
  ValidatePackedArguments(num_tokens, bits);
  if (packed == nullptr && ncodes != 0) {
    throw std::invalid_argument("OnPair packed input must not be null");
  }
  if (packed_size < RequiredPackedSize(ncodes, bits)) {
    throw std::invalid_argument("OnPair packed input is truncated");
  }
  if (ncodes == 0) return;
  const uint32_t mask = (uint32_t{1} << bits) - 1;
  if (scan_codes && num_tokens <= mask) {
    uint32_t max_code = 0;
    for (size_t i = 0; i < ncodes; ++i) {
      const size_t pos = i * bits;
      const uint32_t word = LoadLe32(packed + (pos >> 3));
      max_code = std::max(max_code, (word >> (pos & 7)) & mask);
    }
    if (max_code >= num_tokens) {
      throw std::invalid_argument("OnPair packed code is outside the dictionary");
    }
  }
  if (out == nullptr) throw std::invalid_argument("OnPair output buffer is too small");
}

}  // namespace

namespace {

template <bool kRecord>
size_t DecompressPackedImpl(const StridedDictionary& dict, const uint8_t* packed,
                            size_t packed_size, size_t ncodes, size_t bits, uint8_t* out,
                            size_t out_capacity, uint32_t* before) {
  if ((dict.slots == nullptr && !dict.lens.empty()) ||
      dict.max_token_len > kMaxTokenSize) {
    throw std::invalid_argument("Invalid OnPair strided dictionary");
  }
  // The view has an entry for every code of its own width, so a stream of that width or
  // narrower reads only inside it, and the decode loop checks its codes as it goes.
  // A wider stream, which no trained dictionary writes, is checked before decoding.
  const bool view_covers = bits <= 16 && (size_t{1} << bits) <= dict.lens.size();
  CheckPackedStream(packed, packed_size, ncodes, bits, dict.num_tokens(), out,
                    /*scan_codes=*/!view_covers);
  uint32_t max_code = 0;
  const size_t w = DecompressThroughView<kRecord>(dict, packed, ncodes, bits, out,
                                                  out_capacity, &max_code, before);
  if (ncodes != 0 && max_code >= dict.num_tokens()) {
    throw std::invalid_argument("OnPair packed code is outside the dictionary");
  }
  return w;
}

}  // namespace

size_t DecompressPacked(const StridedDictionary& dict, const uint8_t* packed,
                        size_t packed_size, size_t ncodes, size_t bits, uint8_t* out,
                        size_t out_capacity) {
  return DecompressPackedImpl<false>(dict, packed, packed_size, ncodes, bits, out,
                                     out_capacity, nullptr);
}

size_t DecompressPackedRecording(const StridedDictionary& dict, const uint8_t* packed,
                                 size_t packed_size, size_t ncodes, size_t bits,
                                 uint8_t* out, size_t out_capacity, uint32_t* before) {
  if (before == nullptr && ncodes != 0) {
    throw std::invalid_argument("OnPair code positions must not be null");
  }
  return DecompressPackedImpl<true>(dict, packed, packed_size, ncodes, bits, out,
                                    out_capacity, before);
}

namespace {

template <size_t kCopy>
size_t DecompressRangeFixed(const StridedDictionary& dict, const uint8_t* packed,
                            size_t first_code, size_t ncodes, size_t bits, uint8_t* out) {
  const uint8_t* slots = dict.slots;
  const uint8_t* lens = dict.lens.data();
  const size_t ntokens = dict.num_tokens();
  const uint32_t mask = (uint32_t{1} << bits) - 1;
  size_t bitpos = first_code * bits, w = 0;
  for (size_t i = 0; i < ncodes; ++i) {
    const uint32_t word = LoadLe32(packed + (bitpos >> 3));
    const uint32_t code = (word >> (bitpos & 7)) & mask;
    bitpos += bits;
    if (code >= ntokens) {
      throw std::invalid_argument("OnPair packed code is outside the dictionary");
    }
    std::memcpy(out + w, slots + size_t{code} * StridedDictionary::kStride, kCopy);
    w += lens[code];
  }
  return w;
}

}  // namespace

size_t DecompressPackedRange(const StridedDictionary& dict, const uint8_t* packed,
                             size_t packed_size, size_t first_code, size_t ncodes,
                             size_t bits, uint8_t* out, size_t out_capacity) {
  if ((dict.slots == nullptr && !dict.lens.empty()) ||
      dict.max_token_len > kMaxTokenSize) {
    throw std::invalid_argument("Invalid OnPair strided dictionary");
  }
  ValidatePackedArguments(dict.num_tokens(), bits);
  if (ncodes == 0) return 0;
  if (packed == nullptr || first_code > std::numeric_limits<size_t>::max() - ncodes ||
      packed_size < RequiredPackedSize(first_code + ncodes, bits)) {
    throw std::invalid_argument("OnPair packed input is truncated");
  }
  if (out == nullptr ||
      ncodes > (std::numeric_limits<size_t>::max() - kDecodePadding) / kMaxTokenSize ||
      out_capacity < ncodes * kMaxTokenSize + kDecodePadding) {
    throw std::invalid_argument("OnPair output buffer is too small");
  }
  // The same single-store copy widths as DecompressThroughView, for the same reason.
  const size_t maxlen = dict.max_token_len;
  if (maxlen <= 4)
    return DecompressRangeFixed<4>(dict, packed, first_code, ncodes, bits, out);
  if (maxlen <= 8)
    return DecompressRangeFixed<8>(dict, packed, first_code, ncodes, bits, out);
  return DecompressRangeFixed<kMaxTokenSize>(dict, packed, first_code, ncodes, bits, out);
}

size_t DecompressPacked(const CompactDictionary& dict, const uint8_t* packed,
                        size_t packed_size, size_t ncodes, size_t bits, uint8_t* out,
                        size_t out_capacity) {
  ValidateDictionary(dict);
  StridedDictionary view;
  view.Build(dict);
  return DecompressPacked(view, packed, packed_size, ncodes, bits, out, out_capacity);
}

#undef ONPAIR_DISPATCH_BITS

// --- Choosing a dictionary budget -------------------------------------------

namespace {

/// Bits needed to hold `x`, i.e. index of its highest set bit plus one.
size_t BitsFor(uint64_t x) {
  return x == 0 ? 0 : 64 - static_cast<size_t>(__builtin_clzll(x));
}

}  // namespace

uint8_t CodeWidth(size_t num_tokens) {
  if (num_tokens <= 1) return 1;
  return static_cast<uint8_t>(BitsFor(static_cast<uint64_t>(num_tokens - 1)));
}

uint64_t ChunkStoredBytes(const Column& col) {
  return SerializedDictionaryBytes(col.dict) + EncodedPageBytes(col, 0, col.num_rows());
}

Column CompressAuto(const uint8_t* bytes, size_t bytes_len, const uint32_t* offsets,
                    size_t num_rows, const BudgetSearchOptions& opts,
                    SelectionReport* report) {
  ValidateRows(bytes, bytes_len, offsets, num_rows);
  if (!std::isfinite(opts.base.threshold_fraction) ||
      opts.base.threshold_fraction <= 0.0 || opts.base.threshold_fraction > 1.0) {
    throw std::invalid_argument("OnPair threshold fraction must be in (0, 1]");
  }
  if (opts.budgets.empty()) {
    throw std::invalid_argument("OnPair needs at least one dictionary budget");
  }
  const auto started = std::chrono::steady_clock::now();

  std::vector<BudgetCandidate> cands;
  cands.reserve(opts.budgets.size());
  // Retain dictionaries to recognize candidates that train to the same result.
  // This is much cheaper than retaining every candidate's code stream.
  std::vector<CompactDictionary> dicts;
  size_t distinct = 0;

  for (const uint8_t b : opts.budgets) {
    Config cfg = opts.base;
    cfg.max_dict_bits = b;
    ValidateConfig(cfg);
    TrainResult tr = Train(bytes, offsets, num_rows, cfg, nullptr);

    // Different budgets can train to the same dictionary. Detect equality because
    // the threshold controller may take different paths to the same result.
    // Tokenization is a pure function of the dictionary, so duplicates reuse the
    // first candidate's measurements.
    size_t twin = dicts.size();
    for (size_t i = 0; i < dicts.size(); ++i) {
      if (dicts[i].offsets == tr.dict.offsets && dicts[i].bytes == tr.dict.bytes) {
        twin = i;
        break;
      }
    }

    BudgetCandidate cand;
    cand.budget = b;
    cand.num_tokens = static_cast<uint32_t>(tr.dict.num_tokens());
    cand.code_width = CodeWidth(tr.dict.num_tokens());
    if (twin != dicts.size()) {
      cand.num_tokens = cands[twin].num_tokens;
      cand.code_width = cands[twin].code_width;
      cand.num_codes = cands[twin].num_codes;
      cand.stored_bytes = cands[twin].stored_bytes;
    } else {
      ++distinct;
      Column measured;
      measured.dict = tr.dict;
      EncodeStrings(bytes, offsets, num_rows, tr.lpm, &measured.codes,
                    &measured.row_offsets);
      // Measure the candidate as Compress will store it.
      if (opts.base.prune_unused_tokens)
        measured = PruneUnusedTokens(std::move(measured), opts.base.prune_keeps_literals);
      cand.num_tokens = static_cast<uint32_t>(measured.dict.num_tokens());
      cand.code_width = CodeWidth(measured.dict.num_tokens());
      cand.num_codes = measured.codes.size();
      cand.stored_bytes = ChunkStoredBytes(measured);
    }
    dicts.push_back(std::move(tr.dict));
    cands.push_back(cand);
  }

  size_t chosen = 0;
  for (size_t i = 1; i < cands.size(); ++i) {
    const BudgetCandidate& a = cands[i];
    const BudgetCandidate& c = cands[chosen];
    if (a.stored_bytes < c.stored_bytes ||
        (a.stored_bytes == c.stored_bytes && a.budget < c.budget)) {
      chosen = i;
    }
  }

  Config winner = opts.base;
  winner.max_dict_bits = cands[chosen].budget;
  Column col = Compress(bytes, bytes_len, offsets, num_rows, winner, nullptr);

  if (report != nullptr) {
    report->candidates = std::move(cands);
    report->chosen = chosen;
    report->distinct_dictionaries = distinct;
    report->encode_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  }
  return col;
}

}  // namespace parquet::onpair
