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

#include "parquet/onpair/onpair_page.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

namespace parquet::onpair {
namespace {

[[noreturn]] void Bad(const char* what) {
  throw std::invalid_argument(std::string("OnPair ") + what);
}

size_t BitsFor(uint64_t x) {
  return x == 0 ? 0 : 64 - static_cast<size_t>(__builtin_clzll(x));
}

// ceil(n * bits / 8), the bytes of n bit-packed values, or a throw if that overflows.
size_t SectionBytes(uint64_t n, size_t bits) {
  if (bits != 0 && n > (std::numeric_limits<uint64_t>::max() - 7) / bits) {
    Bad("section is too large");
  }
  const uint64_t bytes = (n * bits + 7) / 8;
  if (bytes > std::numeric_limits<size_t>::max()) Bad("section is too large");
  return static_cast<size_t>(bytes);
}

size_t VarintBytes(uint64_t v) {
  size_t n = 1;
  for (; v >= 0x80; v >>= 7) ++n;
  return n;
}

void PutVarint(uint64_t v, std::vector<uint8_t>* out) {
  for (; v >= 0x80; v >>= 7) out->push_back(static_cast<uint8_t>(v | 0x80));
  out->push_back(static_cast<uint8_t>(v));
}

// An unsigned LEB128 value of at most 64 bits.
uint64_t GetVarint(const uint8_t* p, size_t size, size_t* pos) {
  uint64_t v = 0;
  for (int shift = 0; shift < 64; shift += 7) {
    if (*pos >= size) Bad("header is truncated");
    const uint8_t b = p[(*pos)++];
    if (shift == 63 && b > 1) Bad("header varint overflows");
    v |= uint64_t{b & 0x7Fu} << shift;
    if ((b & 0x80) == 0) return v;
  }
  Bad("header varint is too long");
}

// Writes values LSB-first, the first value in the low bits of the first byte.
class BitWriter {
 public:
  explicit BitWriter(std::vector<uint8_t>* out) : out_(out) {}
  void Put(uint64_t v, size_t bits) {
    acc_ |= v << used_;
    used_ += bits;
    while (used_ >= 8) {
      out_->push_back(static_cast<uint8_t>(acc_));
      acc_ >>= 8;
      used_ -= 8;
    }
  }
  // Pad the last byte with zero bits, so the next section starts on a byte.
  void Finish() {
    if (used_ != 0) out_->push_back(static_cast<uint8_t>(acc_));
    acc_ = 0;
    used_ = 0;
  }

 private:
  std::vector<uint8_t>* out_;
  uint64_t acc_ = 0;  // fewer than 8 pending bits between calls; Put adds at most 32
  size_t used_ = 0;
};

// The 8 bytes at `p` as a little-endian value, on a host of either byte order.
inline uint64_t LoadLe64(const uint8_t* p) {
  uint64_t w;
  std::memcpy(&w, p, sizeof(w));
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
  w = __builtin_bswap64(w);
#endif
  return w;
}

// Value i of a section of `bits`-bit values, `bits` in 1..32, reading only the
// section's bytes: one 8-byte load where the section has 8 bytes left, and the
// remaining bytes one at a time near its end.
inline uint32_t ReadValue(const uint8_t* p, size_t size, uint64_t i, size_t bits) {
  const uint64_t bitpos = i * bits;
  const uint64_t byte = bitpos >> 3;
  const size_t shift = static_cast<size_t>(bitpos & 7);
  const uint64_t mask = (uint64_t{1} << bits) - 1;
  if (byte <= size && size - byte >= 8) {
    return static_cast<uint32_t>((LoadLe64(p + byte) >> shift) & mask);
  }
  const size_t need = (shift + bits + 7) / 8;
  if (byte > size || size - byte < need) Bad("page section is truncated");
  uint64_t v = 0;
  for (size_t k = 0; k < need; ++k) v |= uint64_t{p[byte + k]} << (8 * k);
  return static_cast<uint32_t>((v >> shift) & mask);
}

// Reads a section's values in order.
class BitReader {
 public:
  BitReader(const uint8_t* p, size_t size, size_t bits)
      : p_(p),
        size_(size),
        bits_(bits),
        mask_((uint64_t{1} << bits) - 1),
        fast_end_(size >= 8 ? uint64_t{size - 8} * 8 : 0),
        has_fast_(size >= 8) {}

  uint32_t Next() {
    uint32_t v;
    if (has_fast_ && bitpos_ <= fast_end_) {
      v = static_cast<uint32_t>((LoadLe64(p_ + (bitpos_ >> 3)) >> (bitpos_ & 7)) & mask_);
    } else {
      v = ReadValue(p_, size_, bitpos_ / bits_, bits_);
    }
    bitpos_ += bits_;
    return v;
  }

 private:
  const uint8_t* p_;
  size_t size_, bits_;
  uint64_t mask_, fast_end_;
  bool has_fast_;
  uint64_t bitpos_ = 0;
};

void CheckDictionary(const CompactDictionary& dict) {
  const size_t n = dict.num_tokens();
  if (dict.offsets.empty() || n > kMaxDictionaryTokens || dict.offsets.front() != 0 ||
      dict.offsets.back() > dict.bytes.size()) {
    Bad("dictionary is invalid");
  }
  for (size_t t = 0; t < n; ++t) {
    if (dict.offsets[t + 1] <= dict.offsets[t] ||
        dict.offsets[t + 1] - dict.offsets[t] > kMaxTokenSize) {
      Bad("dictionary token length is invalid");
    }
  }
}

void CheckRows(const Column& col, size_t first_row, size_t num_rows) {
  if (first_row > col.num_rows() || num_rows > col.num_rows() - first_row) {
    Bad("page rows are outside the column");
  }
  if (num_rows > kMaxPageRows) Bad("page has too many rows");
}

// The widths EncodePage gives the counts and the index of these rows: the bits of the
// largest value, at least 1.
struct LocatorWidths {
  size_t count_bits = 1, index_bits = 1;
  uint64_t index_entries = 0;
};

LocatorWidths WidthsFor(const uint32_t* row_offsets, size_t num_rows) {
  LocatorWidths w;
  uint32_t max_count = 0, max_offset = 0;
  for (size_t i = 0; i < num_rows; ++i) {
    if (row_offsets[i + 1] < row_offsets[i]) Bad("row offsets decrease");
    max_count = std::max(max_count, row_offsets[i + 1] - row_offsets[i]);
    if (i % kRowIndexStride == 0) max_offset = row_offsets[i] - row_offsets[0];
  }
  w.count_bits = std::max<size_t>(1, BitsFor(max_count));
  w.index_bits = std::max<size_t>(1, BitsFor(max_offset));
  w.index_entries = (num_rows + kRowIndexStride - 1) / kRowIndexStride;
  return w;
}

// A page's code stream, split so the decode kernels, which read four bytes from each
// code's first byte, stay inside it. Codes [0, direct) decode from the page itself.
// The rest decode from a copy of the stream's last bytes with four zero bytes after
// them; `direct` is a multiple of 8, so that copy starts on a code boundary that is
// also a byte boundary. The copy is at most bits + 3 bytes long: the codes whose
// four-byte window reaches past the stream, and up to 7 more to reach the multiple
// of 8.
class CodeStream {
 public:
  explicit CodeStream(const PageView& v)
      : codes_(v.codes),
        size_(v.codes_size),
        bits_(v.code_bits),
        num_codes_(v.num_codes),
        direct_(v.direct_codes) {}

  // Decode every code, writing to before[i] the bytes decoded before code i.
  size_t DecodeAllRecording(const StridedDictionary& dict, uint8_t* out, size_t cap,
                            uint32_t* before) const {
    size_t w = 0;
    if (direct_ > 0) {
      w = DecompressPackedRecording(dict, codes_, size_, direct_, bits_, out, cap,
                                    before);
    }
    if (num_codes_ > direct_) {
      Tail t(*this);
      const size_t n = static_cast<size_t>(num_codes_ - direct_);
      uint32_t* rest = before + direct_;
      const size_t w2 = DecompressPackedRecording(dict, t.bytes, t.size, n, bits_,
                                                  out + w, cap - w, rest);
      for (size_t k = 0; k < n; ++k) rest[k] += static_cast<uint32_t>(w);
      w += w2;
    }
    return w;
  }

  size_t DecodeRange(const StridedDictionary& dict, uint64_t first, uint64_t n,
                     uint8_t* out, size_t cap) const {
    size_t w = 0;
    if (first < direct_) {
      const uint64_t k = std::min(n, direct_ - first);
      w = DecompressPackedRange(dict, codes_, size_, first, k, bits_, out, cap);
      first += k;
      n -= k;
    }
    if (n > 0) {
      Tail t(*this);
      w += DecompressPackedRange(dict, t.bytes, t.size, first - direct_, n, bits_,
                                 out + w, cap - w);
    }
    return w;
  }

 private:
  struct Tail {
    explicit Tail(const CodeStream& s) {
      const size_t from = static_cast<size_t>(s.direct_ * s.bits_ / 8);
      const size_t n = s.size_ - from;
      if (n + 4 > sizeof(bytes)) Bad("page code stream tail is too long");
      std::memcpy(bytes, s.codes_ + from, n);
      std::memset(bytes + n, 0, 4);
      size = n + 4;
    }
    uint8_t bytes[32];
    size_t size;
  };

  const uint8_t* codes_;
  size_t size_, bits_;
  uint64_t num_codes_, direct_;
};

// The number of codes up to the end of each value, checking that the counts add up
// to the code count and that every row index entry matches them.
// Not zero-filled: every entry is written before it is read.
std::unique_ptr<uint32_t[]> CheckCountsAndIndex(const PageView& v) {
  std::unique_ptr<uint32_t[]> ends(new uint32_t[v.num_rows]);
  BitReader reader(v.counts, v.counts_size, v.count_bits);
  uint64_t code = 0;
  for (uint64_t r = 0; r < v.num_rows; ++r) {
    if (r % kRowIndexStride == 0 &&
        ReadValue(v.index, v.index_size, r / kRowIndexStride, v.index_bits) != code) {
      Bad("page row index does not match its code counts");
    }
    const uint32_t count = reader.Next();
    if (count > v.num_codes - code) Bad("page code counts exceed its code count");
    code += count;
    ends[r] = static_cast<uint32_t>(code);
  }
  if (code != v.num_codes) Bad("page code counts do not add up to its code count");
  return ends;
}

}  // namespace

size_t SerializedDictionaryBytes(const CompactDictionary& dict) {
  CheckDictionary(dict);
  const size_t n = dict.num_tokens();
  return 1 + VarintBytes(n) + SectionBytes(n, 4) + dict.logical_bytes();
}

std::vector<uint8_t> SerializeDictionary(const CompactDictionary& dict) {
  CheckDictionary(dict);
  const size_t n = dict.num_tokens();
  std::vector<uint8_t> out;
  out.reserve(SerializedDictionaryBytes(dict));
  out.push_back(kFormatVersion);
  PutVarint(n, &out);
  BitWriter lengths(&out);
  for (size_t t = 0; t < n; ++t)
    lengths.Put(dict.offsets[t + 1] - dict.offsets[t] - 1, 4);
  lengths.Finish();
  out.insert(out.end(), dict.bytes.begin(), dict.bytes.begin() + dict.logical_bytes());
  return out;
}

CompactDictionary ParseDictionary(const uint8_t* data, size_t size) {
  if (data == nullptr || size < 2) Bad("dictionary page is truncated");
  // A column whose values are all empty has no tokens: its dictionary is 2 bytes.
  if (data[0] != kFormatVersion) Bad("dictionary page version is not supported");
  size_t pos = 1;
  const uint64_t n = GetVarint(data, size, &pos);
  if (n > kMaxDictionaryTokens) Bad("dictionary token count is invalid");
  const size_t lengths_size = SectionBytes(n, 4);
  if (size - pos < lengths_size) Bad("dictionary page is truncated");
  CompactDictionary dict;
  dict.offsets.resize(n + 1);
  dict.offsets[0] = 0;
  BitReader lengths(data + pos, lengths_size, 4);
  for (uint64_t t = 0; t < n; ++t)
    dict.offsets[t + 1] = dict.offsets[t] + lengths.Next() + 1;
  pos += lengths_size;
  if (size - pos != dict.offsets[n])
    Bad("dictionary page size does not match its tokens");
  dict.bytes.assign(data + pos, data + size);
  dict.bytes.resize(dict.bytes.size() + kMaxTokenSize, 0);
  dict.RecomputeMaxTokenLen();
  return dict;
}

size_t RowLocatorBytes(const uint32_t* row_offsets, size_t num_rows) {
  const LocatorWidths w = WidthsFor(row_offsets, num_rows);
  return SectionBytes(num_rows, w.count_bits) +
         SectionBytes(w.index_entries, w.index_bits);
}

size_t EncodedPageBytes(const Column& col, size_t first_row, size_t num_rows) {
  CheckRows(col, first_row, num_rows);
  const uint32_t* ro = col.row_offsets.data() + first_row;
  const uint64_t num_codes = ro[num_rows] - ro[0];
  uint64_t decoded = 0;
  for (uint64_t c = ro[0]; c < ro[num_rows]; ++c)
    decoded += col.dict.token_len(col.codes[c]);
  return 3 + VarintBytes(num_rows) + VarintBytes(num_codes) + VarintBytes(decoded) +
         RowLocatorBytes(ro, num_rows) +
         SectionBytes(num_codes, CodeWidth(col.dict.num_tokens()));
}

std::vector<uint8_t> EncodePage(const Column& col, size_t first_row, size_t num_rows) {
  CheckRows(col, first_row, num_rows);
  const uint32_t* ro = col.row_offsets.data() + first_row;
  if (ro[num_rows] > col.codes.size()) Bad("row offsets are outside the code stream");
  return EncodePage(col.dict, col.codes.data(), ro, num_rows);
}

std::vector<uint8_t> EncodePage(const CompactDictionary& dict, const uint16_t* codes,
                                const uint32_t* row_offsets, size_t num_rows) {
  CheckDictionary(dict);
  if (num_rows > kMaxPageRows) Bad("page has too many rows");
  const uint32_t* ro = row_offsets;
  const LocatorWidths w = WidthsFor(ro, num_rows);
  const size_t ntok = dict.num_tokens();
  const size_t code_bits = CodeWidth(ntok);
  uint64_t decoded = 0;
  for (uint32_t c = ro[0]; c < ro[num_rows]; ++c) {
    if (codes[c] >= ntok) Bad("code is outside the dictionary");
    decoded += dict.token_len(codes[c]);
  }
  if (decoded > kMaxPageDecodedBytes) Bad("page decodes to too many bytes");
  const uint64_t num_codes = ro[num_rows] - ro[0];

  std::vector<uint8_t> out;
  out.push_back(kFormatVersion);
  out.push_back(static_cast<uint8_t>(w.count_bits));
  out.push_back(static_cast<uint8_t>(w.index_bits));
  PutVarint(num_rows, &out);
  PutVarint(num_codes, &out);
  PutVarint(decoded, &out);
  BitWriter bits(&out);
  for (size_t i = 0; i < num_rows; ++i) bits.Put(ro[i + 1] - ro[i], w.count_bits);
  bits.Finish();
  for (size_t i = 0; i < num_rows; i += kRowIndexStride)
    bits.Put(ro[i] - ro[0], w.index_bits);
  bits.Finish();
  for (uint32_t c = ro[0]; c < ro[num_rows]; ++c) bits.Put(codes[c], code_bits);
  bits.Finish();
  return out;
}

PageView ParsePage(const uint8_t* page, size_t page_size, size_t num_tokens) {
  if (num_tokens > kMaxDictionaryTokens) Bad("dictionary is invalid");
  if (page == nullptr || page_size < 6) Bad("page is truncated");
  if (page[0] != kFormatVersion) Bad("page version is not supported");
  PageView v;
  v.code_bits = CodeWidth(num_tokens);
  v.count_bits = page[1];
  v.index_bits = page[2];
  if (v.count_bits < 1 || v.count_bits > 32 || v.index_bits < 1 || v.index_bits > 32) {
    Bad("page bit width is invalid");
  }
  size_t pos = 3;
  v.num_rows = GetVarint(page, page_size, &pos);
  v.num_codes = GetVarint(page, page_size, &pos);
  v.decoded_bytes = GetVarint(page, page_size, &pos);
  if (v.num_rows > kMaxPageRows) Bad("page has too many rows");
  if (v.decoded_bytes > kMaxPageDecodedBytes) Bad("page decodes to too many bytes");
  // Every token is 1 to kMaxTokenSize bytes, which also bounds the code count.
  if (v.decoded_bytes < v.num_codes || v.decoded_bytes > v.num_codes * kMaxTokenSize) {
    Bad("page code count does not match its decoded size");
  }
  if (num_tokens == 0 && v.num_codes != 0)
    Bad("page has codes but its dictionary is empty");
  v.counts_size = SectionBytes(v.num_rows, v.count_bits);
  v.index_size =
      SectionBytes((v.num_rows + kRowIndexStride - 1) / kRowIndexStride, v.index_bits);
  v.codes_size = SectionBytes(v.num_codes, v.code_bits);
  const size_t left = page_size - pos;
  if (v.counts_size > left || v.index_size > left - v.counts_size ||
      v.codes_size != left - v.counts_size - v.index_size) {
    Bad("page size does not match its sections");
  }
  v.counts = page + pos;
  v.index = v.counts + v.counts_size;
  v.codes = v.index + v.index_size;
  if (v.codes_size >= 4) {
    // The kernels need (m - 1) * bits / 8 + 4 bytes for m codes; see CodeStream.
    const uint64_t fit = (8 * uint64_t{v.codes_size - 4} + 7) / v.code_bits + 1;
    v.direct_codes = std::min<uint64_t>(v.num_codes, fit) / 8 * 8;
  }
  return v;
}

size_t DecodePage(const StridedDictionary& dict, const uint8_t* page, size_t page_size,
                  uint8_t* out, size_t out_capacity, int32_t* offsets) {
  const PageView v = ParsePage(page, page_size, dict.num_tokens());
  if (out == nullptr || out_capacity < v.decoded_bytes + kDecodePadding) {
    Bad("output buffer is too small for the page");
  }
  if (offsets == nullptr) Bad("page offsets are null");

  // Counts and index are checked before any byte is written. The decode then checks
  // every code against the dictionary and the output bound as it goes, and records
  // where each code's bytes start, which gives each value's offset at its first code.
  const std::unique_ptr<uint32_t[]> ends = CheckCountsAndIndex(v);
  std::unique_ptr<uint32_t[]> before(new uint32_t[v.num_codes + 1]);
  const size_t w =
      CodeStream(v).DecodeAllRecording(dict, out, out_capacity, before.get());
  if (w != v.decoded_bytes) Bad("page tokens do not add up to its decoded size");
  // decoded_bytes is below 2^31, so no position was truncated.
  before[v.num_codes] = static_cast<uint32_t>(w);
  offsets[0] = 0;
  for (uint64_t r = 0; r < v.num_rows; ++r)
    offsets[r + 1] = static_cast<int32_t>(before[ends[r]]);
  return w;
}

void CheckRowLocator(PageView* v) {
  BitReader counts(v->counts, v->counts_size, v->count_bits);
  uint64_t code = 0;
  for (uint64_t r = 0; r < v->num_rows; ++r) {
    if (r % kRowIndexStride == 0 &&
        ReadValue(v->index, v->index_size, r / kRowIndexStride, v->index_bits) != code) {
      Bad("page row index does not match its code counts");
    }
    const uint32_t count = counts.Next();
    if (count > v->num_codes - code) Bad("page code counts exceed its code count");
    code += count;
  }
  if (code != v->num_codes) Bad("page code counts do not add up to its code count");
  v->row_locator_checked = true;
}

size_t DecodeRow(const StridedDictionary& dict, const uint8_t* page, size_t page_size,
                 size_t row, uint8_t* out, size_t out_capacity) {
  PageView v = ParsePage(page, page_size, dict.num_tokens());
  CheckRowLocator(&v);
  return DecodeRow(dict, v, row, out, out_capacity);
}

size_t DecodeRow(const StridedDictionary& dict, const PageView& v, size_t row,
                 uint8_t* out, size_t out_capacity) {
  if (!v.row_locator_checked) Bad("page row locator was not checked");
  if (v.code_bits != CodeWidth(dict.num_tokens()))
    Bad("dictionary does not match the page");
  if (row >= v.num_rows) Bad("page row is out of range");
  const uint64_t block = row / kRowIndexStride;
  uint64_t first = ReadValue(v.index, v.index_size, block, v.index_bits);
  // The counts from the row's index entry up to the row itself, at most 63, with one
  // 8-byte load each while the section has 8 bytes left at the last of them.
  const uint64_t begin = block * kRowIndexStride;
  const uint64_t last_byte = (row * v.count_bits) >> 3;
  if (v.counts_size >= 8 && last_byte <= v.counts_size - 8) {
    const uint64_t mask = (uint64_t{1} << v.count_bits) - 1;
    for (uint64_t bit = begin * v.count_bits; bit < row * v.count_bits;
         bit += v.count_bits) {
      first += (LoadLe64(v.counts + (bit >> 3)) >> (bit & 7)) & mask;
    }
  } else {
    for (uint64_t k = begin; k < row; ++k) {
      first += ReadValue(v.counts, v.counts_size, k, v.count_bits);
    }
  }
  const uint64_t n = ReadValue(v.counts, v.counts_size, row, v.count_bits);
  if (first > v.num_codes || n > v.num_codes - first) Bad("page row overruns its codes");
  if (out == nullptr || out_capacity < n * kMaxTokenSize + kDecodePadding) {
    Bad("output buffer is too small for the row");
  }
  return CodeStream(v).DecodeRange(dict, first, n, out, out_capacity);
}

}  // namespace parquet::onpair
