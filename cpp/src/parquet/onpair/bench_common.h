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

// Pieces shared by the standalone string-encoding benchmarks: the packed corpus
// representation, the size-accounting helpers, and the timing conventions.
//
// Every codec a benchmark compares has to be charged the same way for a ratio
// to mean anything, so the accounting lives here and nowhere else.

#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

// zstd: declare the small, ABI-stable subset we use so the standalone build
// needs only the installed libzstd (no dev header). Link libzstd.so directly.
extern "C" {
size_t ZSTD_compress(void* dst, size_t dstCapacity, const void* src, size_t srcSize,
                     int level);
size_t ZSTD_decompress(void* dst, size_t dstCapacity, const void* src,
                       size_t compressedSize);
size_t ZSTD_compressBound(size_t srcSize);
unsigned ZSTD_isError(size_t code);
// lz4 (fast block compressor) - ABI-stable subset; link the installed liblz4.
int LZ4_compressBound(int inputSize);
int LZ4_compress_default(const char* src, char* dst, int srcSize, int dstCapacity);
int LZ4_decompress_safe(const char* src, char* dst, int compressedSize, int dstCapacity);
}

namespace bench {

using Clock = std::chrono::steady_clock;

constexpr int kEncodeIters = 3;
constexpr int kDecodeIters = 10;

inline double Mib(size_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); }

inline double Median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// Bits to store a value in [0, x]  (x==0 -> 0 bits).
inline size_t BitWidth(uint64_t x) {
  return x == 0 ? 0 : 64 - static_cast<size_t>(__builtin_clzll(x));
}
// Bits to index `count` distinct symbols [0, count)  (== ceil(log2 count), >=1).
inline size_t IndexBits(size_t count) {
  return count <= 1
             ? 1
             : (64 -
                static_cast<size_t>(__builtin_clzll(static_cast<uint64_t>(count - 1))));
}
inline size_t BitPackedBytes(size_t n, size_t bits) { return (n * bits + 7) / 8; }

// A packed corpus: concatenated bytes + (n+1) u32 offsets.
struct Corpus {
  std::string name;
  std::vector<uint8_t> bytes;
  std::vector<uint32_t> offsets;
  size_t n_rows() const { return offsets.size() - 1; }
  size_t raw_bytes() const { return bytes.size(); }
  size_t max_row_len() const {
    size_t m = 0;
    for (size_t i = 0; i < n_rows(); ++i)
      m = std::max<size_t>(m, offsets[i + 1] - offsets[i]);
    return m;
  }
  // Realistic per-row row-length side array (delta offsets), bit-packed at the
  // width of the longest row. Charged to every value-preserving codec (FSST,
  // zstd, lz4, OnPair) so the row boundaries are accounted the way a real
  // columnar format stores them - not as raw (n+1) u32.
  //
  // This is not charged to Parquet's byte-array encodings: PLAIN and the DELTA_*
  // family embed their lengths in the encoded payload, so adding this on top
  // would count row boundaries twice.
  size_t len_array_bytes() const {
    return BitPackedBytes(n_rows(), std::max<size_t>(1, BitWidth(max_row_len())));
  }
};

// Read a corpus into packed form. A .txt file holds one row per line. A .bin file holds
// binary rows, which may contain newlines: each is a little-endian u32 length followed by
// that many bytes.
inline Corpus ReadCorpus(const std::filesystem::path& path) {
  Corpus c;
  c.name = path.stem().string();
  std::ifstream in(path, std::ios::binary);
  c.offsets.push_back(0);
  if (path.extension() == ".bin") {
    uint8_t len_bytes[4];
    while (in.read(reinterpret_cast<char*>(len_bytes), 4)) {
      const uint32_t len = static_cast<uint32_t>(len_bytes[0]) |
                           static_cast<uint32_t>(len_bytes[1]) << 8 |
                           static_cast<uint32_t>(len_bytes[2]) << 16 |
                           static_cast<uint32_t>(len_bytes[3]) << 24;
      const size_t at = c.bytes.size();
      c.bytes.resize(at + len);
      if (len != 0 && !in.read(reinterpret_cast<char*>(c.bytes.data() + at), len)) {
        std::fprintf(stderr, "%s: truncated row\n", path.string().c_str());
        std::abort();
      }
      c.offsets.push_back(static_cast<uint32_t>(c.bytes.size()));
    }
    return c;
  }
  std::string line;
  while (std::getline(in, line)) {
    c.bytes.insert(c.bytes.end(), line.begin(), line.end());
    c.offsets.push_back(static_cast<uint32_t>(c.bytes.size()));
  }
  return c;
}

struct Measured {
  std::string label;
  size_t compressed_bytes = 0;
  double encode_mibs = 0;
  double decode_mibs = 0;
};

// TPC-H columns train with a 0.2 sample fraction; the URL corpus with 0.5
// (matching the Rust harness).
inline double ThresholdFor(const std::string& name) {
  return name.rfind("tpch_", 0) == 0 ? 0.2 : 0.5;
}

// Collect the .txt and .bin corpora in `dir`, sorted, so both binaries iterate the same
// set in the same order.
inline std::vector<std::filesystem::path> CorpusFiles(const std::string& dir) {
  std::vector<std::filesystem::path> files;
  for (const auto& e : std::filesystem::directory_iterator(dir)) {
    if (e.path().extension() == ".txt" || e.path().extension() == ".bin") {
      files.push_back(e.path());
    }
  }
  std::sort(files.begin(), files.end());
  return files;
}

// Resolve the corpus directory: argv[1], then $ONPAIR_BENCH_DIR, then the
// generator's default output path.
inline std::string CorpusDir(int argc, char** argv) {
  if (argc > 1) return argv[1];
  if (const char* env = std::getenv("ONPAIR_BENCH_DIR")) return env;
  return "bench-fsst-onpair/corpora";
}

// The generic (page-level) codec layered over an encoding's payload.

enum class Generic { kNone, kZstd1, kLz4 };

inline const char* GenericSuffix(Generic g) {
  switch (g) {
    case Generic::kNone:
      return "";
    case Generic::kZstd1:
      return "+zstd(1)";
    default:
      return "+lz4";
  }
}

inline std::vector<uint8_t> GenericCompress(const uint8_t* src, size_t n, Generic g) {
  if (g == Generic::kNone) return std::vector<uint8_t>(src, src + n);
  std::vector<uint8_t> out;
  if (g == Generic::kZstd1) {
    out.resize(ZSTD_compressBound(n));
    size_t c = ZSTD_compress(out.data(), out.size(), src, n, 1);
    if (ZSTD_isError(c)) {
      std::fprintf(stderr, "zstd compress error\n");
      std::abort();
    }
    out.resize(c);
  } else {
    out.resize(static_cast<size_t>(LZ4_compressBound(static_cast<int>(n))));
    int c = LZ4_compress_default(reinterpret_cast<const char*>(src),
                                 reinterpret_cast<char*>(out.data()), static_cast<int>(n),
                                 static_cast<int>(out.size()));
    if (c <= 0) {
      std::fprintf(stderr, "lz4 compress error\n");
      std::abort();
    }
    out.resize(static_cast<size_t>(c));
  }
  return out;
}

// `raw_size` is the payload's uncompressed length, which a real page header
// carries, so knowing it here is not cheating.
inline void GenericDecompress(const uint8_t* src, size_t csize, uint8_t* dst,
                              size_t raw_size, Generic g) {
  if (g == Generic::kNone) {
    std::memcpy(dst, src, csize);
    return;
  }
  if (g == Generic::kZstd1) {
    size_t w = ZSTD_decompress(dst, raw_size, src, csize);
    if (ZSTD_isError(w) || w != raw_size) {
      std::fprintf(stderr, "zstd decompress error\n");
      std::abort();
    }
    return;
  }
  int w = LZ4_decompress_safe(reinterpret_cast<const char*>(src),
                              reinterpret_cast<char*>(dst), static_cast<int>(csize),
                              static_cast<int>(raw_size));
  if (w != static_cast<int>(raw_size)) {
    std::fprintf(stderr, "lz4 decompress error\n");
    std::abort();
  }
}

}  // namespace bench
