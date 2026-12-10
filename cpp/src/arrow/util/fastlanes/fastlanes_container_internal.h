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

// The FastLanes bit-packing container (Afroozeh and Boncz, VLDB 2023) for one
// block of 1024 32-bit values. The block is 32 rows of 32 lanes, and position
// row * 32 + lane holds the value of that row and lane. A block packed at w bits
// takes w words per lane. The value in row r of lane l starts at bit r * w of
// that lane's bit stream, whose words are packed[j * 32 + l] for j = 0 to w - 1,
// read least significant bit first. A value that runs past the end of a word
// continues in the low bits of the next. The payload is 128 * w bytes. The
// container keeps the order of the values it is given.

#pragma once

#include <cstdint>
#include <cstring>
#include <utility>

#include "arrow/util/macros.h"

namespace arrow::util::fastlanes {

constexpr int kBlockSize = 1024;
constexpr int kLanes = 32;
constexpr int kRows = 32;

static_assert(kLanes * kRows == kBlockSize);

/// \brief The low `bits` bits set, or every bit when `bits` is 32.
constexpr uint32_t LowBits(int bits) { return bits >= 32 ? ~0u : (1u << bits) - 1; }

namespace detail {

// A packed block need not be aligned, so it is addressed as bytes, and its
// words are loaded and stored with memcpy at byte offset 4 * word.

inline uint32_t LoadWord(const uint8_t* packed, int word) {
  uint32_t value;
  std::memcpy(&value, packed + word * sizeof(uint32_t), sizeof(value));
  return value;
}

inline void StoreWord(uint8_t* packed, int word, uint32_t value) {
  std::memcpy(packed + word * sizeof(uint32_t), &value, sizeof(value));
}

/// \brief Call `f` with each of `Ks` as a compile-time constant.
template <typename F, int... Ks>
ARROW_FORCE_INLINE void Unroll(F&& f, std::integer_sequence<int, Ks...>) {
  (f(std::integral_constant<int, Ks>{}), ...);
}

/// \brief Row `kRow` of lane `lane` of a block packed at `kBitWidth` bits.
template <int kBitWidth, int kRow>
ARROW_FORCE_INLINE uint32_t ExtractValue(const uint8_t* ARROW_RESTRICT packed, int lane) {
  constexpr int kWord = kRow * kBitWidth / 32;
  constexpr int kShift = kRow * kBitWidth % 32;
  uint32_t v = LoadWord(packed, kWord * kLanes + lane) >> kShift;
  if constexpr (kShift + kBitWidth > 32) {
    v |= LoadWord(packed, (kWord + 1) * kLanes + lane) << (32 - kShift);
  }
  return v & LowBits(kBitWidth);
}

/// \brief Pack 1024 values, each below 2^kBitWidth, in the order given.
template <int kBitWidth>
void PackBlock(const uint32_t* ARROW_RESTRICT in, uint8_t* ARROW_RESTRICT out) {
  static_assert(kBitWidth >= 1 && kBitWidth <= 32);
  if constexpr (kBitWidth == 32) {
    std::memcpy(out, in, kBlockSize * sizeof(uint32_t));
  } else {
    std::memset(out, 0, kBitWidth * kLanes * sizeof(uint32_t));
    for (int row = 0; row < kRows; ++row) {
      const int start_bit = row * kBitWidth;
      const int word = start_bit / 32;
      const int shift = start_bit % 32;
      const int end_word = (start_bit + kBitWidth - 1) / 32;
      for (int lane = 0; lane < kLanes; ++lane) {
        const int index = word * kLanes + lane;
        StoreWord(out, index,
                  LoadWord(out, index) |
                      ((in[row * kLanes + lane] & LowBits(kBitWidth)) << shift));
      }
      // A value that straddles two words starts partway into the first, so the
      // shift below is never by 32.
      if (end_word != word) {
        for (int lane = 0; lane < kLanes; ++lane) {
          const int index = end_word * kLanes + lane;
          StoreWord(out, index,
                    LoadWord(out, index) |
                        ((in[row * kLanes + lane] & LowBits(kBitWidth)) >> (32 - shift)));
        }
      }
    }
  }
}

/// \brief Unpack a block packed at `kBitWidth` bits to its 1024 values, in the
/// order they were packed. With kHasFrame, `frame` is added in the store.
template <int kBitWidth, bool kHasFrame = false>
void UnpackBlock(const uint8_t* ARROW_RESTRICT packed, uint32_t* ARROW_RESTRICT out,
                 uint32_t frame = 0) {
  static_assert(kBitWidth >= 1 && kBitWidth <= 32);
  for (int row = 0; row < kRows; ++row) {
    const int start_bit = row * kBitWidth;
    const int word = start_bit / 32;
    const int shift = start_bit % 32;
    const int end_word = (start_bit + kBitWidth - 1) / 32;
    // Two loops rather than a test inside one, so that each vectorizes.
    if (end_word == word) {
      for (int lane = 0; lane < kLanes; ++lane) {
        uint32_t v =
            (LoadWord(packed, word * kLanes + lane) >> shift) & LowBits(kBitWidth);
        if constexpr (kHasFrame) v += frame;
        out[row * kLanes + lane] = v;
      }
    } else {
      for (int lane = 0; lane < kLanes; ++lane) {
        uint32_t v = ((LoadWord(packed, word * kLanes + lane) >> shift) |
                      (LoadWord(packed, end_word * kLanes + lane) << (32 - shift))) &
                     LowBits(kBitWidth);
        if constexpr (kHasFrame) v += frame;
        out[row * kLanes + lane] = v;
      }
    }
  }
}

}  // namespace detail

}  // namespace arrow::util::fastlanes
