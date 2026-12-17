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
//
// Arch selects the unpack's vector form (an xsimd architecture) or its plain
// loop (void). It also gives each target's instantiation its own symbol, so the
// linker cannot merge copies compiled with different flags.

#pragma once

#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>

#include <xsimd/xsimd.hpp>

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
// words are loaded and stored with memcpy at byte offset 4 * word. In the
// vector forms memcpy also replaces xsimd's load_unaligned, which GCC does not
// move past a store, so a word shared by several rows would be loaded per row.

inline uint32_t LoadWord(const uint8_t* packed, int word) {
  uint32_t value;
  std::memcpy(&value, packed + word * sizeof(uint32_t), sizeof(value));
  return value;
}

inline void StoreWord(uint8_t* packed, int word, uint32_t value) {
  std::memcpy(packed + word * sizeof(uint32_t), &value, sizeof(value));
}

template <typename Arch>
using Batch = xsimd::batch<uint32_t, Arch>;

template <typename Arch>
ARROW_FORCE_INLINE Batch<Arch> LoadBatch(const uint8_t* address) {
  typename Batch<Arch>::register_type value;
  std::memcpy(&value, address, sizeof(value));
  return Batch<Arch>(value);
}

template <typename Arch>
ARROW_FORCE_INLINE Batch<Arch> LoadBatch(const uint32_t* address) {
  return LoadBatch<Arch>(reinterpret_cast<const uint8_t*>(address));
}

template <typename Arch>
ARROW_FORCE_INLINE void StoreBatch(const Batch<Arch>& v, uint32_t* address) {
  const typename Batch<Arch>::register_type value = v;
  std::memcpy(address, &value, sizeof(value));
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

/// \brief Row `kRow` of a register of lanes from `lane`, as ExtractValue.
template <int kBitWidth, int kRow, typename Arch>
ARROW_FORCE_INLINE Batch<Arch> ExtractRow(const uint8_t* ARROW_RESTRICT packed,
                                          int lane) {
  constexpr int kWord = kRow * kBitWidth / 32;
  constexpr int kShift = kRow * kBitWidth % 32;
  auto v = LoadBatch<Arch>(packed + (kWord * kLanes + lane) * sizeof(uint32_t));
  if constexpr (kShift != 0) v = xsimd::bitwise_rshift<kShift>(v);
  if constexpr (kShift + kBitWidth > 32) {
    v |= xsimd::bitwise_lshift<32 - kShift>(
        LoadBatch<Arch>(packed + ((kWord + 1) * kLanes + lane) * sizeof(uint32_t)));
  }
  if constexpr (kBitWidth < 32) v &= Batch<Arch>(LowBits(kBitWidth));
  return v;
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
template <int kBitWidth, bool kHasFrame = false, typename Arch = void>
void UnpackBlock(const uint8_t* ARROW_RESTRICT packed, uint32_t* ARROW_RESTRICT out,
                 uint32_t frame = 0) {
  static_assert(kBitWidth >= 1 && kBitWidth <= 32);
  if constexpr (std::is_void_v<Arch>) {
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
  } else {
    using BatchType = Batch<Arch>;
    constexpr int kN = static_cast<int>(BatchType::size);
    const BatchType frames(frame);
    Unroll(
        [&](auto row_constant) ARROW_FORCE_INLINE_LAMBDA {
          constexpr int kRow = decltype(row_constant)::value;
          Unroll(
              [&](auto group_constant) ARROW_FORCE_INLINE_LAMBDA {
                constexpr int kLane = decltype(group_constant)::value * kN;
                auto v = ExtractRow<kBitWidth, kRow, Arch>(packed, kLane);
                if constexpr (kHasFrame) v += frames;
                StoreBatch<Arch>(v, out + kRow * kLanes + kLane);
              },
              std::make_integer_sequence<int, kLanes / kN>{});
        },
        std::make_integer_sequence<int, kRows>{});
  }
}

}  // namespace detail

/// \brief The value at position `position` of a block packed at `bit_width` bits,
/// for a width from 1 to 32.
inline uint32_t ValueAt(const uint8_t* packed, int bit_width, int position) {
  const int lane = position % kLanes;
  const int start_bit = position / kLanes * bit_width;
  const int word = start_bit / 32;
  const int shift = start_bit % 32;
  uint64_t v = detail::LoadWord(packed, word * kLanes + lane) >> shift;
  if (shift + bit_width > 32) {
    v |= static_cast<uint64_t>(detail::LoadWord(packed, (word + 1) * kLanes + lane))
         << (32 - shift);
  }
  return static_cast<uint32_t>(v) & LowBits(bit_width);
}

}  // namespace arrow::util::fastlanes
