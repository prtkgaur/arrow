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

// The decode kernels for one block of an FL_ORDER delta vector.
// PrefixSumAndUntranspose runs each lane's running sum from its base down the
// chain rows, over a block the container has already unpacked, and writes the
// result in file order. FusedDecode does the unpack, the frame, the sums and the
// store in one pass, so the grid is never written. The decoder uses it for
// every vector whose exception positions increase, and afterwards corrects the
// rest of each exception's run by the exception's difference. A vector whose
// positions do not increase is patched in the grid and summed by
// PrefixSumAndUntranspose.
//
// With an xsimd Arch each kernel keeps the sums of a group of lanes in registers
// and transposes each finished tile of steps before storing it to the lanes'
// runs, so the grid is read once.

#pragma once

#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>

#include <xsimd/xsimd.hpp>

#include "arrow/util/fastlanes/fastlanes_container_internal.h"
#include "arrow/util/fastlanes/fastlanes_order_internal.h"
#include "arrow/util/macros.h"

namespace arrow::util::fastlanes::detail {

/// \brief Running sums down every lane, in place: `grid` holds the differences
/// in FL_ORDER on entry and the values in FL_ORDER on return.
inline void PrefixSumInPlace(uint32_t* ARROW_RESTRICT grid,
                             const uint32_t* ARROW_RESTRICT bases) {
  uint32_t acc[kLanes];
  std::memcpy(acc, bases, sizeof(acc));
  for (int step = 0; step < kRows; ++step) {
    uint32_t* row = grid + ChainRow(step) * kLanes;
    for (int lane = 0; lane < kLanes; ++lane) row[lane] = acc[lane] += row[lane];
  }
}

/// \brief Transpose a square tile of registers in place, so that register j
/// then holds element j of every register it started with. Each pass interleaves
/// register j with register j + N / 2, and log2(N) passes make the transpose.
///
/// xsimd::transpose is not used: in xsimd 14.2.0 it leaves 32-bit tiles
/// unchanged on SSE4.2 and AVX2.
template <typename Arch, int kPass = 1>
ARROW_FORCE_INLINE void TransposeSquare(Batch<Arch>* tile) {
  constexpr int kN = static_cast<int>(Batch<Arch>::size);
  if constexpr (kPass < kN) {
    Batch<Arch> next[kN];
    Unroll(
        [&](auto j_constant) ARROW_FASTLANES_FORCE_INLINE_LAMBDA {
          constexpr int j = decltype(j_constant)::value;
          next[2 * j] = xsimd::zip_lo(tile[j], tile[j + kN / 2]);
          next[2 * j + 1] = xsimd::zip_hi(tile[j], tile[j + kN / 2]);
        },
        std::make_integer_sequence<int, kN / 2>{});
    TransposeSquare<Arch, 2 * kPass>(next);
    Unroll(
        [&](auto j_constant)
            ARROW_FASTLANES_FORCE_INLINE_LAMBDA { tile[j_constant] = next[j_constant]; },
        std::make_integer_sequence<int, kN>{});
  }
}

/// \brief Store a tile: `sums[i]` holds step `step + i` of the register of lanes
/// from `lane`. Transposed, register j holds those steps of lane `lane + j`,
/// whose run starts 64 values after lane `lane + j - 1`'s.
template <typename Arch>
ARROW_FORCE_INLINE void StoreTile(Batch<Arch>* sums, uint32_t* out, int lane, int step) {
  constexpr int kN = static_cast<int>(Batch<Arch>::size);
  static_assert(kN <= 16, "a register's lanes must share one group of 16");
  TransposeSquare<Arch>(sums);
  uint32_t* run = out + RunStart(lane) + step;
  Unroll(
      [&](auto j_constant) ARROW_FASTLANES_FORCE_INLINE_LAMBDA {
        StoreBatch<Arch>(sums[j_constant], run + 64 * j_constant);
      },
      std::make_integer_sequence<int, kN>{});
}

/// \brief Running sums down every lane of an unpacked block, written to `out` in
/// file order. The plain form clobbers `grid`; the vector form reads it once.
template <typename Arch = void>
void PrefixSumAndUntranspose(uint32_t* ARROW_RESTRICT grid,
                             const uint32_t* ARROW_RESTRICT bases,
                             uint32_t* ARROW_RESTRICT out) {
  if constexpr (std::is_void_v<Arch>) {
    PrefixSumInPlace(grid, bases);
    Untranspose(grid, out);
  } else {
    using BatchType = Batch<Arch>;
    constexpr int kN = static_cast<int>(BatchType::size);
    for (int lane = 0; lane < kLanes; lane += kN) {
      BatchType acc = LoadBatch<Arch>(bases + lane);
      for (int step = 0; step < kRows; step += kN) {
        BatchType sums[kN];
        Unroll(
            [&](auto i) ARROW_FASTLANES_FORCE_INLINE_LAMBDA {
              acc += LoadBatch<Arch>(grid + ChainRow(step + i) * kLanes + lane);
              sums[i] = acc;
            },
            std::make_integer_sequence<int, kN>{});
        StoreTile<Arch>(sums, out, lane, step);
      }
    }
  }
}

/// \brief Unpack a block packed at `kBitWidth` bits, add `frame` to every
/// residual, take the running sums and store them to `out` in file order, in
/// one pass.
template <int kBitWidth, typename Arch = void>
void FusedDecode(const uint8_t* ARROW_RESTRICT packed, uint32_t frame,
                 const uint32_t* ARROW_RESTRICT bases, uint32_t* ARROW_RESTRICT out) {
  if constexpr (std::is_void_v<Arch>) {
    // Four lanes at a time, so that four sums are in flight.
    constexpr int kGroup = 4;
    for (int first = 0; first < kLanes; first += kGroup) {
      uint32_t acc[kGroup];
      std::memcpy(acc, bases + first, sizeof(acc));
      Unroll(
          [&](auto step_constant) ARROW_FASTLANES_FORCE_INLINE_LAMBDA {
            constexpr int kStep = decltype(step_constant)::value;
            for (int j = 0; j < kGroup; ++j) {
              acc[j] +=
                  ExtractValue<kBitWidth, ChainRow(kStep)>(packed, first + j) + frame;
              out[RunStart(first + j) + kStep] = acc[j];
            }
          },
          std::make_integer_sequence<int, kRows>{});
    }
  } else {
    using BatchType = Batch<Arch>;
    constexpr int kN = static_cast<int>(BatchType::size);
    // With 16-byte registers two lane groups advance together, so that two sum
    // chains are in flight. Wider registers fill the register file with one.
    constexpr int kGroups = sizeof(typename BatchType::register_type) == 16 ? 2 : 1;
    const BatchType frames(frame);
    for (int first = 0; first < kLanes; first += kN * kGroups) {
      BatchType acc[kGroups];
      Unroll(
          [&](auto g) ARROW_FASTLANES_FORCE_INLINE_LAMBDA {
            acc[g] = LoadBatch<Arch>(bases + first + kN * g);
          },
          std::make_integer_sequence<int, kGroups>{});
      Unroll(
          [&](auto tile_constant) ARROW_FASTLANES_FORCE_INLINE_LAMBDA {
            constexpr int kStep = decltype(tile_constant)::value * kN;
            BatchType sums[kGroups][kN];
            Unroll(
                [&](auto i_constant) ARROW_FASTLANES_FORCE_INLINE_LAMBDA {
                  constexpr int i = decltype(i_constant)::value;
                  constexpr int kRow = ChainRow(kStep + i);
                  Unroll(
                      [&](auto g) ARROW_FASTLANES_FORCE_INLINE_LAMBDA {
                        acc[g] +=
                            ExtractRow<kBitWidth, kRow, Arch>(packed, first + kN * g) +
                            frames;
                        sums[g][i] = acc[g];
                      },
                      std::make_integer_sequence<int, kGroups>{});
                },
                std::make_integer_sequence<int, kN>{});
            Unroll(
                [&](auto g) ARROW_FASTLANES_FORCE_INLINE_LAMBDA {
                  StoreTile<Arch>(sums[g], out, first + kN * g, kStep);
                },
                std::make_integer_sequence<int, kGroups>{});
          },
          std::make_integer_sequence<int, kRows / kN>{});
    }
  }
}

}  // namespace arrow::util::fastlanes::detail
