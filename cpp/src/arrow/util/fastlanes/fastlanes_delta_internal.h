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

template <typename Arch>
ARROW_FORCE_INLINE void Interleave8(const Batch<Arch>* src, Batch<Arch>* dst) {
  dst[0] = xsimd::zip_lo(src[0], src[4]);
  dst[1] = xsimd::zip_hi(src[0], src[4]);
  dst[2] = xsimd::zip_lo(src[1], src[5]);
  dst[3] = xsimd::zip_hi(src[1], src[5]);
  dst[4] = xsimd::zip_lo(src[2], src[6]);
  dst[5] = xsimd::zip_hi(src[2], src[6]);
  dst[6] = xsimd::zip_lo(src[3], src[7]);
  dst[7] = xsimd::zip_hi(src[3], src[7]);
}

/// \brief Transpose a square N x N tile of SIMD registers in place, so that
/// register j holds element j of every input register. Each pass interleaves
/// register j with register j + N / 2; log2(N) passes complete the transpose.
///
/// Written explicitly for 128-bit (N = 4) and 256-bit (N = 8) registers so the
/// compiler keeps the entire tile in vector registers with no stack spills.
/// xsimd::transpose is not used: in xsimd 14.2.0 it leaves 32-bit tiles
/// unchanged on SSE4.2 and AVX2.
template <typename Arch>
ARROW_FORCE_INLINE void TransposeSquare(Batch<Arch>* tile) {
  constexpr int kN = static_cast<int>(Batch<Arch>::size);
  static_assert(kN == 4 || kN == 8, "FastLanes expects 4- or 8-lane 32-bit SIMD");
  if constexpr (kN == 4) {
    const Batch<Arch> t0 = xsimd::zip_lo(tile[0], tile[2]);
    const Batch<Arch> t1 = xsimd::zip_hi(tile[0], tile[2]);
    const Batch<Arch> t2 = xsimd::zip_lo(tile[1], tile[3]);
    const Batch<Arch> t3 = xsimd::zip_hi(tile[1], tile[3]);
    tile[0] = xsimd::zip_lo(t0, t2);
    tile[1] = xsimd::zip_hi(t0, t2);
    tile[2] = xsimd::zip_lo(t1, t3);
    tile[3] = xsimd::zip_hi(t1, t3);
  } else {
    Batch<Arch> a[8], b[8];
    Interleave8<Arch>(tile, a);
    Interleave8<Arch>(a, b);
    Interleave8<Arch>(b, tile);
  }
}

template <typename Arch, int... kLane>
ARROW_FORCE_INLINE void StoreTransposedLanes(const Batch<Arch>* sums, uint32_t* run,
                                             std::integer_sequence<int, kLane...>) {
  (StoreBatch<Arch>(sums[kLane], run + kLaneRunStride * kLane), ...);
}

/// \brief Transpose and store a tile: `sums[i]` holds step `step + i` of the
/// register of lanes starting at `lane`. After transposing, register j holds
/// those steps of lane `lane + j`, spaced by `kLaneRunStride` in file order.
template <typename Arch>
ARROW_FORCE_INLINE void StoreTile(Batch<Arch>* sums, uint32_t* out, int lane, int step) {
  constexpr int kN = static_cast<int>(Batch<Arch>::size);
  static_assert(kN <= kHalfLanes, "a register's lanes must share one half of 16");
  TransposeSquare<Arch>(sums);
  StoreTransposedLanes<Arch>(sums, out + RunStart(lane) + step,
                             std::make_integer_sequence<int, kN>{});
}

template <typename Arch, int... kOffset>
ARROW_FORCE_INLINE void AccumulateGridTile(const uint32_t* ARROW_RESTRICT grid,
                                           Batch<Arch>& acc, Batch<Arch>* sums, int lane,
                                           int step,
                                           std::integer_sequence<int, kOffset...>) {
  ((acc += LoadBatch<Arch>(grid + ChainRow(step + kOffset) * kLanes + lane),
    sums[kOffset] = acc),
   ...);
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
        AccumulateGridTile<Arch>(grid, acc, sums, lane, step,
                                 std::make_integer_sequence<int, kN>{});
        StoreTile<Arch>(sums, out, lane, step);
      }
    }
  }
}

template <int kBitWidth, int kStep, int kGroup>
ARROW_FORCE_INLINE void FusedDecodeScalarStep(const uint8_t* ARROW_RESTRICT packed,
                                              uint32_t frame, uint32_t (&acc)[kGroup],
                                              uint32_t* ARROW_RESTRICT out,
                                              int first_lane) {
  constexpr int kRow = ChainRow(kStep);
  for (int j = 0; j < kGroup; ++j) {
    acc[j] += ExtractValue<kBitWidth, kRow>(packed, first_lane + j) + frame;
    out[RunStart(first_lane + j) + kStep] = acc[j];
  }
}

template <int kBitWidth, int kGroup, int... kStep>
ARROW_FORCE_INLINE void FusedDecodeScalarSteps(const uint8_t* ARROW_RESTRICT packed,
                                               uint32_t frame, uint32_t (&acc)[kGroup],
                                               uint32_t* ARROW_RESTRICT out,
                                               int first_lane,
                                               std::integer_sequence<int, kStep...>) {
  (FusedDecodeScalarStep<kBitWidth, kStep, kGroup>(packed, frame, acc, out, first_lane),
   ...);
}

template <int kBitWidth, int kRow, typename Arch>
ARROW_FORCE_INLINE void AccumulateRow(const uint8_t* ARROW_RESTRICT packed,
                                      const Batch<Arch>& frames, int lane,
                                      Batch<Arch>& acc, Batch<Arch>& sum_out) {
  acc += ExtractRow<kBitWidth, kRow, Arch>(packed, lane) + frames;
  sum_out = acc;
}

// Single-group tile (used for 256-bit registers, which already fill the
// register file with one lane group).
template <int kBitWidth, int kStep, typename Arch, int... kOffset>
ARROW_FORCE_INLINE void FusedDecodeSingleGroupTile(
    const uint8_t* ARROW_RESTRICT packed, const Batch<Arch>& frames, Batch<Arch>& acc,
    uint32_t* ARROW_RESTRICT out, int lane, std::integer_sequence<int, kOffset...>) {
  constexpr int kN = static_cast<int>(Batch<Arch>::size);
  Batch<Arch> sums[kN];
  (AccumulateRow<kBitWidth, ChainRow(kStep + kOffset), Arch>(packed, frames, lane, acc,
                                                             sums[kOffset]),
   ...);
  StoreTile<Arch>(sums, out, lane, kStep);
}

// Two-group tile (used for 128-bit registers, keeping two independent sum
// chains in flight to hide add latency).
template <int kBitWidth, int kStep, typename Arch, int... kOffset>
ARROW_FORCE_INLINE void FusedDecodeTwoGroupTile(const uint8_t* ARROW_RESTRICT packed,
                                                const Batch<Arch>& frames,
                                                Batch<Arch>& acc0, Batch<Arch>& acc1,
                                                uint32_t* ARROW_RESTRICT out,
                                                int first_lane,
                                                std::integer_sequence<int, kOffset...>) {
  constexpr int kN = static_cast<int>(Batch<Arch>::size);
  Batch<Arch> sums0[kN], sums1[kN];
  ((AccumulateRow<kBitWidth, ChainRow(kStep + kOffset), Arch>(packed, frames, first_lane,
                                                              acc0, sums0[kOffset]),
    AccumulateRow<kBitWidth, ChainRow(kStep + kOffset), Arch>(
        packed, frames, first_lane + kN, acc1, sums1[kOffset])),
   ...);
  StoreTile<Arch>(sums0, out, first_lane, kStep);
  StoreTile<Arch>(sums1, out, first_lane + kN, kStep);
}

template <int kBitWidth, typename Arch, int... kTile>
ARROW_FORCE_INLINE void FusedDecodeSingleGroup(const uint8_t* ARROW_RESTRICT packed,
                                               const Batch<Arch>& frames,
                                               Batch<Arch>& acc,
                                               uint32_t* ARROW_RESTRICT out, int lane,
                                               std::integer_sequence<int, kTile...>) {
  constexpr int kN = static_cast<int>(Batch<Arch>::size);
  (FusedDecodeSingleGroupTile<kBitWidth, kTile * kN, Arch>(
       packed, frames, acc, out, lane, std::make_integer_sequence<int, kN>{}),
   ...);
}

template <int kBitWidth, typename Arch, int... kTile>
ARROW_FORCE_INLINE void FusedDecodeTwoGroups(const uint8_t* ARROW_RESTRICT packed,
                                             const Batch<Arch>& frames, Batch<Arch>& acc0,
                                             Batch<Arch>& acc1,
                                             uint32_t* ARROW_RESTRICT out, int first_lane,
                                             std::integer_sequence<int, kTile...>) {
  constexpr int kN = static_cast<int>(Batch<Arch>::size);
  (FusedDecodeTwoGroupTile<kBitWidth, kTile * kN, Arch>(
       packed, frames, acc0, acc1, out, first_lane,
       std::make_integer_sequence<int, kN>{}),
   ...);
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
      FusedDecodeScalarSteps<kBitWidth, kGroup>(packed, frame, acc, out, first,
                                                std::make_integer_sequence<int, kRows>{});
    }
  } else {
    using BatchType = Batch<Arch>;
    constexpr int kN = static_cast<int>(BatchType::size);
    const BatchType frames(frame);
    if constexpr (sizeof(typename BatchType::register_type) == 16) {
      for (int first = 0; first < kLanes; first += 2 * kN) {
        BatchType acc0 = LoadBatch<Arch>(bases + first);
        BatchType acc1 = LoadBatch<Arch>(bases + first + kN);
        FusedDecodeTwoGroups<kBitWidth, Arch>(
            packed, frames, acc0, acc1, out, first,
            std::make_integer_sequence<int, kRows / kN>{});
      }
    } else {
      for (int lane = 0; lane < kLanes; lane += kN) {
        BatchType acc = LoadBatch<Arch>(bases + lane);
        FusedDecodeSingleGroup<kBitWidth, Arch>(
            packed, frames, acc, out, lane,
            std::make_integer_sequence<int, kRows / kN>{});
      }
    }
  }
}

}  // namespace arrow::util::fastlanes::detail
