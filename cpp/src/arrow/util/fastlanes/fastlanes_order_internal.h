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

// FastLanes' FL_ORDER permutation for one block of 1024 32-bit values (32 rows
// of 32 lanes). Position p holds the value at file index
//
//   file(p) = (p % 16) * 64 + kFlOrder[(p / 16) % 8] * 8 + p / 128
//
// with kFlOrder = {0, 4, 2, 6, 1, 5, 3, 7}. Under this permutation each lane l
// holds a contiguous run of 32 file values starting at RunStart(l):
//   - lanes 0..15  cover [0..31],  [64..95],  ..., [960..991]  (stride 64)
//   - lanes 16..31 cover [32..63], [96..127], ..., [992..1023] (stride 64)
// Within every lane, consecutive steps 0..31 sit in rows ChainRow(0..31).

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "arrow/util/macros.h"

namespace arrow::util::fastlanes {

constexpr int kBlockSize = 1024;
constexpr int kLanes = 32;
constexpr int kRows = 32;
constexpr int kHalfLanes = kLanes / 2;
constexpr int kLaneRunStride = 64;

static_assert(kLanes * kRows == kBlockSize);

inline constexpr std::array<int, 8> kFlOrder = {0, 4, 2, 6, 1, 5, 3, 7};
inline constexpr std::array<int, 4> kBandOrder = {0, 2, 1, 3};

/// \brief File index of the value stored at transposed position `position`.
constexpr int FileIndex(int position) {
  return (position % kHalfLanes) * kLaneRunStride +
         kFlOrder[static_cast<size_t>((position / kHalfLanes) % 8)] * 8 + position / 128;
}

/// \brief File index of the first value of lane `lane`'s 32-element run.
constexpr int RunStart(int lane) {
  return (lane % kHalfLanes) * kLaneRunStride + (lane / kHalfLanes) * kRows;
}

/// \brief Row that holds step `step` of every lane's run.
///
/// The 32 rows are visited in four interleaved bands of 8 steps each:
/// steps 0..7 visit rows 0, 4, ..., 28; steps 8..15 visit 2, 6, ..., 30;
/// steps 16..23 visit 1, 5, ..., 29; steps 24..31 visit 3, 7, ..., 31.
constexpr int ChainRow(int step) {
  return (step % 8) * 4 + kBandOrder[static_cast<size_t>(step / 8)];
}

namespace detail {

constexpr bool OrderIsConsistent() {
  for (int lane = 0; lane < kLanes; ++lane) {
    if ((lane % kHalfLanes) + 1 < kHalfLanes &&
        RunStart(lane + 1) - RunStart(lane) != kLaneRunStride) {
      return false;
    }
    for (int step = 0; step < kRows; ++step) {
      if (FileIndex(ChainRow(step) * kLanes + lane) != RunStart(lane) + step) {
        return false;
      }
    }
  }
  return true;
}

static_assert(OrderIsConsistent(),
              "ChainRow, RunStart, and kLaneRunStride must match FileIndex");

}  // namespace detail

/// \brief Permute a block from file order into FL_ORDER: grid[p] = in[file(p)].
inline void Transpose(const uint32_t* ARROW_RESTRICT in, uint32_t* ARROW_RESTRICT grid) {
  for (int step = 0; step < kRows; ++step) {
    uint32_t* row = grid + ChainRow(step) * kLanes;
    for (int lane = 0; lane < kLanes; ++lane) row[lane] = in[RunStart(lane) + step];
  }
}

/// \brief Permute a block from FL_ORDER back to file order: out[file(p)] = grid[p].
inline void Untranspose(const uint32_t* ARROW_RESTRICT grid,
                        uint32_t* ARROW_RESTRICT out) {
  for (int lane = 0; lane < kLanes; ++lane) {
    uint32_t* run = out + RunStart(lane);
    for (int step = 0; step < kRows; ++step) {
      run[step] = grid[ChainRow(step) * kLanes + lane];
    }
  }
}

}  // namespace arrow::util::fastlanes
