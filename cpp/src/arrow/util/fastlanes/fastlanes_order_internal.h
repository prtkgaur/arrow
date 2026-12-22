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

// FastLanes' FL_ORDER permutation for one block, at 32-bit lanes. Position p
// holds the value at file index
//
//   file(p) = (p % 16) * 64 + kFlOrder[(p / 16) % 8] * 8 + p / 128
//
// with kFlOrder = {0, 4, 2, 6, 1, 5, 3, 7}. Lane l then holds the 32 consecutive
// values from its run start, so a difference down a lane is the difference of
// adjacent values. Step k of every lane sits in the chain row of k, so a lane's
// running sum visits the rows in chain order, not 0, 1, 2, ....

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "arrow/util/macros.h"

namespace arrow::util::fastlanes {

constexpr int kBlockSize = 1024;
constexpr int kLanes = 32;
constexpr int kRows = 32;

static_assert(kLanes * kRows == kBlockSize);

inline constexpr std::array<int, 8> kFlOrder = {0, 4, 2, 6, 1, 5, 3, 7};

/// \brief File index of the value stored at transposed position `position`.
constexpr int FileIndex(int position) {
  return (position % 16) * 64 + kFlOrder[static_cast<size_t>((position / 16) % 8)] * 8 +
         position / 128;
}

/// \brief File index of the first value of lane `lane`'s run.
constexpr int RunStart(int lane) {
  return (lane % 16) * 64 + kFlOrder[static_cast<size_t>(lane / 16)] * 8;
}

/// \brief Row that holds step `step` of every lane's run.
constexpr int ChainRow(int step) {
  return (kFlOrder[static_cast<size_t>(step / 8)] * 16 + (step % 8) * 128) / kLanes;
}

namespace detail {

constexpr bool OrderIsConsistent() {
  for (int step = 0; step < kRows; ++step) {
    for (int lane = 0; lane < kLanes; ++lane) {
      if (FileIndex(ChainRow(step) * kLanes + lane) != RunStart(lane) + step) {
        return false;
      }
    }
  }
  return true;
}

static_assert(OrderIsConsistent(),
              "ChainRow and RunStart must describe the permutation FileIndex gives");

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
    for (int step = 0; step < kRows; ++step)
      run[step] = grid[ChainRow(step) * kLanes + lane];
  }
}

}  // namespace arrow::util::fastlanes
