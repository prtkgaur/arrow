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
// store in one pass, so the grid is never written. The decoder uses it for a
// vector with no exceptions, because patching has to happen between the unpack
// and the sum.

#pragma once

#include <cstdint>
#include <cstring>
#include <utility>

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

/// \brief Running sums down every lane of an unpacked block, written to `out` in
/// file order. `grid` is clobbered.
inline void PrefixSumAndUntranspose(uint32_t* ARROW_RESTRICT grid,
                                    const uint32_t* ARROW_RESTRICT bases,
                                    uint32_t* ARROW_RESTRICT out) {
  PrefixSumInPlace(grid, bases);
  Untranspose(grid, out);
}

/// \brief Unpack a block packed at `kBitWidth` bits, add `frame` to every
/// residual, take the running sums and store them to `out` in file order, in
/// one pass.
template <int kBitWidth>
void FusedDecode(const uint8_t* ARROW_RESTRICT packed, uint32_t frame,
                 const uint32_t* ARROW_RESTRICT bases, uint32_t* ARROW_RESTRICT out) {
  // Four lanes at a time, so that four sums are in flight.
  constexpr int kGroup = 4;
  for (int first = 0; first < kLanes; first += kGroup) {
    uint32_t acc[kGroup];
    std::memcpy(acc, bases + first, sizeof(acc));
    Unroll(
        [&](auto step_constant) ARROW_FORCE_INLINE_LAMBDA {
          constexpr int kStep = decltype(step_constant)::value;
          for (int j = 0; j < kGroup; ++j) {
            acc[j] += ExtractValue<kBitWidth, ChainRow(kStep)>(packed, first + j) + frame;
            out[RunStart(first + j) + kStep] = acc[j];
          }
        },
        std::make_integer_sequence<int, kRows>{});
  }
}

}  // namespace arrow::util::fastlanes::detail
