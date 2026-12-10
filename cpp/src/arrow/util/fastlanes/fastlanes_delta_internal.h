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
// result in file order.

#pragma once

#include <cstdint>
#include <cstring>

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

}  // namespace arrow::util::fastlanes::detail
