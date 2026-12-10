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

// The functions of the FastLanes module that the PFOR codec calls. Those that
// pack or unpack take the bit width, 1 to 32, at run time, and the packed side
// is a byte pointer, since a block sits wherever the vector before it ended.
// Packing has only the plain form. The decode functions use the baseline build,
// which uses NEON or SSE4.2 when Arrow is compiled for it, or AVX2 when runtime
// dispatch selects it; see fastlanes_dispatch_internal.h.

#pragma once

#include <cstdint>

#include "arrow/util/fastlanes/fastlanes_order_internal.h"
#include "arrow/util/visibility.h"

namespace arrow::util::fastlanes {

/// \brief Pack 1024 values, each below 2^bit_width, in the order given.
ARROW_EXPORT void PackBlock(uint8_t bit_width, const uint32_t* in, uint8_t* out);

/// \brief Unpack a block packed at `bit_width` bits to its 1024 values, adding
/// `frame` to each.
ARROW_EXPORT void UnpackBlock(uint8_t bit_width, const uint8_t* packed, uint32_t* grid,
                              uint32_t frame);

/// \brief Running sums down every lane of an unpacked block, from `bases`,
/// written to `out` in file order. `grid` is clobbered.
ARROW_EXPORT void PrefixSumAndUntranspose(uint32_t* grid, const uint32_t* bases,
                                          uint32_t* out);

/// \brief Unpack a block packed at `bit_width` bits, add `frame` to every
/// residual, and store the running sums from `bases` to `out` in file order, in
/// one pass.
ARROW_EXPORT void FusedDecode(uint8_t bit_width, const uint8_t* packed, uint32_t frame,
                              const uint32_t* bases, uint32_t* out);

}  // namespace arrow::util::fastlanes
