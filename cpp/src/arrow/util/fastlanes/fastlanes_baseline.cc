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

// The baseline target of the FastLanes decode dispatch, compiled at the build's
// own instruction set; DynamicDispatch falls back to it when no vector target
// applies. A build for NEON or SSE4.2 gets the kernels' vector forms here. A
// build with ARROW_SIMD_LEVEL=NONE gets their plain loops, which is the switch
// for a build with no explicit SIMD.

#include <xsimd/xsimd.hpp>

#include "arrow/util/fastlanes/fastlanes_dispatch_internal.h"
#include "arrow/util/fastlanes/fastlanes_kernel_table_internal.h"

namespace arrow::util::fastlanes {

namespace {
#if defined(ARROW_HAVE_NEON) || defined(ARROW_HAVE_SSE4_2)
using BaselineArch = xsimd::default_arch;
#else
using BaselineArch = void;
#endif
}  // namespace

void UnpackBlockBaseline(uint8_t bit_width, const uint8_t* packed, uint32_t* grid,
                         uint32_t frame) {
  detail::UnpackTarget<BaselineArch>(bit_width, packed, grid, frame);
}

void PrefixSumAndUntransposeBaseline(uint32_t* grid, const uint32_t* bases,
                                     uint32_t* out) {
  detail::PrefixSumAndUntranspose<BaselineArch>(grid, bases, out);
}

void FusedDecodeBaseline(uint8_t bit_width, const uint8_t* packed, uint32_t frame,
                         const uint32_t* bases, uint32_t* out) {
  detail::FusedDecodeTarget<BaselineArch>(bit_width, packed, frame, bases, out);
}

}  // namespace arrow::util::fastlanes
