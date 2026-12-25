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

// The AVX2 target of the FastLanes decode dispatch, compiled with the AVX2 flags
// CMake applies to this file. CMake adds the file only when it defines
// ARROW_HAVE_RUNTIME_AVX2.

#include <xsimd/xsimd.hpp>

#include "arrow/util/fastlanes/fastlanes_dispatch_internal.h"
#include "arrow/util/fastlanes/fastlanes_kernel_table_internal.h"

namespace arrow::util::fastlanes {

void UnpackBlockAvx2(uint8_t bit_width, const uint8_t* packed, uint32_t* grid,
                     uint32_t frame) {
  detail::UnpackTarget<xsimd::default_arch>(bit_width, packed, grid, frame);
}

void PrefixSumAndUntransposeAvx2(uint32_t* grid, const uint32_t* bases, uint32_t* out) {
  detail::PrefixSumAndUntranspose<xsimd::default_arch>(grid, bases, out);
}

void FusedDecodeAvx2(uint8_t bit_width, const uint8_t* packed, uint32_t frame,
                     const uint32_t* bases, uint32_t* out) {
  detail::FusedDecodeTarget<xsimd::default_arch>(bit_width, packed, frame, bases, out);
}

}  // namespace arrow::util::fastlanes
