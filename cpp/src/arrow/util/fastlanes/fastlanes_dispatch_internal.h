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

// The targets of the FastLanes decode dispatch. The decode kernels are compiled
// once per target, and each target's translation unit exports the functions
// below under its own suffix. fastlanes.cc picks one through DynamicDispatch.
// Only AVX2 is a dispatched target; NEON and SSE4.2 are part of the baseline
// when Arrow is compiled for them, so ARROW_USER_SIMD_LEVEL does not turn them
// off. They take the arguments of the functions in fastlanes_internal.h.

#pragma once

#include <cstdint>

#include "arrow/util/visibility.h"

namespace arrow::util::fastlanes {

// The baseline target is compiled at the build's own instruction set. It is the
// dispatch fallback and the only target that always exists.
ARROW_EXPORT void UnpackBlockBaseline(uint8_t bit_width, const uint8_t* packed,
                                      uint32_t* grid, uint32_t frame);
ARROW_EXPORT void PrefixSumAndUntransposeBaseline(uint32_t* grid, const uint32_t* bases,
                                                  uint32_t* out);
ARROW_EXPORT void FusedDecodeBaseline(uint8_t bit_width, const uint8_t* packed,
                                      uint32_t frame, const uint32_t* bases,
                                      uint32_t* out);

// A vector target is declared under exactly the condition CMake uses to compile
// it.
#if defined(ARROW_HAVE_RUNTIME_AVX2)
ARROW_EXPORT void UnpackBlockAvx2(uint8_t bit_width, const uint8_t* packed,
                                  uint32_t* grid, uint32_t frame);
ARROW_EXPORT void PrefixSumAndUntransposeAvx2(uint32_t* grid, const uint32_t* bases,
                                              uint32_t* out);
ARROW_EXPORT void FusedDecodeAvx2(uint8_t bit_width, const uint8_t* packed,
                                  uint32_t frame, const uint32_t* bases, uint32_t* out);
#endif

}  // namespace arrow::util::fastlanes
