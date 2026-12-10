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

// The per-width tables of the decode kernels, and the body each target's
// translation unit wraps under its own name. Included only by those translation
// units: these contents are compiled once per target, at different flags. The
// tables and their thunks are built as the pack table in fastlanes.cc is.

#pragma once

#include <array>
#include <cstdint>
#include <utility>

#include "arrow/util/fastlanes/fastlanes_container_internal.h"
#include "arrow/util/fastlanes/fastlanes_delta_internal.h"
#include "arrow/util/fastlanes/fastlanes_dispatch_internal.h"
#include "arrow/util/logging.h"
#include "arrow/util/macros.h"

namespace arrow::util::fastlanes::detail {

using UnpackFn = void (*)(const uint8_t*, uint32_t*, uint32_t);
using FusedDecodeFn = void (*)(const uint8_t*, uint32_t, const uint32_t*, uint32_t*);

template <int kBitWidth, bool kHasFrame, typename Arch>
void UnpackThunk(const uint8_t* ARROW_RESTRICT packed, uint32_t* ARROW_RESTRICT grid,
                 uint32_t frame) {
  UnpackBlock<kBitWidth, kHasFrame, Arch>(packed, grid, frame);
}

template <int kBitWidth, typename Arch>
void FusedDecodeThunk(const uint8_t* ARROW_RESTRICT packed, uint32_t frame,
                      const uint32_t* ARROW_RESTRICT bases,
                      uint32_t* ARROW_RESTRICT out) {
  FusedDecode<kBitWidth, Arch>(packed, frame, bases, out);
}

template <bool kHasFrame, typename Arch, int... I>
constexpr std::array<UnpackFn, 33> MakeUnpackTable(std::integer_sequence<int, I...>) {
  return {nullptr, &UnpackThunk<I + 1, kHasFrame, Arch>...};
}

template <typename Arch, int... I>
constexpr std::array<FusedDecodeFn, 33> MakeFusedDecodeTable(
    std::integer_sequence<int, I...>) {
  return {nullptr, &FusedDecodeThunk<I + 1, Arch>...};
}

// The table choice is made here rather than in the kernel, so that the kernels
// without a frame carry no test in their inner loop.
template <typename Arch>
void UnpackTarget(uint8_t bit_width, const uint8_t* packed, uint32_t* grid,
                  uint32_t frame) {
  static constexpr auto kUnpack =
      MakeUnpackTable</*kHasFrame=*/false, Arch>(std::make_integer_sequence<int, 32>{});
  static constexpr auto kUnpackWithFrame =
      MakeUnpackTable</*kHasFrame=*/true, Arch>(std::make_integer_sequence<int, 32>{});
  ARROW_DCHECK(bit_width >= 1 && bit_width <= 32);
  if (frame == 0) {
    kUnpack[bit_width](packed, grid, 0);
  } else {
    kUnpackWithFrame[bit_width](packed, grid, frame);
  }
}

template <typename Arch>
void FusedDecodeTarget(uint8_t bit_width, const uint8_t* packed, uint32_t frame,
                       const uint32_t* bases, uint32_t* out) {
  static constexpr auto kFused =
      MakeFusedDecodeTable<Arch>(std::make_integer_sequence<int, 32>{});
  ARROW_DCHECK(bit_width >= 1 && bit_width <= 32);
  kFused[bit_width](packed, frame, bases, out);
}

}  // namespace arrow::util::fastlanes::detail

// Each target's translation unit expands this once, with its own suffix and the
// kernel architecture it compiles for: an xsimd architecture, or void for the
// plain loops.
#define ARROW_FASTLANES_DEFINE_TARGET(Target, Arch)                                  \
  void UnpackBlock##Target(uint8_t bit_width, const uint8_t* packed, uint32_t* grid, \
                           uint32_t frame) {                                         \
    detail::UnpackTarget<Arch>(bit_width, packed, grid, frame);                      \
  }                                                                                  \
  void PrefixSumAndUntranspose##Target(uint32_t* grid, const uint32_t* bases,        \
                                       uint32_t* out) {                              \
    detail::PrefixSumAndUntranspose<Arch>(grid, bases, out);                         \
  }                                                                                  \
  void FusedDecode##Target(uint8_t bit_width, const uint8_t* packed, uint32_t frame, \
                           const uint32_t* bases, uint32_t* out) {                   \
    detail::FusedDecodeTarget<Arch>(bit_width, packed, frame, bases, out);           \
  }
