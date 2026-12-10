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

#include "arrow/util/fastlanes/fastlanes_internal.h"

#include <array>
#include <cstdint>
#include <utility>

#include "arrow/util/fastlanes/fastlanes_container_internal.h"
#include "arrow/util/fastlanes/fastlanes_delta_internal.h"
#include "arrow/util/logging.h"
#include "arrow/util/macros.h"

namespace arrow::util::fastlanes {

namespace {

// A table of function pointers rather than a switch over 32 cases keeps each
// width's kernel a function of its own, which the compiler allocates registers
// for on its own. Entry 0 is never called: the codec calls a kernel only for a
// vector whose bit width is above 0. Each kernel is called through a thunk
// whose own parameters are restrict-qualified: GCC drops the qualifiers of a
// kernel inlined into a caller whose pointers lack them, and then checks every
// load against every store at run time.
using PackFn = void (*)(const uint32_t*, uint8_t*);
using UnpackFn = void (*)(const uint8_t*, uint32_t*, uint32_t);
using FusedDecodeFn = void (*)(const uint8_t*, uint32_t, const uint32_t*, uint32_t*);

template <int kBitWidth>
void PackThunk(const uint32_t* ARROW_RESTRICT in, uint8_t* ARROW_RESTRICT out) {
  detail::PackBlock<kBitWidth>(in, out);
}

template <int kBitWidth, bool kHasFrame>
void UnpackThunk(const uint8_t* ARROW_RESTRICT packed, uint32_t* ARROW_RESTRICT grid,
                 uint32_t frame) {
  detail::UnpackBlock<kBitWidth, kHasFrame>(packed, grid, frame);
}

template <int kBitWidth>
void FusedDecodeThunk(const uint8_t* ARROW_RESTRICT packed, uint32_t frame,
                      const uint32_t* ARROW_RESTRICT bases,
                      uint32_t* ARROW_RESTRICT out) {
  detail::FusedDecode<kBitWidth>(packed, frame, bases, out);
}

template <int... I>
constexpr std::array<PackFn, 33> MakePackTable(std::integer_sequence<int, I...>) {
  return {nullptr, &PackThunk<I + 1>...};
}

template <bool kHasFrame, int... I>
constexpr std::array<UnpackFn, 33> MakeUnpackTable(std::integer_sequence<int, I...>) {
  return {nullptr, &UnpackThunk<I + 1, kHasFrame>...};
}

template <int... I>
constexpr std::array<FusedDecodeFn, 33> MakeFusedDecodeTable(
    std::integer_sequence<int, I...>) {
  return {nullptr, &FusedDecodeThunk<I + 1>...};
}

}  // namespace

void PackBlock(uint8_t bit_width, const uint32_t* in, uint8_t* out) {
  static constexpr auto kPack = MakePackTable(std::make_integer_sequence<int, 32>{});
  ARROW_DCHECK(bit_width >= 1 && bit_width <= 32);
  kPack[bit_width](in, out);
}

// The table choice is made here rather than in the kernel, so that the kernels
// without a frame carry no test in their inner loop.
void UnpackBlock(uint8_t bit_width, const uint8_t* packed, uint32_t* grid,
                 uint32_t frame) {
  static constexpr auto kUnpack =
      MakeUnpackTable</*kHasFrame=*/false>(std::make_integer_sequence<int, 32>{});
  static constexpr auto kUnpackWithFrame =
      MakeUnpackTable</*kHasFrame=*/true>(std::make_integer_sequence<int, 32>{});
  ARROW_DCHECK(bit_width >= 1 && bit_width <= 32);
  if (frame == 0) {
    kUnpack[bit_width](packed, grid, 0);
  } else {
    kUnpackWithFrame[bit_width](packed, grid, frame);
  }
}

void PrefixSumAndUntranspose(uint32_t* grid, const uint32_t* bases, uint32_t* out) {
  detail::PrefixSumAndUntranspose(grid, bases, out);
}

void FusedDecode(uint8_t bit_width, const uint8_t* packed, uint32_t frame,
                 const uint32_t* bases, uint32_t* out) {
  static constexpr auto kFused =
      MakeFusedDecodeTable(std::make_integer_sequence<int, 32>{});
  ARROW_DCHECK(bit_width >= 1 && bit_width <= 32);
  kFused[bit_width](packed, frame, bases, out);
}

}  // namespace arrow::util::fastlanes
