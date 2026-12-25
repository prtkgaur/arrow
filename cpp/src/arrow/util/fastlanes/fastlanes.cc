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

#include "arrow/util/dispatch_internal.h"
#include "arrow/util/fastlanes/fastlanes_container_internal.h"
#include "arrow/util/fastlanes/fastlanes_dispatch_internal.h"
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

template <int kBitWidth>
void PackThunk(const uint32_t* ARROW_RESTRICT in, uint8_t* ARROW_RESTRICT out) {
  detail::PackBlock<kBitWidth>(in, out);
}

template <int... I>
constexpr std::array<PackFn, 33> MakePackTable(std::integer_sequence<int, I...>) {
  return {nullptr, &PackThunk<I + 1>...};
}

// A target exists only in a build that compiles it for runtime dispatch, which
// is narrower than the condition under which Arrow's own dispatch macros name an
// instruction set, so the targets are gated on the macros that decide whether
// the target was built.
#if defined(ARROW_HAVE_RUNTIME_AVX2)
#  define ARROW_FASTLANES_TARGET_AVX2(func) ARROW_DISPATCH_TARGET_AVX2(func)
#else
#  define ARROW_FASTLANES_TARGET_AVX2(func)
#endif

// clang-format off
struct UnpackBlockDynamicFunction {
  using FunctionType = decltype(&UnpackBlockBaseline);
  static constexpr auto targets() {
    return std::array{
        ARROW_DISPATCH_TARGET_NONE(&UnpackBlockBaseline)
        ARROW_FASTLANES_TARGET_AVX2(&UnpackBlockAvx2)
    };
  }
};

struct PrefixSumAndUntransposeDynamicFunction {
  using FunctionType = decltype(&PrefixSumAndUntransposeBaseline);
  static constexpr auto targets() {
    return std::array{
        ARROW_DISPATCH_TARGET_NONE(&PrefixSumAndUntransposeBaseline)
        ARROW_FASTLANES_TARGET_AVX2(&PrefixSumAndUntransposeAvx2)
    };
  }
};

struct FusedDecodeDynamicFunction {
  using FunctionType = decltype(&FusedDecodeBaseline);
  static constexpr auto targets() {
    return std::array{
        ARROW_DISPATCH_TARGET_NONE(&FusedDecodeBaseline)
        ARROW_FASTLANES_TARGET_AVX2(&FusedDecodeAvx2)
    };
  }
};
// clang-format on

#undef ARROW_FASTLANES_TARGET_AVX2

}  // namespace

void PackBlock(uint8_t bit_width, const uint32_t* in, uint8_t* out) {
  static constexpr auto kPack = MakePackTable(std::make_integer_sequence<int, 32>{});
  ARROW_DCHECK(bit_width >= 1 && bit_width <= 32);
  kPack[bit_width](in, out);
}

void UnpackBlock(uint8_t bit_width, const uint8_t* packed, uint32_t* grid,
                 uint32_t frame) {
  static const ::arrow::internal::DynamicDispatch<UnpackBlockDynamicFunction> dispatch;
  dispatch(bit_width, packed, grid, frame);
}

void PrefixSumAndUntranspose(uint32_t* grid, const uint32_t* bases, uint32_t* out) {
  static const ::arrow::internal::DynamicDispatch<PrefixSumAndUntransposeDynamicFunction>
      dispatch;
  dispatch(grid, bases, out);
}

void FusedDecode(uint8_t bit_width, const uint8_t* packed, uint32_t frame,
                 const uint32_t* bases, uint32_t* out) {
  static const ::arrow::internal::DynamicDispatch<FusedDecodeDynamicFunction> dispatch;
  dispatch(bit_width, packed, frame, bases, out);
}

}  // namespace arrow::util::fastlanes
