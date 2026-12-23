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

#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>

#include "arrow/util/endian.h"
#include "arrow/util/ubsan.h"

namespace parquet::onpair::internal {

/// The sizeof(T) bytes at `p` as a little-endian value, on a host of either byte
/// order. `p` need not be aligned.
template <typename T>
inline T LoadLe(const uint8_t* p) {
  return ::arrow::bit_util::FromLittleEndian(::arrow::util::SafeLoadAs<T>(p));
}

/// Bits needed to hold `x`: 0 for 0, otherwise the index of its highest set bit plus
/// one.
inline size_t BitsFor(uint64_t x) {
  return 64 - static_cast<size_t>(std::countl_zero(x));
}

}  // namespace parquet::onpair::internal
