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

#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "arrow/util/fastlanes/fastlanes_internal.h"

namespace arrow::util::fastlanes {

namespace {

const uint8_t* Bytes(const std::vector<uint32_t>& words) {
  return reinterpret_cast<const uint8_t*>(words.data());
}

std::vector<uint32_t> RandomValues(int bit_width, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint32_t> values(kBlockSize);
  for (auto& v : values) v = rng() & LowBits(bit_width);
  values[0] = LowBits(bit_width);
  values[kBlockSize - 1] = LowBits(bit_width);
  return values;
}

// Where each bit of each value goes, written out one bit at a time from the
// layout's definition: bit b of the value in row r of lane l is bit r * w + b
// of the lane's stream, and the stream's word j is packed[j * kLanes + l].
std::vector<uint32_t> ReferencePack(const std::vector<uint32_t>& values, int bit_width) {
  std::vector<uint32_t> packed(static_cast<size_t>(bit_width) * kLanes, 0);
  for (int row = 0; row < kRows; ++row) {
    for (int lane = 0; lane < kLanes; ++lane) {
      const uint32_t value = values[row * kLanes + lane];
      for (int bit = 0; bit < bit_width; ++bit) {
        const int position = row * bit_width + bit;
        packed[(position / 32) * kLanes + lane] |= ((value >> bit) & 1u)
                                                   << (position % 32);
      }
    }
  }
  return packed;
}

// The frame of reference is added modulo 2^32.
constexpr uint32_t kFrame = 0xFFFFFF01u;

}  // namespace

// ----------------------------------------------------------------------
// The container

TEST(FastLanesContainer, PackMatchesTheLayoutDefinition) {
  for (uint8_t bit_width = 1; bit_width <= 32; ++bit_width) {
    SCOPED_TRACE("width " + std::to_string(bit_width));
    const auto values = RandomValues(bit_width, 100 + bit_width);
    std::vector<uint32_t> packed(static_cast<size_t>(bit_width) * kLanes);
    PackBlock(bit_width, values.data(), reinterpret_cast<uint8_t*>(packed.data()));
    ASSERT_EQ(packed, ReferencePack(values, bit_width));
  }
}

TEST(FastLanesContainer, UnpackInvertsPackAndAddsTheFrame) {
  for (uint8_t bit_width = 1; bit_width <= 32; ++bit_width) {
    SCOPED_TRACE("width " + std::to_string(bit_width));
    const auto values = RandomValues(bit_width, 200 + bit_width);
    const auto packed = ReferencePack(values, bit_width);
    std::vector<uint32_t> with_frame(values);
    for (auto& v : with_frame) v += kFrame;

    std::vector<uint32_t> grid(kBlockSize);
    UnpackBlock(bit_width, Bytes(packed), grid.data(), 0);
    ASSERT_EQ(grid, values);
    UnpackBlock(bit_width, Bytes(packed), grid.data(), kFrame);
    ASSERT_EQ(grid, with_frame);
  }
}

TEST(FastLanesContainer, UnpacksAPayloadThatIsNotAligned) {
  constexpr int kBitWidth = 7;
  const auto values = RandomValues(kBitWidth, 300);
  const auto packed = ReferencePack(values, kBitWidth);
  // A vector starts wherever the one before it ended, so the payload may begin
  // at any byte.
  for (size_t offset = 1; offset < 4; ++offset) {
    std::vector<uint8_t> bytes(offset + packed.size() * sizeof(uint32_t));
    std::memcpy(bytes.data() + offset, packed.data(), packed.size() * sizeof(uint32_t));
    std::vector<uint32_t> grid(kBlockSize);
    UnpackBlock(kBitWidth, bytes.data() + offset, grid.data(), 0);
    ASSERT_EQ(grid, values) << "offset " << offset;
  }
}

}  // namespace arrow::util::fastlanes
