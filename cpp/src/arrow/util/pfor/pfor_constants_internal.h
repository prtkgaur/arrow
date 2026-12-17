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

// Constants for PFOR (Patched Frame of Reference) compression

#pragma once

#include <bit>
#include <cstdint>
#include <type_traits>

namespace arrow::util::pfor {

class PforConstants {
 public:
  /// Number of elements compressed together as a unit.
  static constexpr int64_t kPforVectorSize = 1024;

  static constexpr uint8_t kMinLogVectorSize = 3;

  static constexpr uint8_t kMaxLogVectorSize = 15;

  /// Type used to store vector data offsets (supports pages up to 4GB)
  using OffsetType = uint32_t;

  /// Type used to store exception positions within a compressed vector.
  using PositionType = uint16_t;

  /// Type used to store the number of exceptions in a compressed vector.
  ///
  /// Unsigned: a vector holds up to 2^kMaxLogVectorSize elements and every one
  /// of them can be an exception, so a count of 32768 has to be representable.
  using ExceptionCountType = uint16_t;

  /// Largest vector the format allows, in elements.
  static constexpr int32_t kMaxVectorSize = 1 << kMaxLogVectorSize;

  /// Page header size in bytes: packing_mode, log_vector_size and
  /// value_byte_width one byte each, then num_elements.
  static constexpr int64_t kHeaderSize =
      sizeof(uint8_t) + sizeof(uint8_t) + sizeof(uint8_t) + sizeof(int32_t);

  /// Lane bases an FL_ORDER delta vector stores after its start value: one for
  /// each lane of the FastLanes container but the first, whose base is the start
  /// value.
  static constexpr int kStoredLaneBases = 31;

  /// The lane bases are stored as a 4-byte frame of reference and a width byte,
  /// then the 31 gaps between consecutive bases, less the frame, packed at that
  /// width. At width 32 the field is as large as the unpacked bases plus this
  /// header.
  static constexpr int64_t kLaneBaseHeaderSize = sizeof(int32_t) + sizeof(uint8_t);
  static constexpr int64_t kMaxLaneBaseBytes =
      kLaneBaseHeaderSize + kStoredLaneBases * static_cast<int64_t>(sizeof(int32_t));
};

/// \brief How a page lays out its delta vectors, recorded in the page header.
///
/// One byte per page, not per vector: a reader that does not implement a layout
/// can reject the page up front instead of misreading it.
enum class PackingMode : uint8_t {
  /// Frame of reference plus a sequential little-endian bit-packed stream, the
  /// sequential layout of the PFOR specification.
  kForBitPack = 0,

  /// FL_ORDER delta vectors; see pfor_internal.h.
  kFastLanesDelta = 1,
};

/// \brief Whether `mode` names a layout this build can read and write.
inline bool IsSupportedPackingMode(uint8_t mode) {
  return mode == static_cast<uint8_t>(PackingMode::kForBitPack) ||
         mode == static_cast<uint8_t>(PackingMode::kFastLanesDelta);
}

/// \brief Type traits for PFOR integer types
template <typename T>
struct PforTypeTraits {};

template <>
struct PforTypeTraits<int32_t> {
  using UnsignedType = uint32_t;
  static constexpr uint8_t kMaxBitWidth = 32;
  /// PforVectorInfo size: frame of reference, bit-width byte, exception count.
  static constexpr int64_t kVectorInfoSize =
      sizeof(int32_t) + sizeof(uint8_t) + sizeof(PforConstants::ExceptionCountType);

  static uint8_t BitsRequired(uint32_t value) {
    return static_cast<uint8_t>(std::bit_width(value));
  }
};

template <>
struct PforTypeTraits<int64_t> {
  using UnsignedType = uint64_t;
  static constexpr uint8_t kMaxBitWidth = 64;
  /// PforVectorInfo size: frame of reference, bit-width byte, exception count.
  static constexpr int64_t kVectorInfoSize =
      sizeof(int64_t) + sizeof(uint8_t) + sizeof(PforConstants::ExceptionCountType);

  static uint8_t BitsRequired(uint64_t value) {
    return static_cast<uint8_t>(std::bit_width(value));
  }
};

}  // namespace arrow::util::pfor
