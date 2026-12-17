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

// PFOR (patched frame of reference) for INT32 and INT64. This comment is the
// codec's format reference; the other PFOR files point here. Every field is
// little-endian. The decoder reads the page with unaligned little-endian loads,
// so it works on big-endian hosts and on pages at any address, and it reads no
// byte past the span it is given; callers need no padding.
//
// Page: packing_mode u8, log_vector_size u8, value_byte_width u8,
// num_elements i32, then one u32 offset per vector, counted from the start of the
// offset array, then the vectors.
//
// Vector: frame_of_reference T, width byte, num_exceptions u16, the start value T
// (delta vectors only), the lane bases (FL_ORDER vectors only), the packed
// residuals, the exception positions u16 and the exception values T. Bits 0..6 of
// the width byte are the width, 0 to 64; bit 7 marks a delta vector, whose packed
// values are backward differences summed from the start value after the
// exceptions are patched in.
//
// Packing mode 0 packs every vector sequentially, least significant bit first. In
// packing mode 1 a delta vector of exactly 1024 INT32 values stores its
// differences in FL_ORDER in the FastLanes container (see
// arrow/util/fastlanes/fastlanes_order_internal.h), and its exception positions
// are FL_ORDER positions; every other vector stays sequential. The decoder tells
// them apart from the packing mode, the delta flag and the element count.
//
// The lane bases of an FL_ORDER vector are the 31 values just before each run of 32
// values after the first. They are stored as the gaps between consecutive bases,
// taking the start value as the first base: a u32 frame of reference, a width byte
// from 0 to 32, and the 31 gaps minus the frame packed at that width.

#pragma once

#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

#include "arrow/result.h"
#include "arrow/status.h"
#include "arrow/util/endian.h"
#include "arrow/util/logging.h"
#include "arrow/util/pfor/pfor_constants_internal.h"
#include "arrow/util/ubsan.h"
#include "arrow/util/visibility.h"

namespace arrow::util::pfor {

/// \brief Whether a page of `T` in vectors of `vector_size` can use packing mode 1.
template <typename T>
constexpr bool PageCanUseFastLanes(int32_t vector_size) {
  return sizeof(T) == 4 && vector_size == PforConstants::kPforVectorSize;
}

/// \brief Whether a vector is stored in FL_ORDER on a page of `packing_mode`.
template <typename T>
constexpr bool FastLanesApplies(PackingMode packing_mode, bool is_delta,
                                int32_t num_elements) {
  return packing_mode == PackingMode::kFastLanesDelta && is_delta &&
         PageCanUseFastLanes<T>(num_elements);
}

/// \brief The fixed fields at the start of a vector; see the file comment.
template <typename T>
class PforVectorInfo {
 public:
  static constexpr uint8_t kBitWidthMask = 0x7F;
  static constexpr uint8_t kDeltaFlag = 0x80;

  PforVectorInfo() = default;
  PforVectorInfo(T frame_of_reference, uint8_t bit_width,
                 PforConstants::ExceptionCountType num_exceptions, bool is_delta = false)
      : frame_of_reference_(frame_of_reference),
        bit_width_(bit_width),
        num_exceptions_(num_exceptions),
        is_delta_(is_delta) {}

  T frame_of_reference() const { return frame_of_reference_; }
  uint8_t bit_width() const { return bit_width_; }
  PforConstants::ExceptionCountType num_exceptions() const { return num_exceptions_; }
  bool is_delta() const { return is_delta_; }

  /// \brief Bytes of the vector header, the start value of a delta vector
  /// included.
  int64_t stored_bytes() const {
    return kStoredSize + (is_delta_ ? static_cast<int64_t>(sizeof(T)) : 0);
  }

  /// \brief Store this info to a byte buffer (little-endian)
  void Store(std::span<uint8_t> dest) const {
    // A width above the maximum would spill into the delta flag.
    ARROW_DCHECK_LE(bit_width_, PforTypeTraits<T>::kMaxBitWidth);
    uint8_t* ptr = dest.data();
    util::SafeStore(ptr, bit_util::ToLittleEndian(frame_of_reference_));
    ptr[sizeof(T)] =
        static_cast<uint8_t>((bit_width_ & kBitWidthMask) | (is_delta_ ? kDeltaFlag : 0));
    util::SafeStore(ptr + sizeof(T) + 1, bit_util::ToLittleEndian(num_exceptions_));
  }

  /// \brief Load this info from a byte buffer (little-endian)
  static Result<PforVectorInfo> Load(std::span<const uint8_t> src) {
    if (src.size() < static_cast<size_t>(kStoredSize)) {
      return Status::Invalid("PFOR vector info buffer too small: ", src.size(), " < ",
                             kStoredSize);
    }
    PforVectorInfo info;
    const uint8_t* ptr = src.data();
    info.frame_of_reference_ = bit_util::FromLittleEndian(util::SafeLoadAs<T>(ptr));
    const uint8_t packed_bit_width = ptr[sizeof(T)];
    info.bit_width_ = static_cast<uint8_t>(packed_bit_width & kBitWidthMask);
    info.is_delta_ = (packed_bit_width & kDeltaFlag) != 0;
    info.num_exceptions_ = bit_util::FromLittleEndian(
        util::SafeLoadAs<PforConstants::ExceptionCountType>(ptr + sizeof(T) + 1));
    if (info.bit_width_ > PforTypeTraits<T>::kMaxBitWidth) {
      return Status::Invalid("PFOR bit_width out of range: ",
                             static_cast<int>(info.bit_width_));
    }
    if (info.num_exceptions_ > PforConstants::kMaxVectorSize) {
      return Status::Invalid("PFOR num_exceptions exceeds the maximum vector size: ",
                             info.num_exceptions_);
    }
    return info;
  }

  static constexpr int64_t kStoredSize = PforTypeTraits<T>::kVectorInfoSize;

 private:
  T frame_of_reference_ = 0;
  uint8_t bit_width_ = 0;
  PforConstants::ExceptionCountType num_exceptions_ = 0;
  bool is_delta_ = false;

  static_assert(kStoredSize == sizeof(frame_of_reference_) + sizeof(bit_width_) +
                                   sizeof(num_exceptions_),
                "kStoredSize must match the fields Store writes and Load reads");
};

/// \brief A PFOR-encoded vector with all its data sections
template <typename T>
class PforEncodedVector {
 public:
  PforEncodedVector() = default;

  const PforVectorInfo<T>& info() const { return info_; }
  PforVectorInfo<T>& mutable_info() { return info_; }

  const std::vector<uint8_t>& packed_values() const { return packed_values_; }
  std::vector<uint8_t>& mutable_packed_values() { return packed_values_; }

  const std::vector<PforConstants::PositionType>& exception_positions() const {
    return exception_positions_;
  }
  std::vector<PforConstants::PositionType>& mutable_exception_positions() {
    return exception_positions_;
  }

  const std::vector<T>& exception_values() const { return exception_values_; }
  std::vector<T>& mutable_exception_values() { return exception_values_; }

  /// \brief First value of the vector; stored only when info().is_delta().
  T start_value() const { return start_value_; }
  void set_start_value(T start_value) { start_value_ = start_value; }

  /// \brief The 31 bases of an FL_ORDER delta vector after the start value, in file
  /// order, empty otherwise. Entry m - 1 is the value at index 32 * m - 1.
  const std::vector<T>& lane_bases() const { return lane_bases_; }
  std::vector<T>& mutable_lane_bases() { return lane_bases_; }

 private:
  PforVectorInfo<T> info_;
  T start_value_ = 0;
  std::vector<T> lane_bases_;
  std::vector<uint8_t> packed_values_;
  std::vector<PforConstants::PositionType> exception_positions_;
  std::vector<T> exception_values_;
};

/// \brief What the encoder is allowed to do, for one page.
///
/// delta_enabled and force_delta change only what the encoder chooses: a decoder
/// learns which mode each vector used from the vector's own header. packing_mode
/// is recorded in the page header, and a reader without packing mode 1 rejects a
/// page that declares it.
struct PforEncodeOptions {
  bool delta_enabled = true;
  /// Choose the delta mode for every vector that can take it, whatever it costs.
  /// For tests and benchmarks; no writer option sets it.
  bool force_delta = false;
  /// The packing mode to ask for. PackingMode::kFastLanesDelta is applied only to
  /// a page that PageCanUseFastLanes<T>() holds for and with the delta mode on,
  /// and within it only to the vectors FastLanesApplies<T>() holds for. The page
  /// header records the mode that was applied.
  PackingMode packing_mode = PackingMode::kForBitPack;
};

/// \brief PFOR compression and decompression algorithms
///
/// \tparam T the integer type (int32_t or int64_t)
template <typename T>
class ARROW_EXPORT PforCompression {
 public:
  using UnsignedT = typename PforTypeTraits<T>::UnsignedType;

  /// \brief Encode a single vector of integers
  ///
  /// The cost model decides per vector whether to difference the values first
  /// and where to put the frame of reference; see ChooseVectorPlan.
  ///
  /// \param[in] values input integer values
  /// \param[in] num_elements number of elements (up to vector_size)
  /// \param[in] options what the encoder is allowed to choose
  /// \pre num_elements > 0; there is no frame of reference for an empty vector
  /// \return the encoded vector with all sections
  static PforEncodedVector<T> EncodeVector(const T* values, int32_t num_elements,
                                           const PforEncodeOptions& options = {});

  /// \brief Decode a single vector from compressed data
  ///
  /// \param[in] data span over the compressed vector data
  /// \param[in] num_elements number of elements in this vector
  /// \param[out] values output buffer for num_elements decoded integers
  /// \param[in] packing_mode the packing mode the page header declares: the two
  ///            layouts of a delta vector take the same number of payload bytes,
  ///            so reading one as the other yields wrong values rather than a
  ///            length error
  /// \return number of bytes consumed from data, or error
  static Result<int64_t> DecodeVector(std::span<const uint8_t> data, int32_t num_elements,
                                      T* values, PackingMode packing_mode);

  static int64_t SerializedVectorSize(const PforEncodedVector<T>& vec,
                                      int32_t num_elements);

  /// \brief Serialize an encoded vector to a byte buffer
  ///
  /// \param[in] vec the encoded vector
  /// \param[in] num_elements number of elements
  /// \param[out] dest output buffer, at least SerializedVectorSize() bytes
  /// \return number of bytes written, or an error if `dest` is too small
  static Result<int64_t> SerializeVector(const PforEncodedVector<T>& vec,
                                         int32_t num_elements, std::span<uint8_t> dest);
};

}  // namespace arrow::util::pfor
