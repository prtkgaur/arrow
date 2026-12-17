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

// PFOR vector encode and decode; the format is described in pfor_internal.h.

#include "arrow/util/pfor/pfor_internal.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <span>

#include "arrow/util/bit_stream_utils_internal.h"
#include "arrow/util/bit_util.h"
#include "arrow/util/bpacking_internal.h"
#include "arrow/util/endian.h"
#include "arrow/util/fastlanes/fastlanes_internal.h"
#include "arrow/util/logging.h"
#include "arrow/util/macros.h"
#include "arrow/util/pfor/pfor_plan_internal.h"
#include "arrow/util/ubsan.h"

namespace arrow::util::pfor {

namespace {

// Exception values are converted to and from little-endian here. The packed
// residuals need no conversion: BitWriter and unpack both use little-endian order.
template <typename T>
void StoreLittleEndianArray(const T* values, int64_t num_values, uint8_t* output) {
  if constexpr (ARROW_LITTLE_ENDIAN == 1) {
    std::memcpy(output, values, static_cast<size_t>(num_values) * sizeof(T));
  } else {
    for (int64_t i = 0; i < num_values; ++i) {
      util::SafeStore(output + i * sizeof(T), bit_util::ToLittleEndian(values[i]));
    }
  }
}

// The container's words are little-endian on the page and native-endian in the
// kernels, so a big-endian host byte-swaps each block's words.
class ContainerWords {
 public:
  // The block's words in native order.
  const uint8_t* Native(const uint8_t* packed, uint8_t bit_width) {
    if constexpr (ARROW_LITTLE_ENDIAN) {
      return packed;
    } else {
      for (int i = 0; i < fastlanes::kLanes * bit_width; ++i) {
        swapped_[i] =
            bit_util::FromLittleEndian(util::SafeLoadAs<uint32_t>(packed + 4 * i));
      }
      return reinterpret_cast<const uint8_t*>(swapped_);
    }
  }

  // Convert a block's words from native order to little-endian, in place.
  static void StoreLittleEndian(uint8_t* packed, uint8_t bit_width) {
    if constexpr (!ARROW_LITTLE_ENDIAN) {
      for (int i = 0; i < fastlanes::kLanes * bit_width; ++i) {
        util::SafeStore(packed + 4 * i, bit_util::ToLittleEndian(
                                            util::SafeLoadAs<uint32_t>(packed + 4 * i)));
      }
    }
  }

 private:
  uint32_t swapped_[ARROW_LITTLE_ENDIAN ? 1 : fastlanes::kBlockSize];
};

static_assert(PforConstants::kStoredLaneBases == fastlanes::kLanes - 1);

}  // namespace

template <typename T>
PforEncodedVector<T> PforCompression<T>::EncodeVector(const T* values,
                                                      int32_t num_elements,
                                                      const PforEncodeOptions& options) {
  ARROW_DCHECK(num_elements > 0);

  // ChooseVectorPlan writes the differences here, and the residuals overwrite
  // them in place, since residual i is computed from element i only. Vectors up
  // to kPforVectorSize use the stack.
  constexpr int32_t kFull = static_cast<int32_t>(PforConstants::kPforVectorSize);
  T stack_scratch[kFull];
  std::vector<T> heap_scratch;
  T* scratch = stack_scratch;
  if (num_elements > kFull) {
    heap_scratch.resize(num_elements);
    scratch = heap_scratch.data();
  }

  // An FL_ORDER vector also stores its lane bases, so the planner charges them.
  constexpr int64_t kLaneBaseBits =
      PforConstants::kStoredLaneBases * static_cast<int64_t>(sizeof(T)) * 8;
  const bool fl_order_possible =
      options.delta_enabled &&
      FastLanesApplies<T>(options.packing_mode, /*is_delta=*/true, num_elements);
  const PforVectorPlan<T> plan =
      ChooseVectorPlan<T>(values, num_elements, scratch, options.delta_enabled,
                          options.force_delta, fl_order_possible ? kLaneBaseBits : 0);
  const bool use_fl_order = plan.delta && fl_order_possible;
  const T* source = plan.delta ? scratch : values;
  T grid[sizeof(T) == 4 ? fastlanes::kBlockSize : 1];
  if constexpr (sizeof(T) == 4) {
    if (use_fl_order) {
      fastlanes::Transpose(reinterpret_cast<const uint32_t*>(scratch),
                           reinterpret_cast<uint32_t*>(grid));
      source = grid;
    }
  }

  PforEncodedVector<T> result;
  result.mutable_info() = PforVectorInfo<T>(plan.frame_of_reference, plan.bit_width,
                                            plan.num_exceptions, plan.delta);
  result.set_start_value(plan.start_value);
  if (use_fl_order) {
    for (int lane = 1; lane < fastlanes::kLanes; ++lane) {
      result.mutable_lane_bases().push_back(values[fastlanes::RunStart(lane) - 1]);
    }
  }

  // Subtract the frame and collect the exceptions. The subtraction wraps, so a
  // value below a frame above the minimum fails the same mask test as one above
  // the window.
  auto* residuals = reinterpret_cast<UnsignedT*>(use_fl_order ? grid : scratch);
  const auto unsigned_frame = static_cast<UnsignedT>(plan.frame_of_reference);
  const uint8_t bit_width = plan.bit_width;

  if (plan.num_exceptions > 0) {
    result.mutable_exception_positions().reserve(plan.num_exceptions);
    result.mutable_exception_values().reserve(plan.num_exceptions);

    const UnsignedT mask = (bit_width >= PforTypeTraits<T>::kMaxBitWidth)
                               ? static_cast<UnsignedT>(-1)
                               : (static_cast<UnsignedT>(1) << bit_width) - 1;

    for (int32_t i = 0; i < num_elements; ++i) {
      const T value = source[i];
      UnsignedT residual = static_cast<UnsignedT>(value) - unsigned_frame;
      if (residual > mask) {
        result.mutable_exception_positions().push_back(
            static_cast<PforConstants::PositionType>(i));
        // In a delta vector the exception is a difference.
        result.mutable_exception_values().push_back(value);
        residual = 0;
      }
      residuals[i] = residual;
    }
  } else {
    for (int32_t i = 0; i < num_elements; ++i) {
      residuals[i] = static_cast<UnsignedT>(source[i]) - unsigned_frame;
    }
  }

  if (bit_width > 0) {
    int64_t packed_size =
        bit_util::BytesForBits(static_cast<int64_t>(num_elements) * bit_width);
    result.mutable_packed_values().resize(static_cast<size_t>(packed_size), 0);

    if (use_fl_order) {
      // Both layouts take 128 * bit_width bytes for a full block.
      if constexpr (sizeof(T) == 4) {
        uint8_t* packed = result.mutable_packed_values().data();
        fastlanes::PackBlock(bit_width, reinterpret_cast<const uint32_t*>(residuals),
                             packed);
        ContainerWords::StoreLittleEndian(packed, bit_width);
      }
    } else {
      bit_util::BitWriter writer(result.mutable_packed_values().data(),
                                 static_cast<int>(packed_size));
      for (int32_t i = 0; i < num_elements; ++i) {
        writer.PutValue(static_cast<uint64_t>(residuals[i]), bit_width);
      }
      writer.Flush();
    }
  }

  return result;
}

template <typename T>
Result<int64_t> PforCompression<T>::DecodeVector(std::span<const uint8_t> data,
                                                 int32_t num_elements, T* values,
                                                 PackingMode packing_mode) {
  ARROW_ASSIGN_OR_RAISE(auto info, PforVectorInfo<T>::Load(data));
  const bool use_fl_order =
      FastLanesApplies<T>(packing_mode, info.is_delta(), num_elements);
  // The lane bases of an FL_ORDER vector follow its start value.
  const int64_t info_bytes =
      info.stored_bytes() +
      (use_fl_order ? PforConstants::kStoredLaneBases * static_cast<int64_t>(sizeof(T))
                    : 0);
  if (info_bytes > static_cast<int64_t>(data.size())) {
    return Status::Invalid("PFOR vector needs ", info_bytes,
                           " bytes of metadata but only ", data.size(), " remain");
  }
  const uint8_t* read_ptr = data.data() + PforVectorInfo<T>::kStoredSize;

  T start_value = 0;
  if (info.is_delta()) {
    start_value = bit_util::FromLittleEndian(util::SafeLoadAs<T>(read_ptr));
    read_ptr += sizeof(T);
  }
  uint32_t lane_bases[fastlanes::kLanes] = {};
  if (use_fl_order) {
    lane_bases[0] = static_cast<uint32_t>(start_value);
    for (int lane = 1; lane < fastlanes::kLanes; ++lane) {
      lane_bases[lane] = static_cast<uint32_t>(
          bit_util::FromLittleEndian(util::SafeLoadAs<T>(read_ptr)));
      read_ptr += sizeof(T);
    }
  }

  // Check the header's counts against `values` and `data` before using them.
  if (info.num_exceptions() > num_elements) {
    return Status::Invalid("PFOR vector has ", info.num_exceptions(),
                           " exceptions but only ", num_elements, " elements");
  }
  const int64_t packed_bytes =
      bit_util::BytesForBits(static_cast<int64_t>(num_elements) * info.bit_width());
  const int64_t exception_bytes =
      info.num_exceptions() *
      (static_cast<int64_t>(sizeof(PforConstants::PositionType)) + sizeof(T));
  if (info_bytes + packed_bytes + exception_bytes > static_cast<int64_t>(data.size())) {
    return Status::Invalid("PFOR vector needs ",
                           info_bytes + packed_bytes + exception_bytes,
                           " bytes but only ", data.size(), " remain");
  }

  // The exceptions follow the packed values. Bounds-check the positions with a
  // max reduction first, which vectorizes; a check inside the patch loop would
  // not.
  const PforConstants::ExceptionCountType num_exceptions = info.num_exceptions();
  const uint8_t* positions_ptr = read_ptr + packed_bytes;
  const uint8_t* exception_values_ptr =
      positions_ptr + num_exceptions * sizeof(PforConstants::PositionType);
  auto position_at = [&](PforConstants::ExceptionCountType i) {
    return bit_util::FromLittleEndian(util::SafeLoadAs<PforConstants::PositionType>(
        positions_ptr + i * sizeof(PforConstants::PositionType)));
  };
  auto exception_at = [&](PforConstants::ExceptionCountType i) {
    return bit_util::FromLittleEndian(
        util::SafeLoadAs<T>(exception_values_ptr + i * sizeof(T)));
  };
  PforConstants::PositionType max_position = 0;
  bool positions_increase = true;
  for (PforConstants::ExceptionCountType i = 0; i < num_exceptions; ++i) {
    max_position = std::max(max_position, position_at(i));
    if (i > 0) positions_increase &= position_at(i) > position_at(i - 1);
  }
  if (num_exceptions > 0 && max_position >= num_elements) {
    return Status::Invalid("PFOR exception position ", max_position,
                           " is outside a vector of ", num_elements, " elements");
  }

  const int64_t vector_bytes = info_bytes + packed_bytes + exception_bytes;

  // An FL_ORDER vector whose exception positions increase, as a writer's do, is
  // decoded in one pass as if each exception were the residual in its slot, and
  // each exception then corrects the rest of its lane's run by the difference.
  if constexpr (sizeof(T) == 4) {
    if (use_fl_order && positions_increase) {
      const auto unsigned_for = static_cast<uint32_t>(info.frame_of_reference());
      auto* out = reinterpret_cast<uint32_t*>(values);
      ContainerWords words;
      const uint8_t* container = nullptr;
      if (info.bit_width() > 0) {
        container = words.Native(read_ptr, info.bit_width());
        fastlanes::FusedDecode(info.bit_width(), container, unsigned_for, lane_bases,
                               out);
      } else {
        // Every difference is the frame.
        for (int lane = 0; lane < fastlanes::kLanes; ++lane) {
          uint32_t* run = out + fastlanes::RunStart(lane);
          for (int k = 0; k < fastlanes::kRows; ++k) {
            run[k] = lane_bases[lane] + static_cast<uint32_t>(k + 1) * unsigned_for;
          }
        }
      }
      for (PforConstants::ExceptionCountType i = 0; i < num_exceptions; ++i) {
        const int position = position_at(i);
        const uint32_t residual =
            info.bit_width() > 0
                ? fastlanes::ValueAt(container, info.bit_width(), position)
                : 0;
        const uint32_t correction =
            static_cast<uint32_t>(exception_at(i)) - (residual + unsigned_for);
        // The whole run is visited, so the loop has a fixed length and vectorizes.
        const int run_start = fastlanes::RunStart(position % fastlanes::kLanes);
        const int step = fastlanes::FileIndex(position) - run_start;
        uint32_t* run = out + run_start;
        for (int k = 0; k < fastlanes::kRows; ++k) {
          run[k] += k >= step ? correction : 0;
        }
      }
      return vector_bytes;
    }
  }

  // Any other FL_ORDER vector is unpacked and patched in `grid`, then summed
  // into `values` in file order.
  T grid[sizeof(T) == 4 ? fastlanes::kBlockSize : 1];
  T* work = use_fl_order ? grid : values;

  // Width 0 without exceptions. An FL_ORDER vector takes the general path, since
  // each lane starts from its own base.
  if (info.bit_width() == 0 && num_exceptions == 0 && !use_fl_order) {
    if (info.is_delta()) {
      // Every difference, slot 0's included, is the frame, so value i is
      // start + (i + 1) * frame. The encoder writes such a vector only with frame
      // 0, but any frame must decode this way.
      const auto step = static_cast<UnsignedT>(info.frame_of_reference());
      auto acc = static_cast<UnsignedT>(start_value);
      for (int32_t i = 0; i < num_elements; ++i) {
        acc += step;
        std::memcpy(&values[i], &acc, sizeof(T));
      }
    } else {
      std::fill(values, values + num_elements, info.frame_of_reference());
    }
    return info_bytes;
  }

  if (info.bit_width() > 0) {
    const auto unsigned_for = static_cast<UnsignedT>(info.frame_of_reference());

    // The SIMD unpackers load whole windows, so they get the page bytes after
    // this vector's header as their read bound: `data` runs to the end of the
    // page. The bound starts at `info_bytes`, after the variable header fields.
    const auto readable_bytes = static_cast<int>(std::min<int64_t>(
        static_cast<int64_t>(data.size()) - info_bytes, std::numeric_limits<int>::max()));

    if (use_fl_order) {
      if constexpr (sizeof(T) == 4) {
        ContainerWords words;
        fastlanes::UnpackBlock(info.bit_width(), words.Native(read_ptr, info.bit_width()),
                               reinterpret_cast<uint32_t*>(work), unsigned_for);
      }
    } else if (unsigned_for == 0) {
      // Frame 0: unpack into the output, whose bits are the same as UnsignedT's.
      arrow::internal::unpack(
          read_ptr, reinterpret_cast<UnsignedT*>(values),
          arrow::internal::UnpackOptions{static_cast<int>(num_elements), info.bit_width(),
                                         /*bit_offset=*/0, readable_bytes});
    } else {
      // The frame is added modulo 2^bits.
      arrow::internal::unpack_bias(
          read_ptr, reinterpret_cast<UnsignedT*>(values),
          arrow::internal::UnpackOptions{static_cast<int>(num_elements), info.bit_width(),
                                         /*bit_offset=*/0, readable_bytes},
          unsigned_for);
    }
  } else {
    // Width 0 with exceptions, or an FL_ORDER vector at width 0.
    std::fill(work, work + num_elements, info.frame_of_reference());
  }

  for (PforConstants::ExceptionCountType i = 0; i < num_exceptions; ++i) {
    work[static_cast<size_t>(position_at(i))] = exception_at(i);
  }

  // A delta vector is summed after the patch, since its exceptions are
  // differences. The sum wraps in the unsigned type, as the encoder's
  // differences did.
  if (use_fl_order) {
    if constexpr (sizeof(T) == 4) {
      fastlanes::PrefixSumAndUntranspose(reinterpret_cast<uint32_t*>(work), lane_bases,
                                         reinterpret_cast<uint32_t*>(values));
    }
  } else if (info.is_delta()) {
    auto acc = static_cast<UnsignedT>(start_value);
    for (int32_t i = 0; i < num_elements; ++i) {
      acc += static_cast<UnsignedT>(values[i]);
      std::memcpy(&values[i], &acc, sizeof(T));
    }
  }

  return vector_bytes;
}

template <typename T>
int64_t PforCompression<T>::SerializedVectorSize(const PforEncodedVector<T>& vec,
                                                 int32_t num_elements) {
  int64_t size = vec.info().stored_bytes();
  if (vec.info().bit_width() > 0) {
    size += bit_util::BytesForBits(static_cast<int64_t>(num_elements) *
                                   vec.info().bit_width());
  }
  size += static_cast<int64_t>(vec.lane_bases().size() * sizeof(T));
  size += vec.info().num_exceptions() *
          static_cast<int64_t>(sizeof(PforConstants::PositionType));
  size += vec.info().num_exceptions() * static_cast<int64_t>(sizeof(T));
  return size;
}

template <typename T>
Result<int64_t> PforCompression<T>::SerializeVector(const PforEncodedVector<T>& vec,
                                                    int32_t num_elements,
                                                    std::span<uint8_t> dest) {
  const int64_t needed = SerializedVectorSize(vec, num_elements);
  if (static_cast<int64_t>(dest.size()) < needed) {
    return Status::Invalid("PFOR vector needs ", needed, " bytes to serialize but only ",
                           dest.size(), " remain");
  }

  // `needed` is computed from bit_width and num_exceptions, while the copies
  // below take their lengths from the sections themselves, so a vector whose
  // info disagrees with its sections would write past `needed` bytes.
  const int64_t expected_packed_bytes =
      vec.info().bit_width() > 0
          ? bit_util::BytesForBits(static_cast<int64_t>(num_elements) *
                                   vec.info().bit_width())
          : 0;
  if (static_cast<int64_t>(vec.packed_values().size()) != expected_packed_bytes) {
    return Status::Invalid("PFOR vector has ", vec.packed_values().size(),
                           " packed bytes but bit_width ",
                           static_cast<int>(vec.info().bit_width()), " over ",
                           num_elements, " elements needs ", expected_packed_bytes);
  }
  if (vec.exception_positions().size() != vec.info().num_exceptions() ||
      vec.exception_values().size() != vec.info().num_exceptions()) {
    return Status::Invalid("PFOR vector claims ", vec.info().num_exceptions(),
                           " exceptions but carries ", vec.exception_positions().size(),
                           " positions and ", vec.exception_values().size(), " values");
  }

  uint8_t* write_ptr = dest.data();

  vec.info().Store(std::span<uint8_t>(write_ptr, PforVectorInfo<T>::kStoredSize));
  write_ptr += PforVectorInfo<T>::kStoredSize;

  if (vec.info().is_delta()) {
    util::SafeStore(write_ptr, bit_util::ToLittleEndian(vec.start_value()));
    write_ptr += sizeof(T);
    for (const T base : vec.lane_bases()) {
      util::SafeStore(write_ptr, bit_util::ToLittleEndian(base));
      write_ptr += sizeof(T);
    }
  }

  if (vec.info().bit_width() > 0) {
    std::memcpy(write_ptr, vec.packed_values().data(), vec.packed_values().size());
    write_ptr += vec.packed_values().size();
  }

  if (vec.info().num_exceptions() > 0) {
    StoreLittleEndianArray(vec.exception_positions().data(), vec.info().num_exceptions(),
                           write_ptr);
    write_ptr += vec.info().num_exceptions() * sizeof(PforConstants::PositionType);

    StoreLittleEndianArray(vec.exception_values().data(), vec.info().num_exceptions(),
                           write_ptr);
    write_ptr += vec.info().num_exceptions() * sizeof(T);
  }

  return static_cast<int64_t>(write_ptr - dest.data());
}

// Explicit template instantiations
template class PforCompression<int32_t>;
template class PforCompression<int64_t>;

}  // namespace arrow::util::pfor
