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

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "arrow/testing/gtest_util.h"
#include "arrow/util/endian.h"
#include "arrow/util/fastlanes/fastlanes_order_internal.h"
#include "arrow/util/logging.h"
#include "arrow/util/pfor/pfor_internal.h"
#include "arrow/util/pfor/pfor_plan_internal.h"
#include "arrow/util/pfor/pfor_wrapper_internal.h"
#include "arrow/util/ubsan.h"

namespace arrow::util::pfor {

// ----------------------------------------------------------------------
// Test fixture
//
// PFOR is instantiated for int32_t and int64_t, and the two differ in the
// widths of the frame of reference, the packed residuals and the exception values,
// so nearly every test here belongs to both. The helpers hide the width
// arithmetic; tests that poke at particular byte offsets derive them from
// sizeof(T) and kStoredSize rather than writing them out.

template <typename T>
class PforTest : public ::testing::Test {
 protected:
  using UnsignedT = typename PforTypeTraits<T>::UnsignedType;

  /// Encode, serialize and decode a single vector, checking that it round-trips.
  ///
  /// \param[out] encoded_out the encoded form, for tests that assert on its
  ///             metadata; may be null
  void RoundTripVector(const std::vector<T>& values,
                       PforEncodedVector<T>* encoded_out = nullptr) {
    const auto num_elements = static_cast<int32_t>(values.size());
    auto encoded = PforCompression<T>::EncodeVector(values.data(), num_elements);

    const int64_t needed =
        PforCompression<T>::SerializedVectorSize(encoded, num_elements);
    std::vector<uint8_t> buffer(needed);
    ASSERT_OK_AND_ASSIGN(const int64_t written, PforCompression<T>::SerializeVector(
                                                    encoded, num_elements, buffer));
    ASSERT_EQ(needed, written);

    std::vector<T> decoded(values.size());
    ASSERT_OK(PforCompression<T>::DecodeVector(buffer, num_elements, decoded.data(),
                                               PackingMode::kForBitPack));
    ASSERT_EQ(values, decoded);

    if (encoded_out != nullptr) {
      *encoded_out = std::move(encoded);
    }
  }

  /// Encode and decode a whole page, checking that it round-trips and stays
  /// inside the bound the encoder allocates from.
  ///
  /// \param[out] comp_size_out the compressed size, for tests that assert on
  ///             the compression ratio; may be null
  void RoundTripPage(const std::vector<T>& values, int64_t* comp_size_out = nullptr) {
    const auto num_values = static_cast<int32_t>(values.size());
    ASSERT_OK_AND_ASSIGN(const int64_t max_size,
                         PforWrapper<T>::GetMaxCompressedSize(num_values));
    std::vector<uint8_t> compressed(max_size);
    int64_t comp_size = max_size;
    ASSERT_OK(
        PforWrapper<T>::Encode(values.data(), num_values, compressed.data(), &comp_size));
    ASSERT_GT(comp_size, 0);
    ASSERT_LE(comp_size, max_size);

    std::vector<T> decoded(values.size());
    ASSERT_OK(
        PforWrapper<T>::Decode(compressed.data(), comp_size, num_values, decoded.data()));
    ASSERT_EQ(values, decoded);

    if (comp_size_out != nullptr) {
      *comp_size_out = comp_size;
    }
  }

  /// Offset of the first vector in a single-vector page: header, then the
  /// one-entry offset array.
  static constexpr int64_t kFirstVectorOffset =
      PforConstants::kHeaderSize +
      static_cast<int64_t>(sizeof(PforConstants::OffsetType));

  /// Offsets of the PforVectorInfo fields, relative to the start of a vector.
  static constexpr int64_t kBitWidthOffset = static_cast<int64_t>(sizeof(T));
  static constexpr int64_t kNumExceptionsOffset = kBitWidthOffset + 1;

  static std::vector<T> RandomValues(int32_t num_values, T min, T max, uint32_t seed) {
    std::vector<T> values(num_values);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<T> dist(min, max);
    for (auto& v : values) v = dist(rng);
    return values;
  }
};

using PforTypes = ::testing::Types<int32_t, int64_t>;
TYPED_TEST_SUITE(PforTest, PforTypes);

namespace {

void StoreLE32(uint8_t* dest, uint32_t value) {
  for (int i = 0; i < 4; ++i) {
    dest[i] = static_cast<uint8_t>(value >> (8 * i));
  }
}

/// Encode `values` and return the compressed bytes, sized exactly.
template <typename T>
std::vector<uint8_t> EncodePage(const std::vector<T>& values,
                                const PforEncodeOptions& options = {}) {
  const auto num_values = static_cast<int32_t>(values.size());
  int64_t comp_size = PforWrapper<T>::GetMaxCompressedSize(num_values).ValueOrDie();
  std::vector<uint8_t> compressed(comp_size);
  ARROW_CHECK_OK(PforWrapper<T>::Encode(values.data(), num_values, compressed.data(),
                                        &comp_size, options));
  compressed.resize(comp_size);
  return compressed;
}

/// The stored size of the vector a plan describes: the fixed vector header, the
/// planned sections other than the packed values, and the packed values rounded
/// up to a whole byte.
template <typename T>
int64_t PlannedVectorBytes(const PforVectorPlan<T>& plan, int32_t num_elements) {
  const int64_t packed_bits = static_cast<int64_t>(num_elements) * plan.bit_width;
  return PforVectorInfo<T>::kStoredSize + (plan.cost_bits - packed_bits) / 8 +
         (packed_bits + 7) / 8;
}

}  // namespace

// ----------------------------------------------------------------------
// Constants Tests

TEST(PforConstantsTest, VectorInfoSizesMatchTheWireLayout) {
  EXPECT_EQ(PforTypeTraits<int32_t>::kVectorInfoSize, 7);
  EXPECT_EQ(PforTypeTraits<int64_t>::kVectorInfoSize, 11);
}

// ----------------------------------------------------------------------
// BitsRequired Tests

TYPED_TEST(PforTest, BitsRequiredCountsSignificantBits) {
  using T = TypeParam;
  using UnsignedT = typename PforTypeTraits<T>::UnsignedType;

  EXPECT_EQ(PforTypeTraits<T>::BitsRequired(0), 0);
  EXPECT_EQ(PforTypeTraits<T>::BitsRequired(1), 1);
  EXPECT_EQ(PforTypeTraits<T>::BitsRequired(2), 2);
  EXPECT_EQ(PforTypeTraits<T>::BitsRequired(3), 2);
  EXPECT_EQ(PforTypeTraits<T>::BitsRequired(255), 8);
  EXPECT_EQ(PforTypeTraits<T>::BitsRequired(256), 9);
  EXPECT_EQ(PforTypeTraits<T>::BitsRequired(std::numeric_limits<UnsignedT>::max()),
            PforTypeTraits<T>::kMaxBitWidth);
}

// ----------------------------------------------------------------------
// VectorInfo Serialization Tests

TYPED_TEST(PforTest, VectorInfoRoundTrip) {
  using T = TypeParam;
  PforVectorInfo<T> info(-42, 17, 300);

  std::vector<uint8_t> buf(PforVectorInfo<T>::kStoredSize);
  info.Store(buf);
  ASSERT_OK_AND_ASSIGN(auto loaded, PforVectorInfo<T>::Load(buf));

  EXPECT_EQ(loaded.frame_of_reference(), -42);
  EXPECT_EQ(loaded.bit_width(), 17);
  EXPECT_EQ(loaded.num_exceptions(), 300);
}

// The extremes of every field at once: the widest frame of reference the type
// can hold and the full bit width, which the width field must hold up to 64.
TYPED_TEST(PforTest, VectorInfoRoundTripAtFieldExtremes) {
  using T = TypeParam;
  constexpr T kFrameOfReference = std::numeric_limits<T>::min();
  PforVectorInfo<T> info(kFrameOfReference, PforTypeTraits<T>::kMaxBitWidth, 30000);

  std::vector<uint8_t> buf(PforVectorInfo<T>::kStoredSize);
  info.Store(buf);
  ASSERT_OK_AND_ASSIGN(auto loaded, PforVectorInfo<T>::Load(buf));

  EXPECT_EQ(loaded.frame_of_reference(), kFrameOfReference);
  EXPECT_EQ(loaded.bit_width(), PforTypeTraits<T>::kMaxBitWidth);
  EXPECT_EQ(loaded.num_exceptions(), 30000);
}

// Every element of a maximum-size vector can be an exception, so the count has
// to reach kMaxVectorSize.
TYPED_TEST(PforTest, VectorInfoNumExceptionsAtMaxVectorSize) {
  using T = TypeParam;
  PforVectorInfo<T> info(0, 3, PforConstants::kMaxVectorSize);

  std::vector<uint8_t> buf(PforVectorInfo<T>::kStoredSize);
  info.Store(buf);
  ASSERT_OK_AND_ASSIGN(auto loaded, PforVectorInfo<T>::Load(buf));

  EXPECT_EQ(loaded.num_exceptions(), PforConstants::kMaxVectorSize);
}

TYPED_TEST(PforTest, VectorInfoRejectsNumExceptionsAboveMaxVectorSize) {
  using T = TypeParam;
  // [FOR] [bit_width 1B] [num_exceptions 2B], with a count no vector can have.
  std::vector<uint8_t> buf(PforVectorInfo<T>::kStoredSize, 0);
  buf[TestFixture::kBitWidthOffset] = 3;
  buf[TestFixture::kNumExceptionsOffset] = 0xFF;
  buf[TestFixture::kNumExceptionsOffset + 1] = 0xFF;
  ASSERT_RAISES(Invalid, PforVectorInfo<T>::Load(buf));
}

TYPED_TEST(PforTest, VectorInfoRejectsAWidthAboveTheType) {
  using T = TypeParam;
  std::vector<uint8_t> buf(PforVectorInfo<T>::kStoredSize, 0);
  buf[TestFixture::kBitWidthOffset] = PforTypeTraits<T>::kMaxBitWidth + 1;
  ASSERT_RAISES(Invalid, PforVectorInfo<T>::Load(buf));
}

TYPED_TEST(PforTest, VectorInfoRejectsUndersizedBuffer) {
  using T = TypeParam;
  std::vector<uint8_t> buf(PforVectorInfo<T>::kStoredSize - 1, 0);
  ASSERT_RAISES(Invalid, PforVectorInfo<T>::Load(buf));
}

// ----------------------------------------------------------------------
// Cost Model Tests

// The cost model's choice of width for `residuals`, taken from a frame of zero.
template <typename T>
BitWidthResult BestWidthForResiduals(const std::vector<T>& residuals) {
  const auto n = static_cast<int32_t>(residuals.size());
  std::array<int32_t, 65> histogram{};
  BuildResidualHistogram<T>(residuals.data(), n, T{0}, &histogram);
  int64_t cost_bits = 0;
  return BestWidthFromHistogram<T>(histogram, n, &cost_bits);
}

TYPED_TEST(PforTest, CostModelPacksIdenticalResidualsAtWidthZero) {
  using T = TypeParam;
  std::vector<T> residuals(100, 0);
  auto result = BestWidthForResiduals<T>(residuals);
  EXPECT_EQ(result.bit_width, 0);
  EXPECT_EQ(result.num_exceptions, 0);
}

TYPED_TEST(PforTest, CostModelPatchesASingleOutlier) {
  using T = TypeParam;
  std::vector<T> residuals(100, 5);
  residuals[50] = 50000;
  auto result = BestWidthForResiduals<T>(residuals);
  // An exception costs a 16-bit position plus a full-width value, so at
  // bit_width=3 the vector costs 100*3 + 1*(16 + 8*sizeof(T)) bits, against
  // 100*16 at bit_width=16. Patching the one outlier wins for both widths of T.
  EXPECT_EQ(result.bit_width, 3);
  EXPECT_EQ(result.num_exceptions, 1);
}

TYPED_TEST(PforTest, CostModelTakesNoExceptionsInANarrowRange) {
  using T = TypeParam;
  std::vector<T> residuals(100);
  for (int32_t i = 0; i < 100; ++i) residuals[i] = i * 2;
  auto result = BestWidthForResiduals<T>(residuals);
  EXPECT_EQ(result.num_exceptions, 0);
  EXPECT_LE(result.bit_width, 8);
}

// The plan's cost prices every section of the stored vector except the fixed
// vector header and the page's offset entry, which every plan pays equally. The
// packed bits round up to a whole byte when stored.
TYPED_TEST(PforTest, PlannedSizeMatchesEncodedSize) {
  using T = TypeParam;
  constexpr int32_t kN = static_cast<int32_t>(PforConstants::kPforVectorSize);
  std::vector<std::vector<T>> inputs;
  inputs.emplace_back(kN, static_cast<T>(42));
  inputs.emplace_back(kN);
  std::iota(inputs.back().begin(), inputs.back().end(), static_cast<T>(1000));
  inputs.push_back(this->RandomValues(kN, 0, 1000, 7));
  inputs.push_back(this->RandomValues(kN, 100, 163, 9));
  inputs.back().front() = 0;
  inputs.back().back() = 1'000'000;
  inputs.push_back(this->RandomValues(kN, std::numeric_limits<T>::min(),
                                      std::numeric_limits<T>::max(), 3));
  inputs.push_back(std::vector<T>{5, 9, 2});

  for (size_t i = 0; i < inputs.size(); ++i) {
    SCOPED_TRACE("input " + std::to_string(i));
    const std::vector<T>& values = inputs[i];
    const auto n = static_cast<int32_t>(values.size());
    std::vector<T> scratch(n);
    const PforVectorPlan<T> plan =
        ChooseVectorPlan<T>(values.data(), n, scratch.data(), /*delta_enabled=*/true);
    ASSERT_EQ((plan.cost_bits - static_cast<int64_t>(n) * plan.bit_width) % 8, 0);

    const auto encoded = PforCompression<T>::EncodeVector(values.data(), n);
    EXPECT_EQ(encoded.info().is_delta(), plan.delta);
    EXPECT_EQ(encoded.info().bit_width(), plan.bit_width);
    EXPECT_EQ(PlannedVectorBytes(plan, n),
              PforCompression<T>::SerializedVectorSize(encoded, n));
  }
}

// ----------------------------------------------------------------------
// Vector Encode/Decode Round-Trip Tests

// An ascending run takes the delta mode: the packed stream holds the
// differences, all of them 1, and the first value travels separately.
TYPED_TEST(PforTest, AscendingRunTakesTheDeltaMode) {
  using T = TypeParam;
  std::vector<T> values(64);
  std::iota(values.begin(), values.end(), 100);

  PforEncodedVector<T> encoded;
  this->RoundTripVector(values, &encoded);
  EXPECT_TRUE(encoded.info().is_delta());
  EXPECT_EQ(encoded.start_value(), 100);
}

// Values in a narrow range with unpredictable differences are cheaper to pack
// as they are, with the minimum as the frame and nothing patched.
TYPED_TEST(PforTest, VectorOfUnorderedValuesIsNotDelta) {
  using T = TypeParam;
  std::vector<T> values = this->RandomValues(64, 100, 163, 11);

  PforEncodedVector<T> encoded;
  this->RoundTripVector(values, &encoded);
  EXPECT_FALSE(encoded.info().is_delta());
  EXPECT_EQ(encoded.info().frame_of_reference(),
            *std::min_element(values.begin(), values.end()));
  EXPECT_EQ(encoded.info().num_exceptions(), 0);
}

// One value repeated, then a jump to another: the plain plan packs at width 0
// and patches every value after the jump, while the differences are all 0 but
// one and the delta plan patches only the jump.
TYPED_TEST(PforTest, WidthZeroVectorWithExceptionsTakesTheDeltaMode) {
  using T = TypeParam;
  constexpr int32_t kN = static_cast<int32_t>(PforConstants::kPforVectorSize);
  std::vector<T> values(kN, 0);
  std::fill(values.begin() + 1000, values.end(), static_cast<T>(1'000'000'000));
  std::vector<T> scratch(kN);

  const PforVectorPlan<T> plain =
      ChooseVectorPlan<T>(values.data(), kN, scratch.data(), /*delta_enabled=*/false);
  EXPECT_FALSE(plain.delta);
  EXPECT_EQ(plain.bit_width, 0);
  EXPECT_EQ(plain.num_exceptions, 24);

  const PforVectorPlan<T> plan =
      ChooseVectorPlan<T>(values.data(), kN, scratch.data(), /*delta_enabled=*/true);
  EXPECT_TRUE(plan.delta);
  EXPECT_EQ(plan.bit_width, 0);
  EXPECT_EQ(plan.num_exceptions, 1);
  EXPECT_LT(plan.cost_bits, plain.cost_bits);

  PforEncodedVector<T> encoded;
  this->RoundTripVector(values, &encoded);
  EXPECT_TRUE(encoded.info().is_delta());
}

TYPED_TEST(PforTest, OutlierBecomesAnException) {
  using T = TypeParam;
  std::vector<T> values = {100, 102, 101, 103, 100, 99, 50000, 104};

  PforEncodedVector<T> encoded;
  this->RoundTripVector(values, &encoded);
  EXPECT_EQ(encoded.info().frame_of_reference(), 99);
  EXPECT_GT(encoded.info().num_exceptions(), 0);
}

TYPED_TEST(PforTest, IdenticalValuesPackAtWidthZero) {
  using T = TypeParam;
  std::vector<T> values(100, 42);

  PforEncodedVector<T> encoded;
  this->RoundTripVector(values, &encoded);
  EXPECT_EQ(encoded.info().bit_width(), 0);
  EXPECT_EQ(encoded.info().num_exceptions(), 0);
}

TYPED_TEST(PforTest, NegativeValuesTakeTheirMinimumAsTheFrame) {
  using T = TypeParam;
  std::vector<T> values = {-100, -50, -200, -1, -150};

  PforEncodedVector<T> encoded;
  this->RoundTripVector(values, &encoded);
  EXPECT_EQ(encoded.info().frame_of_reference(), -200);
}

// The frame of reference is subtracted in the unsigned domain, so a vector
// spanning the whole range of T has residuals that only wrap to the right answer.
TYPED_TEST(PforTest, VectorSpanningTheTypeRangeRoundTrips) {
  using T = TypeParam;
  std::vector<T> values = {std::numeric_limits<T>::min(), std::numeric_limits<T>::max(),
                           0, -1, 1};
  this->RoundTripVector(values);
}

// ----------------------------------------------------------------------
// Page-Level Wrapper Tests

TYPED_TEST(PforTest, SmallPageRoundTrips) { this->RoundTripPage({10, 20, 30, 40, 50}); }

TYPED_TEST(PforTest, PageOfExactlyOneVectorRoundTrips) {
  using T = TypeParam;
  std::vector<T> values(PforConstants::kPforVectorSize);
  std::iota(values.begin(), values.end(), 0);
  this->RoundTripPage(values);
}

TYPED_TEST(PforTest, PageOfSeveralVectorsRoundTrips) {
  this->RoundTripPage(TestFixture::RandomValues(2560, 0, 1000, /*seed=*/42));
}

TYPED_TEST(PforTest, PageWithOutliersRoundTrips) {
  using T = TypeParam;
  std::vector<T> values(1024, 100);
  values[0] = -999999;
  values[100] = 888888;
  values[500] = 777777;
  values[1023] = -123456;
  this->RoundTripPage(values);
}

TYPED_TEST(PforTest, PageWithAPartialLastVectorRoundTrips) {
  using T = TypeParam;
  auto values = TestFixture::RandomValues(3000, 0, 100000, /*seed=*/123);
  values[0] = std::numeric_limits<T>::max() / 2;
  values[1500] = std::numeric_limits<T>::min() / 2;
  this->RoundTripPage(values);
}

TYPED_TEST(PforTest, SingleElementPageRoundTrips) {
  using T = TypeParam;
  this->RoundTripPage(std::vector<T>{42});
}

TYPED_TEST(PforTest, AllZeroPageHoldsOnlyTheHeaders) {
  using T = TypeParam;
  std::vector<T> values(1024, 0);
  int64_t comp_size = 0;
  this->RoundTripPage(values, &comp_size);
  // bit_width is 0, so the page is header, offset array and vector info only.
  EXPECT_LT(comp_size, 100);
}

TYPED_TEST(PforTest, LargeRandomPageRoundTrips) {
  using T = TypeParam;
  this->RoundTripPage(TestFixture::RandomValues(10000, std::numeric_limits<T>::min(),
                                                std::numeric_limits<T>::max(),
                                                /*seed=*/99));
}

// Covers the zero-frame path (bit_width > 0 with frame_of_reference == 0),
// where decode unpacks without adding a frame. Value 0 sets the minimum, and so
// the frame, to 0; the range needs bit_width > 0; the outliers become
// exceptions patched on that path; and the page has several vectors.
TYPED_TEST(PforTest, PageWithAZeroFrameAndExceptionsRoundTrips) {
  auto values = TestFixture::RandomValues(3000, 0, 500, /*seed=*/2024);
  values[0] = 0;
  values[100] = 1'000'000;
  values[1500] = 999'999;
  values[2999] = 500'000;
  this->RoundTripPage(values);
}

// ----------------------------------------------------------------------
// Encode Argument Validation

TYPED_TEST(PforTest, EncodeZeroValuesWritesABareHeader) {
  using T = TypeParam;
  // An all-null page holds no values, and the reader still has to be able to load
  // a header from it, so zero values encodes to the header and nothing else. The
  // pointer is null because the buffer the values would come from is empty.
  std::vector<uint8_t> compressed(64);
  int64_t comp_size = 64;
  ASSERT_OK(PforWrapper<T>::Encode(nullptr, 0, compressed.data(), &comp_size));
  ASSERT_EQ(PforConstants::kHeaderSize, comp_size);

  ASSERT_OK_AND_ASSIGN(const auto reader,
                       PforWrapper<T>::VectorReader::Open(std::span<const uint8_t>(
                           compressed.data(), static_cast<size_t>(comp_size))));
  ASSERT_EQ(0, reader.num_elements());
  ASSERT_OK(PforWrapper<T>::Decode(compressed.data(), comp_size, 0, nullptr));
}

TYPED_TEST(PforTest, EncodeRejectsNegativeCount) {
  using T = TypeParam;
  std::vector<T> values = {1, 2, 3};
  std::vector<uint8_t> compressed(64);
  int64_t comp_size = 64;
  ASSERT_RAISES(Invalid,
                PforWrapper<T>::Encode(values.data(), -1, compressed.data(), &comp_size));
}

TYPED_TEST(PforTest, EncodeRejectsNullInputWithValuesToEncode) {
  using T = TypeParam;
  std::vector<uint8_t> compressed(64);
  int64_t comp_size = 64;
  ASSERT_RAISES(Invalid,
                PforWrapper<T>::Encode(nullptr, 3, compressed.data(), &comp_size));
}

TYPED_TEST(PforTest, DecodeRejectsNullOutputWithValuesToDecode) {
  using T = TypeParam;
  const std::vector<T> values = {1, 2, 3};
  ASSERT_OK_AND_ASSIGN(int64_t comp_size, PforWrapper<T>::GetMaxCompressedSize(3));
  std::vector<uint8_t> compressed(static_cast<size_t>(comp_size));
  ASSERT_OK(PforWrapper<T>::Encode(values.data(), 3, compressed.data(), &comp_size));
  ASSERT_RAISES(Invalid,
                PforWrapper<T>::Decode(compressed.data(), comp_size, 3, nullptr));
}

// ----------------------------------------------------------------------
// Compression Ratio Test

TYPED_TEST(PforTest, ClusteredDataCompresses) {
  using T = TypeParam;
  auto values = TestFixture::RandomValues(1024, 1000, 1255, /*seed=*/42);
  values[500] = 999999;

  int64_t comp_size = 0;
  this->RoundTripPage(values, &comp_size);

  const size_t plain_size = 1024 * sizeof(T);
  EXPECT_LT(comp_size, static_cast<int64_t>(plain_size / 2));
}

// ----------------------------------------------------------------------
// Corrupt Page Tests
//
// A PFOR page can come from anywhere, so Decode has to reject a header that
// disagrees with the buffer it arrived in rather than trusting it and reading
// or writing out of bounds.

namespace {

// A tight cluster plus one far outlier, so the cost model packs narrow and
// patches the outlier. The outlier is 31 bits out rather than 16: an exception
// costs a position plus a full-width value, so a 16-bit outlier is cheaper to
// pack than to patch once the values are 64 bits wide, and the tests below need
// a vector that has an exception section.
template <typename T>
std::vector<T> ClusterWithOutlier() {
  return {10, 20, 30, 40, 2'000'000'000};
}

}  // namespace

TYPED_TEST(PforTest, VectorReaderReadsTheElementCount) {
  using T = TypeParam;
  std::vector<T> values(2048);
  std::iota(values.begin(), values.end(), 0);
  auto compressed = EncodePage(values);

  ASSERT_OK_AND_ASSIGN(const auto reader, PforWrapper<T>::VectorReader::Open(compressed));
  EXPECT_EQ(reader.num_elements(), static_cast<int32_t>(values.size()));
}

TYPED_TEST(PforTest, VectorReaderRejectsATruncatedHeader) {
  using T = TypeParam;
  const std::vector<T> values = {10, 20, 30, 40, 50};
  auto compressed = EncodePage(values);

  ASSERT_RAISES(Invalid,
                PforWrapper<T>::VectorReader::Open(
                    std::span<const uint8_t>(compressed)
                        .first(static_cast<size_t>(PforConstants::kHeaderSize - 1))));
}

TYPED_TEST(PforTest, CorruptBufferTooSmallForHeader) {
  using T = TypeParam;
  const std::vector<T> values = {10, 20, 30, 40, 50};
  auto compressed = EncodePage(values);

  std::vector<T> decoded(values.size());
  ASSERT_RAISES(Invalid,
                PforWrapper<T>::Decode(compressed.data(), PforConstants::kHeaderSize - 1,
                                       5, decoded.data()));
}

TYPED_TEST(PforTest, CorruptElementCountExceedsOutputCapacity) {
  using T = TypeParam;
  const std::vector<T> values = {10, 20, 30, 40, 50};
  auto compressed = EncodePage(values);

  // num_elements lives at header byte 3.
  StoreLE32(compressed.data() + 3, 6);

  std::vector<T> decoded(values.size());
  ASSERT_RAISES(Invalid, PforWrapper<T>::Decode(compressed.data(), compressed.size(), 5,
                                                decoded.data()));
}

TYPED_TEST(PforTest, CorruptElementCountBelowOutputCapacity) {
  using T = TypeParam;
  const std::vector<T> values = {10, 20, 30, 40, 50};
  auto compressed = EncodePage(values);

  // A count short of the caller's capacity would fill part of the output and
  // leave the rest holding whatever it held before.
  StoreLE32(compressed.data() + 3, 4);

  std::vector<T> decoded(values.size());
  ASSERT_RAISES(Invalid, PforWrapper<T>::Decode(compressed.data(), compressed.size(), 5,
                                                decoded.data()));
}

TYPED_TEST(PforTest, CorruptOffsetArrayTruncated) {
  using T = TypeParam;
  // Four vectors, so the offset array is 16 bytes; hand Decode a buffer with
  // room for only two of them.
  std::vector<T> values(4096);
  std::iota(values.begin(), values.end(), 0);
  auto compressed = EncodePage(values);

  std::vector<T> decoded(values.size());
  ASSERT_RAISES(Invalid,
                PforWrapper<T>::Decode(compressed.data(), PforConstants::kHeaderSize + 8,
                                       4096, decoded.data()));
}

TYPED_TEST(PforTest, CorruptVectorOffsetPastEndOfBuffer) {
  using T = TypeParam;
  std::vector<T> values(2048);
  std::iota(values.begin(), values.end(), 0);
  auto compressed = EncodePage(values);

  // Point the second vector past the end of the buffer.
  StoreLE32(compressed.data() + TestFixture::kFirstVectorOffset,
            static_cast<uint32_t>(compressed.size()));

  std::vector<T> decoded(values.size());
  ASSERT_RAISES(Invalid, PforWrapper<T>::Decode(compressed.data(), compressed.size(),
                                                2048, decoded.data()));
}

TYPED_TEST(PforTest, CorruptFirstVectorOffsetSkipsTheOffsetArray) {
  using T = TypeParam;
  const std::vector<T> values = {10, 20, 30, 40, 50};
  auto compressed = EncodePage(values);

  // One vector, so its data starts right after the four byte offset array.
  StoreLE32(compressed.data() + PforConstants::kHeaderSize, 5);

  std::vector<T> decoded(values.size());
  ASSERT_RAISES(Invalid, PforWrapper<T>::Decode(compressed.data(), compressed.size(), 5,
                                                decoded.data()));
}

TYPED_TEST(PforTest, CorruptVectorOffsetsRunBackwards) {
  using T = TypeParam;
  std::vector<T> values(2048);
  std::iota(values.begin(), values.end(), 0);
  auto compressed = EncodePage(values);

  // Point the second vector at the first one's data. Both offsets are inside the
  // buffer, so only reading them as a chain catches it.
  StoreLE32(compressed.data() + TestFixture::kFirstVectorOffset,
            static_cast<uint32_t>(2 * sizeof(PforConstants::OffsetType)));

  std::vector<T> decoded(values.size());
  ASSERT_RAISES(Invalid, PforWrapper<T>::Decode(compressed.data(), compressed.size(),
                                                2048, decoded.data()));
}

TYPED_TEST(PforTest, CorruptExceptionPositionPastEndOfVector) {
  using T = TypeParam;
  const std::vector<T> values = ClusterWithOutlier<T>();
  auto compressed = EncodePage(values);

  // Locate the stored exception position: the vector info, then the packed
  // residuals at whatever width the cost model chose.
  const int64_t vector_start = TestFixture::kFirstVectorOffset;
  ASSERT_GT(compressed[vector_start + TestFixture::kNumExceptionsOffset], 0);
  const uint8_t bit_width = compressed[vector_start + TestFixture::kBitWidthOffset];
  const int64_t packed_bytes = (5 * bit_width + 7) / 8;
  const int64_t position_offset =
      vector_start + PforVectorInfo<T>::kStoredSize + packed_bytes;

  // Point the exception at index 100 of a five-element vector.
  compressed[position_offset] = 100;
  compressed[position_offset + 1] = 0;

  std::vector<T> decoded(5);
  ASSERT_RAISES(Invalid, PforWrapper<T>::Decode(compressed.data(), compressed.size(), 5,
                                                decoded.data()));
}

// Exceptions are patched in the order they are stored, so positions that do not
// increase still decode.
TYPED_TEST(PforTest, ExceptionPositionsNeedNotIncrease) {
  using T = TypeParam;
  std::vector<T> values(64, 100);
  values[10] = 1'000'000;
  values[50] = 2'000'000;
  auto page = EncodePage(values);

  const int64_t vector_start = TestFixture::kFirstVectorOffset;
  ASSERT_EQ(page[vector_start + TestFixture::kBitWidthOffset], 0);
  ASSERT_EQ(page[vector_start + TestFixture::kNumExceptionsOffset], 2);
  const int64_t positions = vector_start + PforVectorInfo<T>::kStoredSize;
  const int64_t exception_values = positions + 2 * sizeof(PforConstants::PositionType);
  std::swap_ranges(page.begin() + positions, page.begin() + positions + 2,
                   page.begin() + positions + 2);
  std::swap_ranges(page.begin() + exception_values,
                   page.begin() + exception_values + sizeof(T),
                   page.begin() + exception_values + sizeof(T));

  std::vector<T> decoded(values.size());
  ASSERT_OK(PforWrapper<T>::Decode(page.data(), static_cast<int64_t>(page.size()),
                                   static_cast<int32_t>(values.size()), decoded.data()));
  ASSERT_EQ(values, decoded);
}

TYPED_TEST(PforTest, CorruptExceptionCountExceedsVectorLength) {
  using T = TypeParam;
  const std::vector<T> values = ClusterWithOutlier<T>();
  auto compressed = EncodePage(values);

  const int64_t vector_start = TestFixture::kFirstVectorOffset;
  compressed[vector_start + TestFixture::kNumExceptionsOffset] = 6;
  compressed[vector_start + TestFixture::kNumExceptionsOffset + 1] = 0;

  std::vector<T> decoded(5);
  ASSERT_RAISES(Invalid, PforWrapper<T>::Decode(compressed.data(), compressed.size(), 5,
                                                decoded.data()));
}

TYPED_TEST(PforTest, CorruptExceptionDataTruncated) {
  using T = TypeParam;
  const std::vector<T> values = ClusterWithOutlier<T>();
  auto compressed = EncodePage(values);

  // Drop the trailing exception value, leaving its position behind.
  ASSERT_GT(
      compressed[TestFixture::kFirstVectorOffset + TestFixture::kNumExceptionsOffset], 0);
  std::vector<T> decoded(5);
  ASSERT_RAISES(
      Invalid, PforWrapper<T>::Decode(compressed.data(),
                                      static_cast<int64_t>(compressed.size() - sizeof(T)),
                                      5, decoded.data()));
}

// ----------------------------------------------------------------------
// A page whose vector is sized exactly leaves no slack, so setting the delta
// flag on a vector that was written without one makes the decoder ask for
// sizeof(T) more bytes than the page holds. That has to be an error rather than
// a read past the end.
TYPED_TEST(PforTest, CorruptDeltaFlagSetOnANonDeltaVector) {
  using T = TypeParam;
  const std::vector<T> values = ClusterWithOutlier<T>();
  auto compressed = EncodePage(values);

  const int64_t width_byte =
      TestFixture::kFirstVectorOffset + TestFixture::kBitWidthOffset;
  ASSERT_EQ(compressed[width_byte] & PforVectorInfo<T>::kDeltaFlag, 0);
  compressed[width_byte] |= PforVectorInfo<T>::kDeltaFlag;

  std::vector<T> decoded(values.size());
  ASSERT_RAISES(Invalid, PforWrapper<T>::Decode(
                             compressed.data(), static_cast<int64_t>(compressed.size()),
                             static_cast<int32_t>(values.size()), decoded.data()));
}

// A delta vector's start value sits between the info block and the packed
// payload, so a page that ends inside it has enough bytes for the info block
// and not enough for the vector. The check that catches this is the only one
// that reads is_delta(), so it needs its own case: the width and exception
// fields are already valid here.
TYPED_TEST(PforTest, CorruptDeltaVectorTruncatedInsideTheStartValue) {
  using T = TypeParam;
  std::vector<T> values(64);
  std::iota(values.begin(), values.end(), static_cast<T>(1'000'000));
  auto compressed = EncodePage(values);

  const int64_t width_byte =
      TestFixture::kFirstVectorOffset + TestFixture::kBitWidthOffset;
  ASSERT_NE(compressed[width_byte] & PforVectorInfo<T>::kDeltaFlag, 0);

  // One byte short of the start value, so PforVectorInfo::Load succeeds and the
  // vector as a whole does not fit.
  const int64_t truncated =
      TestFixture::kFirstVectorOffset + PforVectorInfo<T>::kStoredSize + sizeof(T) - 1;
  ASSERT_LT(truncated, static_cast<int64_t>(compressed.size()));

  std::vector<T> decoded(values.size());
  const Status status = PforWrapper<T>::Decode(
      compressed.data(), truncated, static_cast<int32_t>(values.size()), decoded.data());
  ASSERT_RAISES(Invalid, status);
  EXPECT_NE(status.message().find("metadata"), std::string::npos) << status.message();
}

// ----------------------------------------------------------------------
// Output sizing

TYPED_TEST(PforTest, MaxCompressedSizeRejectsInvalidArguments) {
  using T = TypeParam;
  ASSERT_RAISES(Invalid, PforWrapper<T>::GetMaxCompressedSize(-1));
  // A zero vector_size would divide by zero on the way to the answer.
  for (const int32_t vector_size : {0, 3, 1000, PforConstants::kMaxVectorSize * 2}) {
    SCOPED_TRACE("vector_size=" + std::to_string(vector_size));
    ASSERT_RAISES(Invalid, PforWrapper<T>::GetMaxCompressedSize(1024, vector_size));
    std::vector<T> values(16, 0);
    int64_t comp_size = 1 << 20;
    std::vector<uint8_t> compressed(comp_size);
    ASSERT_RAISES(Invalid, PforWrapper<T>::Encode(values.data(), 16, vector_size,
                                                  compressed.data(), &comp_size));
  }
}

TYPED_TEST(PforTest, EncodeRejectsUndersizedOutputBuffer) {
  using T = TypeParam;
  std::vector<T> values(1024);
  std::iota(values.begin(), values.end(), 0);
  ASSERT_OK_AND_ASSIGN(const int64_t max_size,
                       PforWrapper<T>::GetMaxCompressedSize(1024));

  std::vector<uint8_t> compressed(max_size);
  int64_t comp_size = max_size - 1;
  ASSERT_RAISES(Invalid, PforWrapper<T>::Encode(values.data(), 1024, compressed.data(),
                                                &comp_size));
}

// A page that may pass the range of its u32 vector offsets is refused before
// any value is read.
TYPED_TEST(PforTest, EncodeRejectsAPageBeyondTheOffsetRange) {
  using T = TypeParam;
  const std::vector<T> values(1);
  std::vector<uint8_t> out(64);
  int64_t size = static_cast<int64_t>(out.size());
  ASSERT_RAISES(Invalid,
                PforWrapper<T>::Encode(values.data(), std::numeric_limits<int32_t>::max(),
                                       out.data(), &size));
}

TYPED_TEST(PforTest, SerializeVectorRejectsUndersizedDestination) {
  using T = TypeParam;
  std::vector<T> values(64);
  std::iota(values.begin(), values.end(), 0);
  const auto encoded = PforCompression<T>::EncodeVector(values.data(), 64);
  const int64_t needed = PforCompression<T>::SerializedVectorSize(encoded, 64);

  std::vector<uint8_t> buffer(needed);
  ASSERT_OK_AND_ASSIGN(const int64_t written,
                       PforCompression<T>::SerializeVector(encoded, 64, buffer));
  ASSERT_EQ(needed, written);
  ASSERT_RAISES(Invalid, PforCompression<T>::SerializeVector(
                             encoded, 64, std::span<uint8_t>(buffer).subspan(1)));
}

// SerializedVectorSize is derived from the vector info, while the copy that
// follows it takes its lengths from the sections, so a vector whose info and
// sections disagree has to be refused rather than written past the size the
// caller reserved.
TYPED_TEST(PforTest, SerializeVectorRejectsInfoInconsistentWithSections) {
  using T = TypeParam;
  std::vector<T> values(64);
  std::iota(values.begin(), values.end(), 0);
  const auto encoded = PforCompression<T>::EncodeVector(values.data(), 64);
  std::vector<uint8_t> buffer(PforCompression<T>::SerializedVectorSize(encoded, 64) + 64);

  {
    // A bit width that does not account for the packed bytes present.
    const auto& info = encoded.info();
    auto corrupted = encoded;
    corrupted.mutable_info() = PforVectorInfo<T>(
        info.frame_of_reference(), static_cast<uint8_t>(info.bit_width() + 1),
        info.num_exceptions(), info.is_delta());
    ASSERT_RAISES(Invalid, PforCompression<T>::SerializeVector(corrupted, 64, buffer));
  }
  {
    // An exception count one above the vector's own, with nothing behind it.
    const auto& info = encoded.info();
    auto corrupted = encoded;
    corrupted.mutable_info() = PforVectorInfo<T>(
        info.frame_of_reference(), info.bit_width(),
        static_cast<PforConstants::ExceptionCountType>(info.num_exceptions() + 1),
        info.is_delta());
    ASSERT_RAISES(Invalid, PforCompression<T>::SerializeVector(corrupted, 64, buffer));
  }
}

// GetMaxCompressedSize is what the encoder allocates, and it is derived from the
// cost model rather than from a worst case that assumes every value is an
// exception, so inputs that push the model in different directions all have to
// land inside it.
TYPED_TEST(PforTest, MaxCompressedSizeBoundHoldsForAdversarialInputs) {
  using T = TypeParam;
  constexpr int32_t kNumValues = 3000;
  std::mt19937 rng(7);
  std::uniform_int_distribution<T> full_range(std::numeric_limits<T>::min(),
                                              std::numeric_limits<T>::max());

  std::vector<std::vector<T>> inputs;
  // Incompressible: every residual needs the full width, so the model picks it.
  inputs.emplace_back(kNumValues);
  for (auto& v : inputs.back()) v = full_range(rng);
  // A narrow cluster with a scatter of far-away values, which is the case that
  // trades bit width against exception count.
  inputs.emplace_back(kNumValues, 1000);
  for (int32_t i = 0; i < kNumValues; i += 3) {
    inputs.back()[i] = full_range(rng);
  }
  // Alternating extremes, so the frame of reference cannot help.
  inputs.emplace_back(kNumValues);
  for (int32_t i = 0; i < kNumValues; ++i) {
    inputs.back()[i] =
        (i % 2 == 0) ? std::numeric_limits<T>::min() : std::numeric_limits<T>::max();
  }

  for (size_t i = 0; i < inputs.size(); ++i) {
    SCOPED_TRACE("input " + std::to_string(i));
    this->RoundTripPage(inputs[i]);
  }
}

// ----------------------------------------------------------------------
// Delta Mode Tests

// A cumulative sum whose differences are exactly w bits wide, for every w from
// 0 to the width of T, round-trips in whichever mode the encoder chooses.
TYPED_TEST(PforTest, DeltaRoundTripsAtEveryBitWidth) {
  using T = TypeParam;
  using UnsignedT = typename PforTypeTraits<T>::UnsignedType;
  constexpr int32_t kNumValues = 1024;

  for (uint8_t width = 0; width <= PforTypeTraits<T>::kMaxBitWidth; ++width) {
    SCOPED_TRACE("delta width " + std::to_string(width));
    // Differences that need exactly `width` bits, and whose top bit is set so
    // the width cannot be mistaken for a narrower one.
    const UnsignedT step =
        width == 0 ? UnsignedT{0} : static_cast<UnsignedT>(UnsignedT{1} << (width - 1));

    std::vector<T> values(kNumValues);
    auto acc = static_cast<UnsignedT>(0);
    for (int32_t i = 0; i < kNumValues; ++i) {
      std::memcpy(&values[i], &acc, sizeof(T));
      acc += step;
    }
    this->RoundTripVector(values);
  }
}

// The negative control for the sweep above. If the encoder stopped choosing the
// delta mode, for example after a change to the cost model or to the sampled
// delta estimate, every round-trip test would still pass while testing nothing,
// so assert here that the path is reached at all, and that it is not reached
// for data it would only make bigger.
TYPED_TEST(PforTest, DeltaIsChosenForRunsAndDeclinedForNoise) {
  using T = TypeParam;
  constexpr int32_t kNumValues = 1024;

  std::vector<T> ascending(kNumValues);
  std::iota(ascending.begin(), ascending.end(), static_cast<T>(1'000'000));
  PforEncodedVector<T> encoded;
  this->RoundTripVector(ascending, &encoded);
  EXPECT_TRUE(encoded.info().is_delta());

  // Independent draws from a narrow band: the values fit in 10 bits, while
  // their differences take 11 and swing both ways.
  const std::vector<T> noise = this->RandomValues(kNumValues, 0, 1000, 42);
  this->RoundTripVector(noise, &encoded);
  EXPECT_FALSE(encoded.info().is_delta());
}

// A delta vector carries its own first value, so it decodes without the vector
// before it. Decoding vector 1 of a page
// straight out of the middle is what a reader doing block-level random access
// would do, and it has to produce that vector's values and no others.
TYPED_TEST(PforTest, DeltaVectorDecodesWithoutThePrecedingVector) {
  using T = TypeParam;
  constexpr int32_t kVectorSize = static_cast<int32_t>(PforConstants::kPforVectorSize);
  constexpr int32_t kNumValues = 3 * kVectorSize;

  std::vector<T> values(kNumValues);
  std::iota(values.begin(), values.end(), static_cast<T>(500));
  const std::vector<uint8_t> page = EncodePage(values);

  // The offset array follows the header, one entry per vector, each counted
  // from the start of the array itself.
  const uint8_t* offsets = page.data() + PforConstants::kHeaderSize;
  const auto second = util::SafeLoadAs<PforConstants::OffsetType>(
      offsets + sizeof(PforConstants::OffsetType));
  const uint8_t* vector = offsets + second;

  std::vector<T> decoded(kVectorSize);
  ASSERT_OK(PforCompression<T>::DecodeVector(
      std::span<const uint8_t>(vector, page.data() + page.size() - vector), kVectorSize,
      decoded.data(), PackingMode::kForBitPack));
  EXPECT_EQ(
      std::vector<T>(values.begin() + kVectorSize, values.begin() + 2 * kVectorSize),
      decoded);
}

// An exception in a delta vector is itself a difference, so the decoder has to
// patch before it sums. Summing first would carry the placeholder zero into
// every value after the patch, which round-trips as a plausible-looking
// sequence rather than an obvious corruption.
TYPED_TEST(PforTest, DeltaExceptionsArePatchedBeforeTheSum) {
  using T = TypeParam;
  constexpr int32_t kNumValues = 1024;

  // A steady climb with occasional jumps far larger than the packed width can
  // hold, so the jumps become exceptions and everything after one depends on
  // the patch having landed.
  std::vector<T> values(kNumValues);
  T level = 1000;
  for (int32_t i = 0; i < kNumValues; ++i) {
    values[i] = level;
    level = static_cast<T>(level + ((i % 137 == 100) ? 1'000'000 : 3));
  }

  PforEncodedVector<T> encoded;
  this->RoundTripVector(values, &encoded);
  EXPECT_TRUE(encoded.info().is_delta());
  EXPECT_GE(encoded.info().num_exceptions(), 1);
}

// A width-0 delta vector with no exceptions takes a fast path, which has to give
// the general decode's answer: every slot, slot 0 included, is a difference
// equal to the frame, so value i is start + (i + 1) * frame. The encoder never
// writes a nonzero frame here, so the vector is built by hand.
TYPED_TEST(PforTest, DeltaWidthZeroWithANonzeroFrameMatchesTheGeneralDecode) {
  using T = TypeParam;
  constexpr int32_t kNumValues = 64;
  constexpr T kStart = 100;
  constexpr T kFrame = 7;
  PforEncodedVector<T> encoded;
  encoded.mutable_info() = PforVectorInfo<T>(kFrame, /*bit_width=*/0,
                                             /*num_exceptions=*/0, /*is_delta=*/true);
  encoded.set_start_value(kStart);
  std::vector<uint8_t> buffer(
      PforCompression<T>::SerializedVectorSize(encoded, kNumValues));
  ASSERT_OK(PforCompression<T>::SerializeVector(encoded, kNumValues, buffer));
  std::vector<T> decoded(kNumValues);
  ASSERT_OK(PforCompression<T>::DecodeVector(buffer, kNumValues, decoded.data(),
                                             PackingMode::kForBitPack));
  for (int32_t i = 0; i < kNumValues; ++i) {
    ASSERT_EQ(decoded[i], static_cast<T>(kStart + (i + 1) * kFrame)) << "value " << i;
  }
}

// The delta flag shares its byte with the bit width, and the width goes up to
// 64, which needs all seven of the bits left over. A vector whose differences
// span the type is the case that would catch the two fields overlapping.
TYPED_TEST(PforTest, DeltaAtFullWidthRoundTrips) {
  using T = TypeParam;
  constexpr int32_t kNumValues = 1024;
  std::mt19937_64 rng(3);

  // Values whose differences are full-width, built by accumulating full-width
  // steps, so the sequence wraps the type as it goes.
  std::vector<T> values(kNumValues);
  auto acc = static_cast<typename PforTypeTraits<T>::UnsignedType>(0);
  for (int32_t i = 0; i < kNumValues; ++i) {
    std::memcpy(&values[i], &acc, sizeof(T));
    acc += static_cast<typename PforTypeTraits<T>::UnsignedType>(rng());
  }
  this->RoundTripVector(values);
}

// The same overlap, tested at the metadata directly rather than through data
// that happens to produce it, at every width the type allows.
TYPED_TEST(PforTest, VectorInfoKeepsTheDeltaFlagOutOfTheWidth) {
  using T = TypeParam;
  std::vector<uint8_t> buffer(PforVectorInfo<T>::kStoredSize);

  for (uint8_t width = 0; width <= PforTypeTraits<T>::kMaxBitWidth; ++width) {
    for (bool is_delta : {false, true}) {
      SCOPED_TRACE("width " + std::to_string(width) + " delta " +
                   std::to_string(is_delta));
      const PforVectorInfo<T> info(static_cast<T>(-7), width, 123, is_delta);
      info.Store(buffer);
      ASSERT_OK_AND_ASSIGN(const auto loaded, PforVectorInfo<T>::Load(buffer));
      EXPECT_EQ(loaded.bit_width(), width);
      EXPECT_EQ(loaded.is_delta(), is_delta);
      EXPECT_EQ(loaded.frame_of_reference(), static_cast<T>(-7));
      EXPECT_EQ(loaded.num_exceptions(), 123);
      EXPECT_EQ(loaded.stored_bytes(),
                PforVectorInfo<T>::kStoredSize +
                    (is_delta ? static_cast<int64_t>(sizeof(T)) : 0));
    }
  }
}

// Differencing is done in the unsigned domain because signed overflow is
// undefined, and a column spanning the type's range will overflow. The bits
// have to round-trip anyway.
TYPED_TEST(PforTest, DeltaRoundTripsAcrossTheTypeExtremes) {
  using T = TypeParam;
  const T lo = std::numeric_limits<T>::min();
  const T hi = std::numeric_limits<T>::max();

  std::vector<std::vector<T>> inputs = {
      {lo, hi, lo, hi, lo, hi, lo, hi},
      {lo, static_cast<T>(lo + 1), static_cast<T>(lo + 2), hi, static_cast<T>(hi - 1)},
      {hi, static_cast<T>(hi - 1), static_cast<T>(hi - 2), lo, static_cast<T>(lo + 1)},
  };
  // A ramp from the bottom of the type that runs off the top of it.
  inputs.emplace_back(1024);
  auto acc = static_cast<typename PforTypeTraits<T>::UnsignedType>(lo);
  for (auto& v : inputs.back()) {
    std::memcpy(&v, &acc, sizeof(T));
    acc += static_cast<typename PforTypeTraits<T>::UnsignedType>(hi / 100);
  }

  for (size_t i = 0; i < inputs.size(); ++i) {
    SCOPED_TRACE("input " + std::to_string(i));
    this->RoundTripVector(inputs[i]);
  }
}

// Small vectors are where the start value is expensive: the format allows eight
// values to a vector, and eight bytes across eight of them is a byte each. The
// cost model has to account for it rather than differencing whenever the
// differences happen to be narrower, so the page is never larger than the same
// page written with the delta mode off.
TYPED_TEST(PforTest, StartValueIsPaidForAtEveryVectorSize) {
  using T = TypeParam;
  for (int32_t log_size = PforConstants::kMinLogVectorSize;
       log_size <= PforConstants::kMaxLogVectorSize; ++log_size) {
    const int32_t vector_size = 1 << log_size;
    SCOPED_TRACE("vector size " + std::to_string(vector_size));

    std::vector<T> values(static_cast<size_t>(vector_size) * 3);
    std::iota(values.begin(), values.end(), static_cast<T>(77));

    const auto num_values = static_cast<int32_t>(values.size());
    ASSERT_OK_AND_ASSIGN(const int64_t max_size,
                         PforWrapper<T>::GetMaxCompressedSize(num_values, vector_size));
    std::vector<uint8_t> compressed(max_size);
    int64_t comp_size = max_size;
    ASSERT_OK(PforWrapper<T>::Encode(values.data(), num_values, vector_size,
                                     compressed.data(), &comp_size));
    ASSERT_LE(comp_size, max_size);

    std::vector<T> decoded(values.size());
    ASSERT_OK(
        PforWrapper<T>::Decode(compressed.data(), comp_size, num_values, decoded.data()));
    EXPECT_EQ(values, decoded);

    int64_t plain_size = max_size;
    ASSERT_OK(PforWrapper<T>::Encode(values.data(), num_values, vector_size,
                                     compressed.data(), &plain_size,
                                     PforEncodeOptions{.delta_enabled = false}));
    EXPECT_LE(comp_size, plain_size);
  }
}

// A one-element vector has no difference to take, and a two-element one has
// exactly one. Both are inside the range the format allows for a trailing
// partial vector.
TYPED_TEST(PforTest, DeltaHandlesVectorsTooShortToDifference) {
  using T = TypeParam;
  this->RoundTripVector(std::vector<T>{42});
  this->RoundTripVector(std::vector<T>{42, 43});
  this->RoundTripVector(std::vector<T>{std::numeric_limits<T>::max()});
  this->RoundTripVector(
      std::vector<T>{std::numeric_limits<T>::max(), std::numeric_limits<T>::min()});
}

// ----------------------------------------------------------------------
// Frame Search Tests

// A tight cluster with one value far below it is the case a frame pinned to the
// minimum cannot handle: the packed window then has to span
// the whole gap and every value in the cluster pays for it. The frame belongs
// above the low value, which then becomes an exception like any other.
TYPED_TEST(PforTest, FrameSitsAboveTheMinimumToPatchALowOutlier) {
  using T = TypeParam;
  constexpr int32_t kNumValues = 1024;

  std::vector<T> values = this->RandomValues(kNumValues, 1'000'000, 1'000'063, 5);
  values[500] = 0;  // one value far below the cluster

  PforEncodedVector<T> encoded;
  this->RoundTripVector(values, &encoded);
  EXPECT_GT(encoded.info().frame_of_reference(),
            *std::min_element(values.begin(), values.end()));
  EXPECT_GE(encoded.info().num_exceptions(), 1);
  // Six bits covers the cluster; spanning the gap would take twenty. The bound
  // is loose because the search picks the frame from bucketed counts and then
  // lowers it to the smallest value it covers, which lands on the cluster
  // minimum only when the cluster falls inside one bucket.
  EXPECT_LE(encoded.info().bit_width(), 8);
}

// A counter that climbs steadily and resets, whose differences are a run of
// small positive values with a handful of large negative ones. The differences
// need a frame above their minimum, with the drops patched.
TYPED_TEST(PforTest, SawtoothPacksAtNearlyNoCost) {
  using T = TypeParam;
  constexpr int32_t kNumValues = 8192;

  std::vector<T> values(kNumValues);
  T level = 0;
  for (int32_t i = 0; i < kNumValues; ++i) {
    values[i] = level;
    level = (i % 200 == 199) ? 0 : static_cast<T>(level + 12);
  }

  int64_t comp_size = 0;
  this->RoundTripPage(values, &comp_size);
  // The differences pack at width 0 with one patch per reset. Anything that
  // falls back to a width wide enough to hold the climb costs at least 12 bits
  // a value, so a bound of one is far from the boundary.
  const double bits_per_value = 8.0 * comp_size / kNumValues;
  EXPECT_LT(bits_per_value, 1.0) << "compressed to " << bits_per_value << " bits/value";
}

// The sampled delta estimate lets the planner reach the delta mode on a
// sawtooth, whose differences span as wide a range as its values but pack far
// more cheaply once the resets are patched.
TYPED_TEST(PforTest, DeltaEstimateAdmitsTheSawtooth) {
  using T = TypeParam;
  constexpr int32_t kN = static_cast<int32_t>(PforConstants::kPforVectorSize);
  std::vector<T> values(kN);
  for (int32_t i = 0; i < kN; ++i) {
    values[i] = static_cast<T>((i % 200) * 13 + 100'000);
  }
  std::vector<T> scratch(kN);
  const PforVectorPlan<T> plan =
      ChooseVectorPlan<T>(values.data(), kN, scratch.data(), /*delta_enabled=*/true);
  EXPECT_TRUE(plan.delta);
  // Five resets in 1024 values, patched, leaving a very narrow packed window.
  EXPECT_LE(plan.bit_width, 5);
}

// ----------------------------------------------------------------------
// Forced Delta Tests

// The planner correctly chooses raw PFOR for this data, so the flag is the only
// way to reach the delta round trip on it.
TYPED_TEST(PforTest, ForceDeltaBypassesThePlannerChoice) {
  using T = TypeParam;
  std::vector<T> values = this->RandomValues(64, 100, 163, 11);
  const PforEncodeOptions options{.delta_enabled = true, .force_delta = true};
  const auto n = static_cast<int32_t>(values.size());
  auto encoded = PforCompression<T>::EncodeVector(values.data(), n, options);
  ASSERT_TRUE(encoded.info().is_delta());

  const int64_t size = PforCompression<T>::SerializedVectorSize(encoded, n);
  std::vector<uint8_t> buffer(size);
  ASSERT_OK(PforCompression<T>::SerializeVector(encoded, n, buffer));
  std::vector<T> decoded(values.size());
  ASSERT_OK(PforCompression<T>::DecodeVector(buffer, n, decoded.data(),
                                             PackingMode::kForBitPack));
  ASSERT_EQ(values, decoded);
}

namespace {

/// A named column shape, for DeltaEstimateAgreesWithExactSearch.
template <typename T>
struct NamedColumn {
  std::string name;
  std::vector<T> values;
};

/// The distributions in pfor_benchmark.cc, plus the extremes.
template <typename T>
std::vector<NamedColumn<T>> DeltaDecisionColumns() {
  static constexpr int32_t kN = static_cast<int32_t>(PforConstants::kPforVectorSize);
  using UnsignedT = typename PforTypeTraits<T>::UnsignedType;
  std::vector<NamedColumn<T>> columns;
  auto add = [&columns](std::string name, std::vector<T> values) {
    columns.push_back({std::move(name), std::move(values)});
  };
  auto make = [](auto fn) {
    std::vector<T> v(kN);
    for (int32_t i = 0; i < kN; ++i) v[i] = fn(i);
    return v;
  };

  add("constant", std::vector<T>(kN, static_cast<T>(-7)));
  add("ascending", make([](int32_t i) { return static_cast<T>(1'000'000 + i); }));
  add("descending", make([](int32_t i) { return static_cast<T>(1'000'000 - i); }));
  add("monotonic_with_gaps", make([](int32_t i) {
        return static_cast<T>(500'000 + i * 3 + (i % 64 == 0 ? 4096 : 0));
      }));
  add("timestamps",
      make([](int32_t i) { return static_cast<T>(1'700'000'000 + i * 17 + (i % 7)); }));
  // A ramp that resets: small positive differences with a handful of large
  // negative ones, which need a frame above the minimum difference.
  add("sawtooth",
      make([](int32_t i) { return static_cast<T>((i % 200) * 13 + 100'000); }));
  add("cluster_far_from_zero",
      make([](int32_t i) { return static_cast<T>(1'000'000 + (i % 37)); }));
  add("two_clusters", make([](int32_t i) {
        return static_cast<T>(i % 2 == 0 ? 100 + (i % 8) : 900'000 + (i % 8));
      }));
  add("cluster_with_outliers", make([](int32_t i) {
        return static_cast<T>(i % 97 == 0 ? 1'000'000 + i : 500 + (i % 11));
      }));
  add("type_extremes", make([](int32_t i) {
        return i % 2 == 0 ? std::numeric_limits<T>::lowest() + static_cast<T>(i)
                          : std::numeric_limits<T>::max() - static_cast<T>(i);
      }));
  // A random walk, and independent draws at several spreads. The walk is where
  // differencing pays; the draws are where it must be declined.
  for (uint32_t seed : {1u, 7u, 42u, 1234u}) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int32_t> step(-40, 40);
    auto walk = static_cast<UnsignedT>(0);
    std::vector<T> values(kN);
    for (int32_t i = 0; i < kN; ++i) {
      walk += static_cast<UnsignedT>(static_cast<T>(step(rng)));
      std::memcpy(&values[i], &walk, sizeof(T));
    }
    add("random_walk_" + std::to_string(seed), std::move(values));
  }
  for (T spread : {static_cast<T>(1), static_cast<T>(1000), static_cast<T>(1'000'000)}) {
    for (uint32_t seed : {3u, 99u}) {
      std::vector<T> values(kN);
      std::mt19937 rng(seed);
      std::uniform_int_distribution<T> dist(static_cast<T>(0), spread);
      for (auto& v : values) v = dist(rng);
      add("noise_" + std::to_string(static_cast<int64_t>(spread)) + "_" +
              std::to_string(seed),
          std::move(values));
    }
  }
  return columns;
}

/// What ChooseVectorPlan would decide without the sampled delta estimate: both
/// modes costed in full by the planner itself, the cheaper kept.
template <typename T>
PforVectorPlan<T> ChooseVectorPlanExact(const T* values, int32_t num_elements,
                                        T* delta_scratch) {
  const PforVectorPlan<T> raw = ChooseVectorPlan<T>(values, num_elements, delta_scratch,
                                                    /*delta_enabled=*/false);
  if (num_elements < 2 || raw.cost_bits == 0) return raw;
  const PforVectorPlan<T> delta =
      ChooseVectorPlan<T>(values, num_elements, delta_scratch, /*delta_enabled=*/true,
                          /*force_delta=*/true);
  return delta.cost_bits < raw.cost_bits ? delta : raw;
}

}  // namespace

// The planner runs the delta search only when the sampled delta estimate is
// below the plain cost, so it can in principle skip a vector the search would
// have won. Check that it does not on any of these columns: same mode, width,
// frame, exception count and cost as costing both modes in full. An estimate
// that becomes too pessimistic shows up here as a lost delta rather than as a
// silent loss of compression.
TYPED_TEST(PforTest, DeltaEstimateAgreesWithExactSearch) {
  using T = TypeParam;
  int delta_chosen = 0;
  for (const auto& column : DeltaDecisionColumns<T>()) {
    SCOPED_TRACE(column.name);
    const auto n = static_cast<int32_t>(column.values.size());
    std::vector<T> scratch(n);
    const PforVectorPlan<T> planned =
        ChooseVectorPlan<T>(column.values.data(), n, scratch.data(),
                            /*delta_enabled=*/true);
    const PforVectorPlan<T> exact =
        ChooseVectorPlanExact<T>(column.values.data(), n, scratch.data());

    EXPECT_EQ(exact.delta, planned.delta);
    EXPECT_EQ(exact.cost_bits, planned.cost_bits);
    EXPECT_EQ(exact.bit_width, planned.bit_width);
    EXPECT_EQ(exact.frame_of_reference, planned.frame_of_reference);
    EXPECT_EQ(exact.num_exceptions, planned.num_exceptions);
    if (planned.delta) ++delta_chosen;
  }
  // The set of columns has to exercise both answers, or the agreement above
  // only shows that the estimate skips the delta search everywhere.
  EXPECT_GT(delta_chosen, 0);
}

// ----------------------------------------------------------------------
// FastLanes Delta Tests
//
// Under PackingMode::kFastLanesDelta a delta vector of one full block of int32
// values is stored in FL_ORDER and carries its lane bases. Most of these tests
// force the delta mode so that the vector is in that layout whatever the cost
// model would have chosen.

namespace {

constexpr int32_t kBlock = static_cast<int32_t>(PforConstants::kPforVectorSize);
using fastlanes::kLanes;
using fastlanes::kRows;

PforEncodeOptions ForcedDelta(PackingMode packing_mode) {
  PforEncodeOptions options;
  options.force_delta = true;
  options.packing_mode = packing_mode;
  return options;
}

std::vector<int32_t> DecodePage(const std::vector<uint8_t>& page, int32_t n) {
  std::vector<int32_t> decoded(n);
  ARROW_CHECK_OK(
      PforWrapper<int32_t>::Decode(page.data(), page.size(), n, decoded.data()));
  return decoded;
}

// An ascending run whose steps are below 8, which the planner differences.
std::vector<int32_t> SmoothRun(int32_t n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<int32_t> values(n);
  int32_t x = 1000;
  for (auto& v : values) v = (x += static_cast<int32_t>(rng() % 8));
  return values;
}

// A spike of one value makes two exceptions, the jump up and the jump down.
std::vector<int32_t> SmoothRunWithSpikes(std::initializer_list<int32_t> spikes) {
  std::vector<int32_t> values = SmoothRun(kBlock, 7);
  for (const int32_t i : spikes) values[i] += 1'000'000;
  return values;
}

// Encodes `values` in vectors of `vector_size`, asking for the FastLanes
// layout, and checks that the page records the sequential mode and round-trips.
template <typename T>
void ExpectSequentialPage(const std::vector<T>& values, int32_t vector_size) {
  const auto n = static_cast<int32_t>(values.size());
  const PforEncodeOptions options = ForcedDelta(PackingMode::kFastLanesDelta);
  int64_t size = PforWrapper<T>::GetMaxCompressedSize(n, vector_size).ValueOrDie();
  std::vector<uint8_t> page(size);
  ASSERT_OK(
      PforWrapper<T>::Encode(values.data(), n, vector_size, page.data(), &size, options));
  ASSERT_EQ(page[0], static_cast<uint8_t>(PackingMode::kForBitPack));
  std::vector<T> decoded(n);
  ASSERT_OK(PforWrapper<T>::Decode(page.data(), size, n, decoded.data()));
  ASSERT_EQ(decoded, values);
}

std::vector<std::pair<std::string, std::vector<int32_t>>> FastLanesDeltaCases() {
  std::vector<std::pair<std::string, std::vector<int32_t>>> cases;
  std::mt19937 rng(11);
  cases.emplace_back("sorted_smooth", SmoothRun(kBlock, 11));
  {
    // Spikes in the last row of lane 0, the first row of lane 1 and the last
    // value of the block, which no width the planner picks can hold.
    std::vector<int32_t> v(kBlock);
    int32_t x = 1 << 20;
    for (auto& e : v) e = (x += static_cast<int32_t>(rng() % 5) - 2);
    v[0] = 5;
    v[31] = -9000000;
    v[32] = 77;
    v[kBlock - 1] = 1 << 30;
    cases.emplace_back("exceptions_at_run_edges", std::move(v));
  }
  cases.emplace_back("constant", std::vector<int32_t>(kBlock, 42));
  {
    std::vector<int32_t> v(kBlock);
    for (int32_t i = 0; i < kBlock; ++i) v[i] = 7 * i;
    cases.emplace_back("constant_step", std::move(v));
  }
  {
    std::vector<int32_t> v(kBlock);
    for (int32_t i = 0; i < kBlock; ++i) v[i] = 100000 - 3 * i;
    cases.emplace_back("descending", std::move(v));
  }
  {
    std::vector<int32_t> v(kBlock);
    for (auto& e : v) e = static_cast<int32_t>(rng());
    cases.emplace_back("random_full_range", std::move(v));
  }
  {
    std::vector<int32_t> v(kBlock);
    for (int32_t i = 0; i < kBlock; ++i) v[i] = (i * 37) % 1000;
    cases.emplace_back("sawtooth", std::move(v));
  }
  cases.emplace_back("two_blocks_and_a_tail", SmoothRun(2 * kBlock + 300, 12));
  return cases;
}

// Bytes the lane bases of a full vector of `values` take: a frame, a width byte
// and the 31 gaps between the bases of consecutive runs, minus the frame, at the
// narrowest width that holds them.
int64_t StoredLaneBaseBytes(const std::vector<int32_t>& values) {
  std::vector<int32_t> gaps;
  uint32_t previous = static_cast<uint32_t>(values[0]);
  for (int run = 1; run < kLanes; ++run) {
    const auto base = static_cast<uint32_t>(values[run * 32 - 1]);
    gaps.push_back(static_cast<int32_t>(base - previous));
    previous = base;
  }
  const int32_t frame = *std::min_element(gaps.begin(), gaps.end());
  uint32_t widest = 0;
  for (const int32_t gap : gaps) {
    widest = std::max(widest, static_cast<uint32_t>(gap) - static_cast<uint32_t>(frame));
  }
  const int64_t width = std::bit_width(widest);
  return PforConstants::kLaneBaseHeaderSize + (31 * width + 7) / 8;
}

}  // namespace

TEST(PforFastLanesTest, RoundTripsAndAddsTheLaneBases) {
  for (const auto& [name, values] : FastLanesDeltaCases()) {
    SCOPED_TRACE(name);
    const auto n = static_cast<int32_t>(values.size());
    const auto sequential = EncodePage(values, ForcedDelta(PackingMode::kForBitPack));
    const auto fastlanes = EncodePage(values, ForcedDelta(PackingMode::kFastLanesDelta));
    ASSERT_EQ(DecodePage(sequential, n), values);
    ASSERT_EQ(DecodePage(fastlanes, n), values);

    // Each full block adds its packed lane bases. The short tail stays sequential.
    const auto full_blocks = static_cast<size_t>(n / kBlock);
    ASSERT_GE(fastlanes.size(),
              sequential.size() + full_blocks * PforConstants::kLaneBaseHeaderSize);
    ASSERT_LE(fastlanes.size(),
              sequential.size() + full_blocks * PforConstants::kMaxLaneBaseBytes);
    ASSERT_EQ(fastlanes[0], static_cast<uint8_t>(PackingMode::kFastLanesDelta));
    ASSERT_EQ(sequential[0], static_cast<uint8_t>(PackingMode::kForBitPack));
  }
}

// The payload is checked against the layout's definition, written out one value
// at a time from the formulas and not from the kernels: the difference stored at
// position p is the one at file index FileIndex(p), the base of lane l is the
// value before its run, and bit b of the value in row r of lane l is bit
// r * w + b of the lane's stream. The page is little-endian.
TEST(PforFastLanesTest, PayloadMatchesTheLayoutDefinition) {
  const std::vector<int32_t> values = SmoothRun(kBlock, 5);
  const auto page = EncodePage(values, ForcedDelta(PackingMode::kFastLanesDelta));
  const uint8_t* vector = page.data() + PforConstants::kHeaderSize + sizeof(int32_t);

  const auto info = PforVectorInfo<int32_t>::Load(
                        {vector, static_cast<size_t>(page.data() + page.size() - vector)})
                        .ValueOrDie();
  ASSERT_TRUE(info.is_delta());
  ASSERT_EQ(info.num_exceptions(), 0);
  const int w = info.bit_width();
  ASSERT_GT(w, 0);

  const uint8_t* cursor = vector + PforVectorInfo<int32_t>::kStoredSize;
  auto next_word = [&] {
    const auto v = bit_util::FromLittleEndian(util::SafeLoadAs<uint32_t>(cursor));
    cursor += sizeof(v);
    return v;
  };
  ASSERT_EQ(static_cast<int32_t>(next_word()), values[0]);

  // The lane bases are the gaps between the bases of consecutive runs, minus a
  // frame, packed least significant bit first at the stored width.
  const uint32_t base_frame = next_word();
  const int base_width = *cursor++;
  ASSERT_LE(base_width, 32);
  uint32_t previous = static_cast<uint32_t>(values[0]);
  for (int run = 1; run < kLanes; ++run) {
    const auto base = static_cast<uint32_t>(values[run * 32 - 1]);
    uint32_t residual = 0;
    for (int bit = 0; bit < base_width; ++bit) {
      const int position = (run - 1) * base_width + bit;
      residual |= static_cast<uint32_t>((cursor[position / 8] >> (position % 8)) & 1)
                  << bit;
    }
    ASSERT_EQ(residual, base - previous - base_frame) << "run " << run;
    previous = base;
  }
  cursor += (31 * base_width + 7) / 8;

  std::vector<uint32_t> expected(static_cast<size_t>(w) * kLanes, 0);
  for (int row = 0; row < kRows; ++row) {
    for (int lane = 0; lane < kLanes; ++lane) {
      const int i = fastlanes::FileIndex(row * kLanes + lane);
      const int32_t difference = i == 0 ? 0 : values[i] - values[i - 1];
      const auto residual = static_cast<uint32_t>(difference - info.frame_of_reference());
      for (int bit = 0; bit < w; ++bit) {
        const int position = row * w + bit;
        expected[(position / 32) * kLanes + lane] |= ((residual >> bit) & 1u)
                                                     << (position % 32);
      }
    }
  }
  for (size_t word = 0; word < expected.size(); ++word) {
    ASSERT_EQ(next_word(), expected[word]) << "word " << word;
  }
}

// The gaps between the bases of consecutive runs take every width from 0 to 32,
// whether they are non-negative, mixed in sign or wrap around the 32-bit range.
TEST(PforFastLanesTest, LaneBasesRoundTripAtEveryGapWidth) {
  std::mt19937 rng(31);
  for (int width = 0; width <= 32; ++width) {
    for (int sign_mode = 0; sign_mode < 3; ++sign_mode) {
      SCOPED_TRACE("width " + std::to_string(width) + " sign mode " +
                   std::to_string(sign_mode));
      const uint64_t mask = (uint64_t{1} << width) - 1;
      std::vector<int32_t> values(kBlock);
      uint32_t base = rng();
      for (int run = 0; run < kLanes; ++run) {
        uint32_t gap = static_cast<uint32_t>(rng() & mask);
        if (sign_mode == 1 && (rng() & 1)) gap = 0u - gap;
        if (sign_mode == 2) gap = 0u - gap;
        base += gap;
        for (int k = 0; k < 32; ++k) values[run * 32 + k] = static_cast<int32_t>(base);
      }
      const auto page = EncodePage(values, ForcedDelta(PackingMode::kFastLanesDelta));
      ASSERT_EQ(page[0], static_cast<uint8_t>(PackingMode::kFastLanesDelta));
      ASSERT_EQ(DecodePage(page, kBlock), values);

      // The lane bases are the only difference in size from the sequential page.
      const auto sequential = EncodePage(values, ForcedDelta(PackingMode::kForBitPack));
      ASSERT_EQ(static_cast<int64_t>(page.size() - sequential.size()),
                StoredLaneBaseBytes(values));
    }
  }
}

// An exception position is a position in FL_ORDER. A jump at step 0 and at step
// 31 of lane 5 puts one difference in the first row and one in the last.
TEST(PforFastLanesTest, ExceptionsInTheFirstAndLastRowOfALane) {
  constexpr int kLane = 5;
  std::vector<int32_t> values = SmoothRun(kBlock, 7);
  for (int step : {0, kRows - 1}) {
    for (int32_t i = fastlanes::RunStart(kLane) + step; i < kBlock; ++i) {
      values[i] += 1'000'000;
    }
  }
  const auto encoded = PforCompression<int32_t>::EncodeVector(
      values.data(), kBlock, ForcedDelta(PackingMode::kFastLanesDelta));
  const auto& positions = encoded.exception_positions();
  for (int row : {0, kRows - 1}) {
    const int position = row * kLanes + kLane;
    EXPECT_NE(std::find(positions.begin(), positions.end(), position), positions.end())
        << "row " << row;
  }
  ASSERT_EQ(
      DecodePage(EncodePage(values, ForcedDelta(PackingMode::kFastLanesDelta)), kBlock),
      values);
}

// The exception slots of a vector the encoder writes hold 0, but a slot holds
// whatever residual the writer put there, and the exception replaces it.
TEST(PforFastLanesTest, ExceptionsReplaceAnyResidualInTheirSlots) {
  const auto values = SmoothRunWithSpikes({0, 100, 517, 518, 1000, 1023});
  const auto options = ForcedDelta(PackingMode::kFastLanesDelta);
  const auto encoded =
      PforCompression<int32_t>::EncodeVector(values.data(), kBlock, options);
  const int w = encoded.info().bit_width();
  ASSERT_GT(w, 0);
  ASSERT_GT(encoded.info().num_exceptions(), 6);

  auto page = EncodePage(values, options);
  const size_t residuals = page.size() - encoded.packed_values().size() -
                           encoded.info().num_exceptions() *
                               (sizeof(PforConstants::PositionType) + sizeof(int32_t));
  for (const auto position : encoded.exception_positions()) {
    const int bit = position / kLanes * w;
    const size_t word = static_cast<size_t>(bit / 32 * kLanes + position % kLanes);
    page[residuals + word * sizeof(uint32_t) + bit % 32 / 8] ^=
        static_cast<uint8_t>(1 << (bit % 8));
  }
  ASSERT_EQ(DecodePage(page, kBlock), values);
}

// As in a sequential vector, FL_ORDER exceptions are patched in the order they are
// stored, so positions that do not increase still decode.
TEST(PforFastLanesTest, ExceptionPositionsNeedNotIncrease) {
  const auto values = SmoothRunWithSpikes({300});
  auto page = EncodePage(values, ForcedDelta(PackingMode::kFastLanesDelta));
  constexpr size_t kPositionSize = sizeof(PforConstants::PositionType);
  const size_t positions = page.size() - 2 * (kPositionSize + sizeof(int32_t));
  const size_t exception_values = positions + 2 * kPositionSize;
  std::swap_ranges(page.begin() + positions, page.begin() + positions + kPositionSize,
                   page.begin() + positions + kPositionSize);
  std::swap_ranges(page.begin() + exception_values,
                   page.begin() + exception_values + sizeof(int32_t),
                   page.begin() + exception_values + sizeof(int32_t));
  ASSERT_EQ(DecodePage(page, kBlock), values);
}

// When a position repeats, the exception stored last is the one that stays, and
// the slot it was written for keeps its residual.
TEST(PforFastLanesTest, RepeatedExceptionPositionKeepsTheLastException) {
  auto values = SmoothRunWithSpikes({300});
  const auto options = ForcedDelta(PackingMode::kFastLanesDelta);
  const auto encoded =
      PforCompression<int32_t>::EncodeVector(values.data(), kBlock, options);
  ASSERT_EQ(encoded.info().num_exceptions(), 2);
  const int up = encoded.exception_positions()[0];
  const int down = encoded.exception_positions()[1];

  auto page = EncodePage(values, options);
  constexpr size_t kPositionSize = sizeof(PforConstants::PositionType);
  const size_t positions = page.size() - 2 * (kPositionSize + sizeof(int32_t));
  const size_t exception_values = positions + 2 * kPositionSize;
  // Store the up jump's position and value second, after a value never used.
  std::copy_n(page.begin() + positions, kPositionSize,
              page.begin() + positions + kPositionSize);
  std::copy_n(page.begin() + exception_values, sizeof(int32_t),
              page.begin() + exception_values + sizeof(int32_t));
  util::SafeStore(page.data() + exception_values,
                  bit_util::ToLittleEndian(int32_t{12345}));

  // The down jump's slot holds residual 0, so its difference is the frame.
  const auto shift = static_cast<uint32_t>(encoded.info().frame_of_reference()) -
                     static_cast<uint32_t>(encoded.exception_values()[1]);
  const int run_end = fastlanes::RunStart(down % kLanes) + kRows;
  for (int i = fastlanes::FileIndex(down); i < run_end; ++i) {
    values[i] = static_cast<int32_t>(static_cast<uint32_t>(values[i]) + shift);
  }
  ASSERT_NE(up, down);
  ASSERT_EQ(DecodePage(page, kBlock), values);
}

// A constant step with a jump packs at width 0, with the jump and the start of
// the vector as exceptions.
TEST(PforFastLanesTest, WidthZeroWithExceptions) {
  std::vector<int32_t> values(kBlock);
  for (int32_t i = 0; i < kBlock; ++i) values[i] = 7 * i + (i >= 600 ? 1000 : 0);
  const auto options = ForcedDelta(PackingMode::kFastLanesDelta);
  const auto encoded =
      PforCompression<int32_t>::EncodeVector(values.data(), kBlock, options);
  ASSERT_EQ(encoded.info().bit_width(), 0);
  ASSERT_GT(encoded.info().num_exceptions(), 0);
  ASSERT_EQ(DecodePage(EncodePage(values, options), kBlock), values);
}

// A width-0 FL_ORDER delta vector with no exceptions has every difference equal
// to the frame, slot 0 of each lane included, so lane l's step k is
// base + (k + 1) * frame, as in the sequential layout. The encoder never writes a
// nonzero frame here, so the vector is built by hand.
TEST(PforFastLanesTest, WidthZeroWithANonzeroFrame) {
  constexpr int32_t kFrame = 7;
  PforEncodedVector<int32_t> encoded;
  encoded.mutable_info() =
      PforVectorInfo<int32_t>(kFrame, /*bit_width=*/0,
                              /*num_exceptions=*/0, /*is_delta=*/true);
  // The bases of the runs in file order; lane l takes the base of its run.
  std::vector<int32_t> run_bases(kLanes);
  for (int run = 0; run < kLanes; ++run) run_bases[run] = 1000 * run - 5;
  std::vector<int32_t> bases(kLanes);
  for (int lane = 0; lane < kLanes; ++lane) {
    bases[lane] = run_bases[fastlanes::RunStart(lane) / 32];
  }
  encoded.set_start_value(run_bases[0]);
  for (int run = 1; run < kLanes; ++run) {
    encoded.mutable_lane_bases().push_back(run_bases[run]);
  }
  std::vector<uint8_t> buffer(
      PforCompression<int32_t>::SerializedVectorSize(encoded, kBlock));
  ASSERT_OK(PforCompression<int32_t>::SerializeVector(encoded, kBlock, buffer));
  std::vector<int32_t> decoded(kBlock);
  ASSERT_OK(PforCompression<int32_t>::DecodeVector(buffer, kBlock, decoded.data(),
                                                   PackingMode::kFastLanesDelta));
  for (int lane = 0; lane < kLanes; ++lane) {
    for (int step = 0; step < kRows; ++step) {
      ASSERT_EQ(decoded[fastlanes::RunStart(lane) + step],
                bases[lane] + (step + 1) * kFrame)
          << "lane " << lane << " step " << step;
    }
  }
}

// With the delta mode off there are no delta vectors for the layout to hold, so
// a page asked to use it is written sequentially and its header says so: a
// reader that does not know the layout reads it as it reads any other page.
TEST(PforFastLanesTest, WithDeltaOffThePageIsSequential) {
  std::mt19937 rng(3);
  std::vector<int32_t> noisy(2 * kBlock + 300);
  for (auto& v : noisy) v = static_cast<int32_t>(rng() % 100);
  PforEncodeOptions requested;
  requested.delta_enabled = false;
  requested.packing_mode = PackingMode::kFastLanesDelta;
  PforEncodeOptions sequential = requested;
  sequential.packing_mode = PackingMode::kForBitPack;
  const auto page = EncodePage(noisy, requested);
  ASSERT_EQ(page[0], static_cast<uint8_t>(PackingMode::kForBitPack));
  ASSERT_EQ(page, EncodePage(noisy, sequential));
  ASSERT_EQ(DecodePage(page, static_cast<int32_t>(noisy.size())), noisy);
}

// With the delta mode on, the header declares packing mode 1 even when no vector
// on the page ends up in FL_ORDER, so a page's mode depends on the options it
// was written with and not on its values.
TEST(PforFastLanesTest, WithDeltaOnThePageDeclaresTheMode) {
  std::mt19937 rng(5);
  std::vector<int32_t> noisy(kBlock);
  for (auto& v : noisy) v = static_cast<int32_t>(rng());
  PforEncodeOptions requested;
  requested.packing_mode = PackingMode::kFastLanesDelta;
  const auto page = EncodePage(noisy, requested);
  ASSERT_EQ(page[0], static_cast<uint8_t>(PackingMode::kFastLanesDelta));
  ASSERT_EQ(DecodePage(page, kBlock), noisy);
}

// The page records the mode it applied, which is the sequential one for 8-byte
// values and for a vector size other than kPforVectorSize.
TEST(PforFastLanesTest, PagesOutsideTheLayoutStaySequential) {
  {
    SCOPED_TRACE("int64");
    std::mt19937 rng(3);
    std::vector<int64_t> wide(kBlock);
    int64_t y = 0;
    for (auto& v : wide) v = (y += static_cast<int64_t>(rng() % 5));
    ExpectSequentialPage(wide, kBlock);
  }
  {
    SCOPED_TRACE("vector size 256");
    std::vector<int32_t> values(512);
    std::iota(values.begin(), values.end(), 0);
    ExpectSequentialPage(values, 256);
  }
}

// A mode-1 page holds three vectors: noise the planner packs plain, a smooth run
// it differences, and a short tail. Only the full delta vector gains lane bases.
TEST(PforFastLanesTest, PlainVectorsAndTheTailStaySequential) {
  std::mt19937 rng(9);
  std::vector<int32_t> values(2 * kBlock + 300);
  for (int32_t i = 0; i < kBlock; ++i) values[i] = static_cast<int32_t>(rng() % 1000);
  const std::vector<int32_t> run = SmoothRun(kBlock + 300, 9);
  std::copy(run.begin(), run.end(), values.begin() + kBlock);

  PforEncodeOptions fastlanes_delta;
  fastlanes_delta.packing_mode = PackingMode::kFastLanesDelta;
  const auto fastlanes = EncodePage(values, fastlanes_delta);
  const auto sequential = EncodePage(values, PforEncodeOptions{});
  ASSERT_EQ(fastlanes[0], static_cast<uint8_t>(PackingMode::kFastLanesDelta));
  ASSERT_GE(fastlanes.size(), sequential.size() + PforConstants::kLaneBaseHeaderSize);
  ASSERT_LE(fastlanes.size(), sequential.size() + PforConstants::kMaxLaneBaseBytes);
  ASSERT_EQ(DecodePage(fastlanes, static_cast<int32_t>(values.size())), values);
}

TEST(PforFastLanesTest, PlannerChargesTheLaneBases) {
  // The differences take 3 bits against more than 10 for the values, so delta
  // wins by a wide margin until the side data it carries costs more than that.
  const std::vector<int32_t> values = SmoothRun(kBlock, 13);
  std::vector<int32_t> scratch(kBlock);
  const auto no_bases =
      ChooseVectorPlan<int32_t>(values.data(), kBlock, scratch.data(), true, false, 0);
  ASSERT_TRUE(no_bases.delta);
  const auto costly_bases = ChooseVectorPlan<int32_t>(
      values.data(), kBlock, scratch.data(), true, false, int64_t{1} << 20);
  ASSERT_FALSE(costly_bases.delta);
}

// As PforTest.PlannedSizeMatchesEncodedSize, with the lane bases an FL_ORDER
// vector adds.
TEST(PforFastLanesTest, PlannedSizeMatchesEncodedSize) {
  std::vector<std::vector<int32_t>> inputs;
  inputs.push_back(SmoothRun(kBlock, 21));
  inputs.push_back(SmoothRun(kBlock, 23));
  for (int step : {0, kRows - 1}) {
    for (int32_t i = fastlanes::RunStart(5) + step; i < kBlock; ++i) {
      inputs.back()[i] += 1'000'000;
    }
  }
  inputs.emplace_back(kBlock);
  for (int32_t i = 0; i < kBlock; ++i) inputs.back()[i] = 7 * i;
  std::mt19937 rng(25);
  inputs.emplace_back(kBlock);
  for (auto& v : inputs.back()) v = static_cast<int32_t>(rng() % 1000);

  PforEncodeOptions options;
  options.packing_mode = PackingMode::kFastLanesDelta;
  for (size_t i = 0; i < inputs.size(); ++i) {
    SCOPED_TRACE("input " + std::to_string(i));
    const std::vector<int32_t>& values = inputs[i];
    const int64_t lane_base_bits = 8 * StoredLaneBaseBytes(values);
    std::vector<int32_t> scratch(kBlock);
    const PforVectorPlan<int32_t> plan = ChooseVectorPlan<int32_t>(
        values.data(), kBlock, scratch.data(), /*delta_enabled=*/true,
        /*force_delta=*/false, lane_base_bits);
    ASSERT_EQ((plan.cost_bits - static_cast<int64_t>(kBlock) * plan.bit_width) % 8, 0);

    const auto encoded =
        PforCompression<int32_t>::EncodeVector(values.data(), kBlock, options);
    EXPECT_EQ(encoded.info().is_delta(), plan.delta);
    EXPECT_EQ(encoded.lane_bases().size(),
              plan.delta ? static_cast<size_t>(PforConstants::kStoredLaneBases) : 0);
    EXPECT_EQ(PlannedVectorBytes(plan, kBlock),
              PforCompression<int32_t>::SerializedVectorSize(encoded, kBlock));
  }
}

TEST(PforFastLanesTest, RejectsModeOneWithEightByteValues) {
  std::vector<int64_t> wide(kBlock, 1);
  int64_t size = PforWrapper<int64_t>::GetMaxCompressedSize(kBlock).ValueOrDie();
  std::vector<uint8_t> page(size);
  ASSERT_OK(PforWrapper<int64_t>::Encode(wide.data(), kBlock, page.data(), &size));
  page[0] = static_cast<uint8_t>(PackingMode::kFastLanesDelta);
  std::vector<int64_t> decoded(kBlock);
  ASSERT_RAISES(Invalid,
                PforWrapper<int64_t>::Decode(page.data(), size, kBlock, decoded.data()));
}

TEST(PforFastLanesTest, RejectsModeOneWithAnotherVectorSize) {
  auto page =
      EncodePage(std::vector<int32_t>(kBlock, 1), ForcedDelta(PackingMode::kForBitPack));
  page[0] = static_cast<uint8_t>(PackingMode::kFastLanesDelta);
  page[1] = 8;  // log2 of a vector size the layout has no definition for
  std::vector<int32_t> decoded(kBlock);
  ASSERT_RAISES(Invalid, PforWrapper<int32_t>::Decode(page.data(), page.size(), kBlock,
                                                      decoded.data()));
}

TEST(PforFastLanesTest, RejectsTruncatedLaneBases) {
  const std::vector<int32_t> values = SmoothRun(kBlock, 17);
  const auto page = EncodePage(values, ForcedDelta(PackingMode::kFastLanesDelta));
  const auto lane_base_bytes = static_cast<size_t>(StoredLaneBaseBytes(values));
  ASSERT_GT(lane_base_bytes, static_cast<size_t>(PforConstants::kLaneBaseHeaderSize));
  // The bases follow the header, the one offset, the vector info and the start
  // value. A page that ends inside them must be an error, not a short read.
  const size_t bases_start = PforConstants::kHeaderSize + sizeof(int32_t) +
                             PforVectorInfo<int32_t>::kStoredSize + sizeof(int32_t);
  for (size_t kept :
       {size_t{0}, size_t{4}, static_cast<size_t>(PforConstants::kLaneBaseHeaderSize),
        lane_base_bytes - 1}) {
    SCOPED_TRACE(kept);
    std::vector<int32_t> decoded(kBlock);
    ASSERT_RAISES(Invalid, PforWrapper<int32_t>::Decode(
                               page.data(), static_cast<int64_t>(bases_start + kept),
                               kBlock, decoded.data()));
  }
}

TEST(PforFastLanesTest, RejectsOutOfRangeLaneBaseWidth) {
  auto page =
      EncodePage(SmoothRun(kBlock, 17), ForcedDelta(PackingMode::kFastLanesDelta));
  const size_t base_width_offset = PforConstants::kHeaderSize + sizeof(int32_t) +
                                   PforVectorInfo<int32_t>::kStoredSize +
                                   sizeof(int32_t) + sizeof(uint32_t);
  for (uint8_t bad_width : {uint8_t{33}, uint8_t{255}}) {
    SCOPED_TRACE(static_cast<int>(bad_width));
    page[base_width_offset] = bad_width;
    std::vector<int32_t> decoded(kBlock);
    const Status status = PforWrapper<int32_t>::Decode(
        page.data(), static_cast<int64_t>(page.size()), kBlock, decoded.data());
    ASSERT_RAISES(Invalid, status);
    EXPECT_NE(status.message().find("PFOR lane base width out of range"),
              std::string::npos)
        << status.message();
  }
}

TEST(PforFastLanesTest, VectorReaderDecodesTheVectorsOfAFastLanesPage) {
  const std::vector<int32_t> values = SmoothRun(2 * kBlock + 300, 19);
  const auto n = static_cast<int32_t>(values.size());
  const auto page = EncodePage(values, ForcedDelta(PackingMode::kFastLanesDelta));
  ASSERT_OK_AND_ASSIGN(auto reader, PforWrapper<int32_t>::VectorReader::Open(page));
  std::vector<int32_t> decoded(n);
  for (int32_t v = 0; v < reader.num_vectors(); ++v) {
    ASSERT_OK(reader.DecodeVector(
        v, std::span<int32_t>(decoded).subspan(static_cast<size_t>(v) * kBlock)));
  }
  ASSERT_EQ(decoded, values);
}

}  // namespace arrow::util::pfor
