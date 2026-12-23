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

// What the column writer and reader need from the experimental ONPAIR encoding, whose
// layout onpair/OnPairFormat.md specifies.
//
// An OnPair column chunk has one dictionary, and no data page can be encoded before it
// is trained. The encoder therefore holds the chunk's first values and marks where
// each page ends; the column writer holds each of those pages' levels and statistics.
// When the chunk closes, or what both hold reaches OnPairHoldLimit() bytes (value
// bytes, their offsets, page boundaries, levels and statistics), the writer trains the
// dictionary on the held values and writes the dictionary page and the held pages.
// Pages after that are encoded as they are cut, against the same dictionary, so a
// chunk of any size holds about the limit plus one page.
//
// The held values also decide between ONPAIR and PLAIN for the whole chunk, priced
// after the column's compressor. A chunk larger than the limit is decided on its first
// values only, so if the rest is distributed differently the chunk can end up larger
// than it would be as PLAIN.

#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "parquet/encoding.h"
#include "parquet/platform.h"

namespace parquet {

class ColumnDescriptor;

class OnPairChunkEncoder {
 public:
  virtual ~OnPairChunkEncoder() = default;

  /// Whether the encoder still holds values for training.
  virtual bool holding() const = 0;

  /// Bytes the encoder holds while holding: the values, 4 bytes of offset each, and
  /// the page boundaries.
  virtual int64_t held_bytes() const = 0;

  /// Train the dictionary on the held values. With `whole_chunk`, nothing follows and
  /// the dictionary keeps only the tokens the chunk uses; otherwise it also keeps every
  /// single-byte token, so the values still to come can be coded with it.
  virtual void Train(bool whole_chunk) = 0;

  /// The dictionary page body, after Train.
  virtual std::shared_ptr<::arrow::Buffer> DictionaryPage() = 0;

  /// Tokens in the dictionary, for the dictionary page header.
  virtual int32_t num_dictionary_tokens() const = 0;

  /// Pages FlushValues closed while holding, in order.
  virtual int64_t num_held_pages() const = 0;

  /// The values of held page `k`, after Train: an ONPAIR page body, or PLAIN values
  /// when `plain`.
  virtual std::shared_ptr<::arrow::Buffer> HeldPageValues(int64_t k, bool plain) = 0;

  /// Release the held values. From here FlushValues returns each page's values,
  /// ONPAIR against the trained dictionary, or PLAIN when `plain`.
  virtual void Stream(bool plain) = 0;
};

/// Estimated bytes an ONPAIR encoder holds before it trains: 64 MiB, unless a test
/// set it.
PARQUET_EXPORT
int64_t OnPairHoldLimit();

/// For tests and benchmarks: the hold limit of encoders made after this call. Global and
/// unsynchronized: call it only while no other thread is writing.
PARQUET_EXPORT
void SetOnPairHoldLimitForTesting(int64_t bytes);

/// For benchmarks: the code widths, in bits, that encoders made after this call train
/// before keeping the one that stores the chunk smallest. 12 and 16 by default; empty
/// restores the default. Global and unsynchronized, like SetOnPairHoldLimitForTesting.
PARQUET_EXPORT
void SetOnPairWidthsForTesting(std::vector<uint8_t> widths);

/// A decoder for ONPAIR data pages against the dictionary page body `dictionary`.
PARQUET_EXPORT
std::unique_ptr<TypedDecoder<ByteArrayType>> MakeOnPairDecoder(
    const ColumnDescriptor* descr, const uint8_t* dictionary, int64_t dictionary_size,
    ::arrow::MemoryPool* pool);

}  // namespace parquet
