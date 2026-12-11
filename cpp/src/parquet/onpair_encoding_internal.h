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
// An OnPair column chunk has one dictionary, trained on all of the chunk's values, so
// no data page can be encoded before the last value is known. The encoder therefore
// keeps the chunk's values and only marks where each page ends; the column writer
// keeps each page's levels and statistics, and when the chunk closes asks the encoder
// for the dictionary page and then for every page's values.

#pragma once

#include <cstdint>
#include <memory>

#include "parquet/encoding.h"
#include "parquet/platform.h"

namespace parquet {

class ColumnDescriptor;

class OnPairChunkEncoder {
 public:
  virtual ~OnPairChunkEncoder() = default;

  /// Train the chunk's dictionary on every value put so far and return the dictionary
  /// page body. Returns null when OnPair would not store the chunk in fewer bytes than
  /// PLAIN, as on near-random values; PageValues then returns PLAIN values.
  virtual std::shared_ptr<::arrow::Buffer> FinishChunk() = 0;

  /// Tokens in the dictionary FinishChunk returned, for the dictionary page header.
  virtual int32_t num_dictionary_tokens() const = 0;

  /// The values of page `k`, in the order FlushValues closed the pages: OnPair page
  /// bodies after a dictionary, PLAIN values when FinishChunk returned null.
  virtual std::shared_ptr<::arrow::Buffer> PageValues(int64_t k) = 0;
};

/// A decoder for ONPAIR data pages against the dictionary page body `dictionary`.
std::unique_ptr<TypedDecoder<ByteArrayType>> MakeOnPairDecoder(
    const ColumnDescriptor* descr, const uint8_t* dictionary, int64_t dictionary_size,
    ::arrow::MemoryPool* pool);

}  // namespace parquet
