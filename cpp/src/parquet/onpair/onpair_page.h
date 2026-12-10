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

// The stored form of an OnPair column chunk: one dictionary page and its data pages.
// OnPairFormat.md specifies the bytes; this header reads and writes them.
//
// Every reader here checks a page completely before it writes output, and reads
// nothing outside the buffer it is given: callers need no padding after a page or a
// dictionary. A malformed input throws std::invalid_argument. Output buffers still
// take kDecodePadding bytes past the decoded length, which the decoder over-stores.

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "parquet/onpair/onpair.h"

namespace parquet::onpair {

/// The format version every page and dictionary starts with.
constexpr uint8_t kFormatVersion = 1;

/// A data page records the code offset of every kRowIndexStride-th row.
constexpr size_t kRowIndexStride = 64;

/// Limits a reader enforces. A page decodes into an Arrow string array, whose
/// offsets are 32-bit.
constexpr uint64_t kMaxPageRows = std::numeric_limits<int32_t>::max();
constexpr uint64_t kMaxPageDecodedBytes = std::numeric_limits<int32_t>::max();
constexpr uint64_t kMaxDictionaryTokens = uint64_t{1} << 16;

/// The dictionary page body: version, token count, token lengths and token bytes.
std::vector<uint8_t> SerializeDictionary(const CompactDictionary& dict);

/// Parse and check a dictionary page body. The result owns padded token bytes, so
/// it can be handed to StridedDictionary::Build directly.
CompactDictionary ParseDictionary(const uint8_t* data, size_t size);

/// Stored bytes of SerializeDictionary(dict), without building it.
size_t SerializedDictionaryBytes(const CompactDictionary& dict);

/// The data page body for rows [first_row, first_row + num_rows) of `col`, coded
/// against `col.dict`.
std::vector<uint8_t> EncodePage(const Column& col, size_t first_row, size_t num_rows);

/// Stored bytes of EncodePage(col, first_row, num_rows), without building it.
size_t EncodedPageBytes(const Column& col, size_t first_row, size_t num_rows);

/// A parsed data page: the header and where each section starts. Pointers refer to
/// the caller's buffer.
struct PageView {
  uint8_t code_bits = 0;
  uint8_t count_bits = 0;
  uint8_t index_bits = 0;
  uint64_t num_rows = 0;
  uint64_t num_codes = 0;
  uint64_t decoded_bytes = 0;
  const uint8_t* counts = nullptr;
  size_t counts_size = 0;
  const uint8_t* index = nullptr;
  size_t index_size = 0;
  const uint8_t* codes = nullptr;
  size_t codes_size = 0;
};

/// Parse a data page body and check its header and section sizes against each other
/// and against a dictionary of `num_tokens` tokens. Does not read the sections; the
/// decoders check those.
PageView ParsePage(const uint8_t* page, size_t page_size, size_t num_tokens);

/// Decode every row of a page into concatenated bytes and num_rows + 1 offsets from
/// zero, the layout of an Arrow string array. Checks the whole page first: the code
/// counts add up to the code count, the row index agrees with them, every code is in
/// the dictionary and the tokens add up to decoded_bytes. `out_capacity` must be at
/// least decoded_bytes + kDecodePadding and `offsets` must hold num_rows + 1 entries.
/// Returns decoded_bytes.
size_t DecodePage(const StridedDictionary& dict, const uint8_t* page, size_t page_size,
                  uint8_t* out, size_t out_capacity, int32_t* offsets);

/// Decode one row of a page without the rows before it, through the row index.
/// Checks only what the row touches: its index entry, at most 63 code counts and its
/// own codes. A page whose index disagrees with its counts can therefore return the
/// bytes of another row, but never reads or writes outside the buffers.
/// `out_capacity` must hold the row's codes at kMaxTokenSize bytes each plus
/// kDecodePadding. Returns the row's byte length.
size_t DecodeRow(const StridedDictionary& dict, const uint8_t* page, size_t page_size,
                 size_t row, uint8_t* out, size_t out_capacity);

/// The bytes of the per-row code counts and the row index for rows with these code
/// counts, as EncodePage stores them.
size_t RowLocatorBytes(const uint32_t* row_offsets, size_t num_rows);

}  // namespace parquet::onpair
