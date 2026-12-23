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

// libFuzzer target for the OnPair readers. An input is a dictionary page and a data
// page: two bytes giving the dictionary's size, little-endian, the dictionary, then
// the page. Each is copied into a heap block of exactly its size, so a read past
// either is caught by AddressSanitizer. The dictionary is parsed, the page's code
// counts and row index checked, its first, middle and last values read alone and the
// page decoded whole; a malformed input must throw ParquetException and nothing else.
//
// Seeds: parquet-onpair-generate-fuzz-corpus writes the test chunks in this layout.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "parquet/exception.h"
#include "parquet/onpair/onpair.h"
#include "parquet/onpair/onpair_page.h"

namespace op = parquet::onpair;

namespace {

// Larger pages are valid but would only spend the fuzzer's time allocating.
constexpr uint64_t kMaxFuzzBytes = uint64_t{1} << 24;

std::unique_ptr<uint8_t[]> Exact(const uint8_t* data, size_t size) {
  std::unique_ptr<uint8_t[]> out(new uint8_t[size == 0 ? 1 : size]);
  if (size != 0) std::memcpy(out.get(), data, size);
  return out;
}

void Run(const uint8_t* data, size_t size) {
  if (size < 2) return;
  const size_t dict_size = size_t{data[0]} | (size_t{data[1]} << 8);
  if (dict_size > size - 2) return;
  const auto dict_bytes = Exact(data + 2, dict_size);
  const size_t page_size = size - 2 - dict_size;
  const auto page = Exact(data + 2 + dict_size, page_size);

  op::StridedDictionary view;
  view.Build(op::ParseDictionary(dict_bytes.get(), dict_size));
  op::PageView v = op::ParsePage(page.get(), page_size, view.num_tokens());
  if (v.decoded_bytes > kMaxFuzzBytes || v.num_rows > kMaxFuzzBytes) return;

  const size_t row_cap =
      static_cast<size_t>(v.num_codes) * op::kMaxTokenSize + op::kDecodePadding;
  std::vector<uint8_t> row(row_cap);
  op::CheckCountsAndIndex(&v);
  for (uint64_t r : {uint64_t{0}, v.num_rows / 2, v.num_rows - 1}) {
    if (r >= v.num_rows) continue;
    try {
      op::DecodeRow(view, v, static_cast<size_t>(r), row.data(), row.size());
    } catch (const parquet::ParquetException&) {
    }
  }
  std::vector<uint8_t> out(static_cast<size_t>(v.decoded_bytes) + op::kDecodePadding);
  std::vector<int32_t> offsets(static_cast<size_t>(v.num_rows) + 1);
  op::DecodePage(view, page.get(), page_size, out.data(), out.size(), offsets.data());
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  try {
    Run(data, size);
  } catch (const parquet::ParquetException&) {
  }
  return 0;
}
