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

// A command line executable that writes the OnPair test chunks of test_util.h, either
// as seed corpus files for parquet-onpair-page-fuzz or, with -fixtures, as the files
// of onpair/fixtures.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "arrow/io/file.h"
#include "arrow/result.h"
#include "arrow/status.h"
#include "arrow/util/io_util.h"
#include "arrow/util/macros.h"
#include "parquet/onpair/onpair_page.h"
#include "parquet/onpair/test_util.h"

namespace arrow {

using ::parquet::onpair::EncodePage;
using ::parquet::onpair::SerializeDictionary;
using ::parquet::onpair::test::Fixture;
using ::parquet::onpair::test::Fixtures;

Status WriteFile(const std::string& path, const std::string& bytes) {
  ARROW_ASSIGN_OR_RAISE(auto file, io::FileOutputStream::Open(path));
  RETURN_NOT_OK(file->Write(bytes.data(), static_cast<int64_t>(bytes.size())));
  return file->Close();
}

std::string AsString(const std::vector<uint8_t>& bytes) {
  return std::string(bytes.begin(), bytes.end());
}

// The pages of `fixture`, in order.
std::vector<std::string> Pages(const Fixture& fixture) {
  std::vector<std::string> pages;
  const size_t rows = fixture.col.num_rows();
  for (size_t first = 0; first < rows; first += fixture.rows_per_page) {
    const size_t n = std::min(fixture.rows_per_page, rows - first);
    pages.push_back(AsString(EncodePage(fixture.col, first, n)));
  }
  return pages;
}

// The fuzzer's input layout: the dictionary's size in two bytes, little-endian, the
// dictionary, then one page.
Status WriteSeeds(const std::string& dir) {
  for (const Fixture& fixture : Fixtures()) {
    const std::string dict = AsString(SerializeDictionary(fixture.col.dict));
    const std::vector<std::string> pages = Pages(fixture);
    for (size_t k = 0; k < pages.size(); ++k) {
      std::string seed{static_cast<char>(dict.size()),
                       static_cast<char>(dict.size() >> 8)};
      seed += dict;
      seed += pages[k];
      RETURN_NOT_OK(WriteFile(dir + "/" + fixture.name + "." + std::to_string(k), seed));
    }
  }
  return Status::OK();
}

Status WriteFixtures(const std::string& dir) {
  for (const Fixture& fixture : Fixtures()) {
    const std::string base = dir + "/" + fixture.name;
    RETURN_NOT_OK(
        WriteFile(base + ".dictionary", AsString(SerializeDictionary(fixture.col.dict))));
    const std::vector<std::string> pages = Pages(fixture);
    for (size_t k = 0; k < pages.size(); ++k) {
      RETURN_NOT_OK(WriteFile(base + ".page" + std::to_string(k), pages[k]));
    }
    std::string values;
    for (const std::string& v :
         ::parquet::onpair::test::RowValues(fixture.col, 0, fixture.col.num_rows())) {
      values += "=" + ::parquet::onpair::test::Hex(v) + "\n";
    }
    RETURN_NOT_OK(WriteFile(base + ".values", values));
  }
  return Status::OK();
}

Status DoMain(bool fixtures, const std::string& out_dir) {
  ARROW_ASSIGN_OR_RAISE(auto dir_fn, internal::PlatformFilename::FromString(out_dir));
  RETURN_NOT_OK(internal::CreateDir(dir_fn));
  return fixtures ? WriteFixtures(out_dir) : WriteSeeds(out_dir);
}

ARROW_NORETURN void Usage() {
  std::cerr << "Usage: parquet-onpair-generate-fuzz-corpus [-fixtures] "
            << "<output directory>" << std::endl;
  std::exit(2);
}

int Main(int argc, char** argv) {
  bool fixtures = false;
  if (argc == 3 && std::string(argv[1]) == "-fixtures") {
    fixtures = true;
  } else if (argc != 2) {
    Usage();
  }
  Status st = DoMain(fixtures, argv[argc - 1]);
  if (!st.ok()) {
    std::cerr << st.ToString() << std::endl;
    return 1;
  }
  return 0;
}

}  // namespace arrow

int main(int argc, char** argv) { return ::arrow::Main(argc, argv); }
