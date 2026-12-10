// Licensed to the Apache Software Foundation (ASF) under one or more
// contributor license agreements. See the NOTICE file distributed with this
// work for additional information regarding copyright ownership. The ASF
// licenses this file to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
// WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
// License for the specific language governing permissions and limitations
// under the License.

// Tests the selection and re-encoding performed by CompressAuto: the returned column
// must be the smallest candidate's.
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "parquet/onpair/onpair.h"

namespace op = parquet::onpair;

namespace {

int failures = 0;

void Check(bool ok, const char* what) {
  if (!ok) {
    std::printf("  FAIL %s\n", what);
    ++failures;
  }
}

struct Rows {
  std::vector<uint8_t> bytes;
  std::vector<uint32_t> offsets{0};
  void Add(const std::string& s) {
    bytes.insert(bytes.end(), s.begin(), s.end());
    offsets.push_back(static_cast<uint32_t>(bytes.size()));
  }
  size_t n() const { return offsets.size() - 1; }
};

// Enough shared structure that the trainer has pairs worth taking, and enough
// distinct tail that a wide budget can spend more codes than a narrow one.
Rows MakeCorpus() {
  static const char* kHosts[] = {"example.com", "mail.example.org", "shop.acme.io"};
  Rows r;
  uint64_t x = 12345;
  for (int i = 0; i < 60000; ++i) {
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    char buf[96];
    std::snprintf(buf, sizeof(buf), "user_%06u@%s/session/%08x", i % 40000, kHosts[i % 3],
                  static_cast<unsigned>(x >> 32));
    r.Add(buf);
  }
  return r;
}

bool RoundTrips(const op::Column& col, const Rows& r) {
  const size_t width = op::CodeWidth(col.dict.num_tokens());
  std::vector<uint32_t> wide(col.codes.begin(), col.codes.end());
  std::vector<uint8_t> packed = op::PackValues(wide.data(), wide.size(), width);
  std::vector<uint8_t> out(op::DecodedLen(col) + r.bytes.size() + op::kDecodePadding, 0);
  const size_t w = op::DecompressPacked(col.dict, packed.data(), packed.size(),
                                        col.codes.size(), width, out.data(), out.size());
  return w == r.bytes.size() && std::memcmp(out.data(), r.bytes.data(), w) == 0;
}

void TestReportMatchesColumn(const Rows& r) {
  op::BudgetSearchOptions opts;
  op::SelectionReport rep;
  op::Column col = op::CompressAuto(r.bytes.data(), r.bytes.size(), r.offsets.data(),
                                    r.n(), opts, &rep);

  Check(rep.candidates.size() == 2, "the default trains two budgets");
  Check(rep.chosen < rep.candidates.size(), "the chosen index is in range");
  const op::BudgetCandidate& c = rep.candidates[rep.chosen];
  Check(col.dict.num_tokens() == c.num_tokens,
        "the returned dictionary matches the choice");
  Check(col.codes.size() == c.num_codes, "the returned code stream matches the choice");
  Check(op::CodeWidth(col.dict.num_tokens()) == c.code_width,
        "reported code width is the real one");
  Check(RoundTrips(col, r), "the chosen column round-trips");

  for (const auto& o : rep.candidates) {
    Check(o.stored_bytes >= c.stored_bytes, "the chosen candidate is the smallest");
  }
  Check(c.stored_bytes == op::VaryingStoredBytes(col),
        "the chosen candidate's size is the returned column's");
  Check(rep.distinct_dictionaries <= rep.candidates.size(),
        "deduplication cannot train extra candidates");
  Check(rep.encode_s > 0, "the report times the call");
}

void TestSingleRungLadder(const Rows& r) {
  // A single-candidate range must agree with Compress at that budget.
  op::BudgetSearchOptions one;
  one.budgets = {11};
  op::SelectionReport rep;
  op::Column via_auto = op::CompressAuto(r.bytes.data(), r.bytes.size(), r.offsets.data(),
                                         r.n(), one, &rep);

  op::Config cfg = one.base;
  cfg.max_dict_bits = 11;
  op::Column direct =
      op::Compress(r.bytes.data(), r.bytes.size(), r.offsets.data(), r.n(), cfg);

  Check(rep.candidates.size() == 1, "a single budget trains one candidate");
  Check(via_auto.dict.bytes == direct.dict.bytes && via_auto.codes == direct.codes,
        "a single budget equals Compress at that budget");
  Check(rep.candidates[0].stored_bytes == op::VaryingStoredBytes(direct),
        "the default stored size is VaryingStoredBytes of that column");
}

void TestBudgetsAreChecked(const Rows& r) {
  for (const std::vector<uint8_t>& budgets :
       {std::vector<uint8_t>{}, std::vector<uint8_t>{7}, std::vector<uint8_t>{12, 17}}) {
    op::BudgetSearchOptions opts;
    opts.budgets = budgets;
    bool threw = false;
    try {
      op::CompressAuto(r.bytes.data(), r.bytes.size(), r.offsets.data(), r.n(), opts);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    Check(threw, "an empty list or a budget outside 8..16 is rejected");
  }
}

void TestCodeWidth() {
  Check(op::CodeWidth(0) == 1 && op::CodeWidth(1) == 1,
        "an empty or unit dictionary is 1 bit");
  Check(op::CodeWidth(256) == 8, "256 tokens fit in 8 bits");
  Check(op::CodeWidth(257) == 9, "257 do not");
  Check(op::CodeWidth(65536) == 16, "a saturated 16-bit dictionary is 16 bits");
}

}  // namespace

int main() {
  std::printf("CompressAuto tests\n");
  Rows r = MakeCorpus();
  TestCodeWidth();
  TestReportMatchesColumn(r);
  TestSingleRungLadder(r);
  TestBudgetsAreChecked(r);
  std::printf("%s (%d failures)\n", failures == 0 ? "PASS" : "FAIL", failures);
  return failures == 0 ? 0 : 1;
}
