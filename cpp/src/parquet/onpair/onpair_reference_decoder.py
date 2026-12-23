# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

"""A second OnPair reader, written from OnPairFormat.md alone.

It shares no code with the C++ reader, so the two agreeing on the fixtures shows the
format document is enough to read the format. It decodes every chunk in a fixture
directory and compares the values with <name>.values; it also checks that a few
malformed pages from the document's Malformed input section are rejected.

Usage: python3 onpair_reference_decoder.py <fixture directory>
"""

import sys
from pathlib import Path

MAX_TOKENS = 65536
MAX_INT32 = 2**31 - 1


class Malformed(Exception):
    pass


def varint(data, pos):
    value = 0
    for k in range(10):
        if pos >= len(data):
            raise Malformed("truncated varint")
        b = data[pos]
        pos += 1
        if k == 9 and b > 1:
            raise Malformed("varint overflows 64 bits")
        value |= (b & 0x7F) << (7 * k)
        if b < 0x80:
            return value, pos
    raise Malformed("varint longer than 10 bytes")


def section_size(n, bits):
    return (n * bits + 7) // 8


def unpack(section, n, bits):
    """n values of `bits` bits, least significant bit first."""
    as_int = int.from_bytes(section, "little")
    mask = (1 << bits) - 1
    return [(as_int >> (i * bits)) & mask for i in range(n)]


def code_width(n):
    return 1 if n <= 1 else (n - 1).bit_length()


def parse_dictionary(data):
    if len(data) < 1 or data[0] != 1:
        raise Malformed("dictionary version")
    n, pos = varint(data, 1)
    if n > MAX_TOKENS:
        raise Malformed("too many tokens")
    lengths_size = section_size(n, 4)
    if len(data) - pos < lengths_size:
        raise Malformed("token lengths truncated")
    lengths = [v + 1 for v in unpack(data[pos:pos + lengths_size], n, 4)]
    pos += lengths_size
    if len(data) - pos != sum(lengths):
        raise Malformed("dictionary size")
    tokens = []
    for length in lengths:
        tokens.append(data[pos:pos + length])
        pos += length
    return tokens


def decode_page(page, tokens):
    if len(page) < 3 or page[0] != 1:
        raise Malformed("page version")
    c, x = page[1], page[2]
    if not (1 <= c <= 32 and 1 <= x <= 32):
        raise Malformed("bit width")
    r, pos = varint(page, 3)
    m, pos = varint(page, pos)
    d, pos = varint(page, pos)
    if r > MAX_INT32 or d > MAX_INT32 or d < m or d > 16 * m:
        raise Malformed("header values")
    if not tokens and m != 0:
        raise Malformed("codes with an empty dictionary")
    w = code_width(len(tokens))
    sizes = [section_size(r, c), section_size((r + 63) // 64, x), section_size(m, w)]
    if len(page) - pos != sum(sizes):
        raise Malformed("page size")
    counts = unpack(page[pos:pos + sizes[0]], r, c)
    pos += sizes[0]
    index = unpack(page[pos:pos + sizes[1]], (r + 63) // 64, x)
    pos += sizes[1]
    codes = unpack(page[pos:pos + sizes[2]], m, w)
    if sum(counts) != m:
        raise Malformed("counts do not sum to the code count")
    values, start = [], 0
    for i, count in enumerate(counts):
        if i % 64 == 0 and index[i // 64] != start:
            raise Malformed("row index entry")
        value = bytearray()
        for code in codes[start:start + count]:
            if code >= len(tokens):
                raise Malformed("code past the dictionary")
            value += tokens[code]
        values.append(bytes(value))
        start += count
    if sum(len(v) for v in values) != d:
        raise Malformed("decoded size")
    return values


def check_fixtures(directory):
    failures = 0
    names = sorted(p.name[:-len(".dictionary")] for p in directory.glob("*.dictionary"))
    for name in names:
        tokens = parse_dictionary((directory / f"{name}.dictionary").read_bytes())
        got, k = [], 0
        while (directory / f"{name}.page{k}").exists():
            got += decode_page((directory / f"{name}.page{k}").read_bytes(), tokens)
            k += 1
        lines = (directory / f"{name}.values").read_text().splitlines()
        if any(not line.startswith("=") for line in lines):
            raise Malformed(f"{name}.values: a line does not start with '='")
        want = [bytes.fromhex(line[1:]) for line in lines]
        ok = got == want
        failures += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {len(tokens)} tokens, {k} pages, "
              f"{len(got)} values")
    return failures, names


def check_rejections(directory):
    """Pages from the document's reject list, made from the documented fixture."""
    tokens = parse_dictionary((directory / "documented.dictionary").read_bytes())
    good = (directory / "documented.page0").read_bytes()

    def with_byte(i, v):
        page = bytearray(good)
        page[i] = v
        return bytes(page)

    cases = {
        "version": with_byte(0, 2),
        "count width": with_byte(1, 0),
        "index width": with_byte(2, 33),
        "decoded size below codes": with_byte(5, 3),
        "page size": good + b"\0",
        "counts sum": with_byte(6, 0x12),
        "row index": with_byte(7, 1),
        "code past the dictionary": with_byte(8, 0x27),
        "decoded size": with_byte(5, 8),
    }
    failures = 0
    for name, page in cases.items():
        try:
            decode_page(page, tokens)
            print(f"FAIL accepted: {name}")
            failures += 1
        except Malformed:
            pass
    print(f"{'ok  ' if failures == 0 else 'FAIL'} {len(cases)} malformed pages rejected")
    return failures


def main():
    directory = Path(sys.argv[1])
    failures, names = check_fixtures(directory)
    if not names:
        print("FAIL no fixtures found")
        return 1
    failures += check_rejections(directory)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
