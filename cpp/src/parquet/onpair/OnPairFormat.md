<!---
  Licensed to the Apache Software Foundation (ASF) under one
  or more contributor license agreements.  See the NOTICE file
  distributed with this work for additional information
  regarding copyright ownership.  The ASF licenses this file
  to you under the Apache License, Version 2.0 (the
  "License"); you may not use this file except in compliance
  with the License.  You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

  Unless required by applicable law or agreed to in writing,
  software distributed under the License is distributed on an
  "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
  KIND, either express or implied.  See the License for the
  specific language governing permissions and limitations
  under the License.
-->

# OnPair page format, version 1

OnPair is an experimental BYTE_ARRAY encoding. The Parquet format has not assigned it an
encoding id; this build writes it under a private id, and a reader that does not know that
id must reject the column chunk. This document specifies the bytes of an OnPair column
chunk so that another implementation can read them.

A column chunk holds one dictionary page and any number of data pages. The dictionary maps
codes to tokens. A data page stores, for each non-null value, a sequence of codes; the value
is the concatenation of their tokens. Nulls are not stored in OnPair data; Parquet's
definition levels carry them as for any encoding.

## Conventions

- **Varint:** unsigned LEB128, at most 10 bytes, of a value that fits in 64 bits. A
  reader rejects an encoding longer than 10 bytes or whose tenth byte is above 1.
- **Bit-packed section:** n values of b bits each, 1 ≤ b ≤ 32, written least significant
  bit first. Value i occupies bits i·b to i·b + b − 1 of the section, where bit k is bit
  (k mod 8) of byte ⌊k / 8⌋. The section is ⌈n·b / 8⌉ bytes; the unused high bits of its
  last byte are zero when written and ignored when read.
- Sections follow each other with no padding and no alignment. Nothing follows the last
  section of a page or dictionary: its size is exactly the sum of its parts.
- The layout does not depend on the byte order of the machine that wrote it.

## Dictionary page

| Field | Size | Meaning |
|---|---|---|
| version | 1 byte | 1 |
| token count n | varint | 0 ≤ n ≤ 65,536 |
| token lengths | bit-packed, n values of 4 bits | token t is (value t) + 1 bytes long, 1 to 16 |
| token bytes | sum of the lengths | the tokens, concatenated in id order |

A token's id is its position, from 0. The code width w of the chunk is ⌈log₂ n⌉, and 1 when
n ≤ 1. Tokens need not be distinct and need not include every byte value. A dictionary of no
tokens is valid only for a chunk whose pages have no codes, which is a chunk whose values are
all empty.

## Data page

| Field | Size | Meaning |
|---|---|---|
| version | 1 byte | 1 |
| count width c | 1 byte | 1 ≤ c ≤ 32 |
| index width x | 1 byte | 1 ≤ x ≤ 32 |
| value count r | varint | non-null values in the page, at most 2³¹ − 1 |
| code count m | varint | codes in the page |
| decoded size d | varint | bytes of all values, at most 2³¹ − 1 |
| code counts | bit-packed, r values of c bits | codes of each value, in order |
| row index | bit-packed, ⌈r / 64⌉ values of x bits | entry k is the number of codes before value 64·k |
| codes | bit-packed, m values of w bits | every value's codes, in value order |

Value i consists of codes s to s + count(i) − 1, where s is the sum of the counts before it.
The row index lets a reader find s for any value from one entry and at most 63 counts,
without decoding the values before it. Entry 0 is always 0.

## What a reader must reject

A reader decoding a whole page must reject it if any of these holds. It may write output
before it detects the problem; that output is then unspecified, and the page yields no
values.

- the version is not 1, or c or x is outside 1 to 32;
- r or d exceeds 2³¹ − 1, or d < m, or d > 16·m;
- the dictionary has no tokens and m is not 0;
- the page size differs from the header plus the three section sizes;
- the code counts do not sum to m;
- a row index entry differs from the number of codes before its value;
- a code is n or more;
- the token lengths of the page's codes do not sum to d.

A reader of single values must, once per page and before its first value, check the header
and section sizes, that the code counts sum to m and that every row index entry matches
them. It may then read any value from its index entry and at most 63 counts, checking that
value's codes against the dictionary as it decodes them.

A dictionary page must be rejected if its version is not 1, n exceeds 65,536, or its
size differs from the version, the varint, ⌈n / 2⌉ bytes of lengths and the token bytes.

## Writer choices

A writer chooses the dictionary, the code of each value and the count and index widths. The
reference writer trains the dictionary on the chunk's values, tokenizes each value by
longest match, keeps a 12-bit or a 16-bit dictionary, whichever it estimates stores the
chunk smaller (the dictionary plus one page holding every row, not the pages it writes),
drops tokens no value uses, and writes c and x as the bits of the largest count and the
largest index entry, at least 1. It trains once its estimate of the values and bookkeeping
held for a chunk reaches 64 MiB, so what it holds peaks near that limit plus one page and
the trainer's own working memory. Past the limit the dictionary is trained on the chunk's
first values, keeps every single-byte token so later values can be coded, and the first
values also decide whether the chunk is written as OnPair or as PLAIN. None of these
choices affects how a page is read.
