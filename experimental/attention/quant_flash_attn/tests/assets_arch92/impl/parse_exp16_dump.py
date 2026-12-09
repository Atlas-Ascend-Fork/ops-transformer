#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert EXP16POS kernel log lines into exp16_pos.bin.

exp16_pos.bin 只是 dump 的字节化结果; golden 用的表资产是 exp16_patch.txt
(正确舍入参考 + ±1ulp 掩码), 重建时把这里的值并入掩码即可。

运行时会给每条 kernel printf 加 "[AIV Block i/n] " 前缀，日志还会和 host 侧输出交错，
导致个别 fragment 被截断。这里按 chunk 解析（一个 chunk 固定 8 个值），
同一 chunk 在多次 launch 中重复打印，按多数票取值。
"""

import re
import struct
import sys

TOTAL = 0x7C00
CHUNK = 8
PREFIX = re.compile(r"\[AI[CV] Block \d+/\d+\]\s?")
PATTERN = re.compile(r"EXP16POS\s+([0-9A-Fa-f]{1,4})((?:\s+[0-9A-Fa-f]{1,4}){0,8})")


def main():
    if len(sys.argv) < 2:
        raise SystemExit(f"usage: {sys.argv[0]} <kernel.log> [exp16_pos.bin]")
    log_path = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) > 2 else "exp16_pos.bin"

    text = PREFIX.sub("", open(log_path, "r", encoding="utf-8", errors="ignore").read())
    votes = [{} for _ in range(TOTAL)]
    chunks = 0
    dropped = 0
    for match in PATTERN.finditer(text):
        base = int(match.group(1), 16)
        items = [int(item, 16) for item in match.group(2).split()]
        if len(items) != CHUNK or base % CHUNK or base + CHUNK > TOTAL:
            dropped += 1
            continue
        chunks += 1
        for offset, value in enumerate(items):
            index = base + offset
            votes[index][value] = votes[index].get(value, 0) + 1

    print(f"chunks used: {chunks}, dropped fragments: {dropped}")
    values = []
    conflicts = 0
    for index, counter in enumerate(votes):
        if not counter:
            values.append(None)
            continue
        ranked = sorted(counter.items(), key=lambda kv: kv[1], reverse=True)
        if len(ranked) > 1:
            conflicts += 1
            if conflicts <= 8 or len(ranked[0]) < 2:
                detail = ", ".join(f"0x{v:04X}x{n}" for v, n in ranked)
                print(f"conflict idx=0x{index:04X}: {detail}")
        values.append(ranked[0][0])
    print(f"indices with conflicting duplicates: {conflicts}")

    missing = [i for i, value in enumerate(values) if value is None]
    if missing:
        raise SystemExit(
            f"missing {len(missing)} entries, first=0x{missing[0]:04X}; "
            "check that the dump was not truncated"
        )

    with open(out_path, "wb") as handle:
        handle.write(struct.pack(f"<{TOTAL}H", *values))
    print(f"wrote {out_path}: {TOTAL} entries")


if __name__ == "__main__":
    main()
