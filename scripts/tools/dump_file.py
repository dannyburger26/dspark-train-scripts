#!/usr/bin/env python3
"""通用大文件打包：gzip + base64 + md5 打印成 log，供 XShell 录制后 restore。

与 dump_trace.py 同套路，但支持任意文件 / 目录 / glob（不再写死 tree_trace/*.jsonl）。
配套恢复用 scripts/restore_trace.py（其解析逻辑是通用的 !!!BEGIN/!!!END + md5）。

用法（在服务器上跑）：
    python3 dump_file.py <file1> [file2 ...]                 # 指定文件
    python3 dump_file.py -d <dir>                            # 递归打包整个目录
    python3 dump_file.py -g "offline_profiler/**/kernel_details.csv"   # glob

示例（传 profile 数据）：
    python3 dump_file.py \
        offline_profiler/*/ASCEND_PROFILER_OUTPUT/kernel_details.csv \
        offline_profiler/*/ASCEND_PROFILER_OUTPUT/trace_view.json

然后在本地：
    python3 restore_trace.py <录制的log> <输出目录>
"""
from __future__ import annotations

import base64
import gzip
import glob
import hashlib
import os
import sys

B64_WIDTH = 76


def _collect(args: list[str]) -> list[str]:
    """展开参数为文件列表（去重、排序、只收存在的普通文件）。"""
    files: set[str] = set()
    for a in args:
        if a == "-d":
            continue
        if glob.has_magic(a):
            files.update(f for f in glob.glob(a, recursive=True) if os.path.isfile(f))
        elif os.path.isfile(a):
            files.add(a)
        elif os.path.isdir(a):
            for root, _dirs, names in os.walk(a):
                for n in names:
                    p = os.path.join(root, n)
                    if os.path.isfile(p):
                        files.add(p)
    return sorted(files)


def main() -> int:
    args = sys.argv[1:]
    if not args:
        print("用法: python3 dump_file.py <file> [file...] | -d <dir> | -g <glob>", file=sys.stderr)
        return 1

    if args[0] == "-d":
        if len(args) != 2:
            print("用法: python3 dump_file.py -d <dir>", file=sys.stderr)
            return 1
        files = _collect([args[1]])
    elif args[0] == "-g":
        files = _collect(args[1:])
    else:
        files = _collect(args)

    if not files:
        print("[ERR] 没找到任何文件", file=sys.stderr)
        return 1

    total = 0
    print("===== TRACE_DUMP_BEGIN =====")
    for f in files:
        raw = open(f, "rb").read()
        gz = gzip.compress(raw, 9)
        md5 = hashlib.md5(raw).hexdigest()  # md5 是「原始文件内容」的
        b64 = base64.b64encode(gz).decode("ascii")
        total += len(raw)
        print(f"!!!BEGIN {f} MD5={md5}")
        for i in range(0, len(b64), B64_WIDTH):
            print(b64[i : i + B64_WIDTH])
        print(f"!!!END {f}")
    print("===== TRACE_DUMP_END =====")
    print(
        f"# 共 {len(files)} 个文件, 原始 {total / 1024 / 1024:.1f} MB",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())