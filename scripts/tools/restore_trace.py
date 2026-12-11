#!/usr/bin/env python3
"""从 XShell 录制的 log 恢复 tree_trace jsonl（base64 解码 + gzip 解压 + md5 校验）。

用法:
    python3 restore_trace.py <录制的log文件> <输出目录>
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import os
import re
import sys

B64_CHARS = set(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/="
)


def _read_text(path: str) -> str:
    """按 BOM 自动检测编码（XShell 录制可能是 UTF-16）。"""
    raw = open(path, "rb").read()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="replace")
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig", errors="replace")
    return raw.decode("utf-8", errors="replace")


def main() -> int:
    if len(sys.argv) != 3:
        print("用法: python3 restore_trace.py <log文件> <输出目录>")
        return 1

    log_path, out_dir = sys.argv[1], sys.argv[2]
    files: dict[str, tuple[str, list[str]]] = {}
    current: tuple[str, str, list[str]] | None = None

    for raw in _read_text(log_path).splitlines():
        line = raw.rstrip("\r")
        m = re.search(r"!!!BEGIN\s+(\S+)\s+MD5=([0-9a-fA-F]{32})", line)
        if m:
            current = (m.group(1), m.group(2).lower(), [])
            continue
        if re.search(r"!!!END\s+(\S+)", line):
            if current:
                files[current[0]] = (current[1], current[2])
                current = None
            continue
        if current:
            clean = "".join(c for c in line if c in B64_CHARS)
            if clean:
                current[2].append(clean)

    if not files:
        print("[ERR] 没解析到任何 !!!BEGIN/!!!END 块，检查 log 是否完整录制")
        return 1

    ok = 0
    for path, (md5, b64_lines) in sorted(files.items()):
        try:
            gz = base64.b64decode("".join(b64_lines))
            data = gzip.decompress(gz)
        except Exception as e:
            print(f"[ERR] 解码/解压失败 {path}: {e}")
            continue
        got = hashlib.md5(data).hexdigest()
        match = got == md5
        out = os.path.join(out_dir, os.path.basename(path))
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with open(out, "wb") as f:
            f.write(data)
        size = len(data) / 1024 / 1024
        status = "✓" if match else "✗ MD5不一致"
        print(f"[{status}] {path}  ({size:.1f}MB, md5 {got[:12]}{'==' if match else '!=' + md5[:12]})")
        ok += 1 if match else 0

    print(f"\n恢复 {ok}/{len(files)} 个文件到 {out_dir}/")
    return 0 if ok == len(files) else 1


if __name__ == "__main__":
    raise SystemExit(main())