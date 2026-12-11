#!/usr/bin/env python3
"""Plot training metrics from a log file into PNGs (ce_topk_atom_fkl objective).

Tracks accept_len / accept_rate / full_acc / ce_loss / topk_atom_fkl_loss /
loss / confidence_* / lr, plus checkpoint val points.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm


def setup_cjk_font() -> str | None:
    """Detect an installed CJK font and configure matplotlib; return its name (or None)."""
    candidates = [
        "Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Sans CJK TC",
        "WenQuanYi Zen Hei", "WenQuanYi Micro Hei",
        "Source Han Sans SC", "Source Han Sans CN",
        "AR PL UMing CN", "AR PL UKai CN",
        "SimHei", "Microsoft YaHei",
    ]
    installed = {f.name for f in fm.fontManager.ttflist}
    for c in candidates:
        if c in installed:
            plt.rcParams["font.sans-serif"] = [c] + list(plt.rcParams["font.sans-serif"])
            plt.rcParams["axes.unicode_minus"] = False
            return c
    # no CJK font available: fall back (Chinese would render as boxes)
    return None


setup_cjk_font()


DEFAULT_LOG = None      # 必填：--log（训练日志路径，含真实路径故不写死默认值）
DEFAULT_CKPT = None     # 可选：--ckpt-dir（checkpoint 目录，画 val 点用）
DEFAULT_OUT = "plots"   # PNG 输出目录（相对当前目录，或 --out-dir 指定）


# metrics to track in the training log (train/<name>=<val>)
TRACK = [
    "accept_len",
    "accept_rate",
    "full_acc",
    "ce_loss",
    "topk_atom_fkl_loss",
    "loss",
    "confidence_loss",
    "confidence_abs_error",
    "confidence_pred_mean",
    "confidence_cumprod_bias",
]


def parse_log(path: Path) -> list[dict]:
    # generic parse: train/<metric>=<val>, lr=, global_step=, epoch=
    pat = re.compile(
        r"train/([a-z_0-9]+)=([-+eE0-9.]+)"
        r"|lr=([-+eE0-9.]+)"
        r"|global_step=(\d+)"
        r"|epoch=(\d+)"
    )
    pos_re = re.compile(r"position_\d+_acc")
    records: list[dict] = []
    cur: dict = {}
    with path.open("r", errors="ignore") as f:
        for line in f:
            for m in pat.finditer(line):
                if m.group(1) and m.group(2):
                    name = m.group(1)
                    if name in TRACK or pos_re.fullmatch(name):
                        cur[name] = float(m.group(2))
                if m.group(3):
                    cur["lr"] = float(m.group(3))
                if m.group(5):
                    cur["epoch"] = int(m.group(5))
                if m.group(4):
                    cur["step"] = int(m.group(4))
                    records.append(cur)
                    cur = {}
    return records


def bin_median(records: list[dict], win: int = 20) -> list[dict]:
    rows: list[dict] = []
    for i in range(0, len(records), win):
        chunk = records[i : i + win]

        def med(key: str, clip: bool = False):
            xs = []
            for r in chunk:
                if key not in r:
                    continue
                v = r[key]
                if clip and abs(v) > 10:
                    continue
                xs.append(v)
            return statistics.median(xs) if xs else None

        epochs = [r.get("epoch", 0) for r in chunk]
        try:
            ep = statistics.mode(epochs)
        except statistics.StatisticsError:
            ep = epochs[len(epochs) // 2] if epochs else 0
        row = {
            "step": chunk[len(chunk) // 2]["step"],
            "epoch": ep,
            "accept_len": med("accept_len"),
            "accept_rate": med("accept_rate"),
            "full_acc": med("full_acc"),
            "ce_loss": med("ce_loss"),
            "fkl": med("topk_atom_fkl_loss", True),
            "loss": med("loss", True),
            "conf_loss": med("confidence_loss"),
            "conf_abs": med("confidence_abs_error"),
            "conf_mean": med("confidence_pred_mean"),
            "conf_bias": med("confidence_cumprod_bias"),
            "lr": med("lr"),
        }
        # per-position acceptance (position_0_acc .. position_14_acc)
        for j in range(15):
            row[f"position_{j}_acc"] = med(f"position_{j}_acc")
        rows.append(row)
    return rows


def load_val_points(ckpt_dir: Path) -> list[dict]:
    pts: list[dict] = []
    if not ckpt_dir.is_dir():
        return pts
    for name in sorted(p.name for p in ckpt_dir.iterdir() if p.is_dir()):
        vm = ckpt_dir / name / "val_metrics.json"
        ts = ckpt_dir / name / "training_state.json"
        if not (vm.exists() and ts.exists()):
            continue
        # skip symlink / epoch-end duplicate dirs
        if name in {"checkpoint_best"} or name.startswith("epoch"):
            continue
        v = json.loads(vm.read_text())
        t = json.loads(ts.read_text())

        def g(*keys, default=None):
            for k in keys:
                if k in v:
                    return v[k]
            return default

        pos = [g(f"position_{j}_acc_epoch") for j in range(15)]
        pos = [x for x in pos if x is not None]
        pts.append(
            {
                "step": int(t.get("global_step", 0)),
                "label": f"ckpt{name}",
                "accept_len": g("accept_len_epoch"),
                "accept_rate": g("accept_rate_epoch"),
                "full_acc": g("full_acc_epoch"),
                "ce_loss": g("ce_loss_epoch"),
                "fkl": g("topk_atom_fkl_loss_epoch"),
                "loss": g("loss_epoch"),
                "conf_loss": g("confidence_loss_epoch"),
                # mean position accuracy (mean of position_0..position_14)
                "pos_mean": statistics.mean(pos) if pos else None,
                "pos_p0": g("position_0_acc_epoch"),
                "pos_p14": g("position_14_acc_epoch"),
            }
        )
    return pts


def _med(rs: list[dict], key: str) -> float:
    xs = [
        r[key]
        for r in rs
        if key in r and r[key] is not None and (key not in ("topk_atom_fkl_loss", "loss") or abs(r[key]) <= 10)
    ]
    return statistics.median(xs) if xs else float("nan")


def plot_all(
    records: list[dict],
    rows: list[dict],
    val_pts: list[dict],
    out_dir: Path,
    prefix: str,
    title: str,
    b15_ref: float = 0.565,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    steps = [r["step"] for r in rows]
    accept_len = [r["accept_len"] for r in rows]
    accept_rate = [r["accept_rate"] for r in rows]
    full_acc = [r["full_acc"] for r in rows]
    ce_loss = [r["ce_loss"] for r in rows]
    fkl = [r["fkl"] for r in rows]
    loss = [r["loss"] for r in rows]
    conf_loss = [r["conf_loss"] for r in rows]
    conf_abs = [r["conf_abs"] for r in rows]
    conf_mean = [r["conf_mean"] for r in rows]
    conf_bias = [r["conf_bias"] for r in rows]
    lr = [r["lr"] for r in rows]
    last = records[-1]

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
        }
    )

    fig, axes = plt.subplots(3, 2, figsize=(12, 10), constrained_layout=True)
    fig.suptitle(
        f"{title} — train metrics (20-step median)\n"
        f"step 0→{last['step']}, epoch={last.get('epoch')}",
        fontsize=13,
    )

    ax = axes[0, 0]
    ax.plot(steps, accept_len, color="#e67e22", lw=1.6)
    for v in val_pts:
        if v["accept_len"] is not None:
            ax.axhline(v["accept_len"], color="#888", ls="--", lw=1, alpha=0.7)
            ax.scatter([v["step"]], [v["accept_len"]], color="#c0392b", zorder=5, s=36)
            ax.annotate(
                f"val {v['label']}\n{v['accept_len']:.3f}",
                (v["step"], v["accept_len"]),
                textcoords="offset points",
                xytext=(6, 8),
                fontsize=8,
                color="#c0392b",
            )
    ax.set_title("accept_len")
    ax.set_xlabel("step")
    ax.set_ylabel("tokens")

    ax = axes[0, 1]
    ax.plot(steps, accept_rate, color="#2980b9", lw=1.6)
    for v in val_pts:
        if v["accept_rate"] is not None:
            ax.axhline(v["accept_rate"], color="#888", ls="--", lw=1, alpha=0.7)
            ax.scatter([v["step"]], [v["accept_rate"]], color="#c0392b", zorder=5, s=36)
    ax.set_title("accept_rate")
    ax.set_xlabel("step")
    ax.set_ylabel("rate")

    ax = axes[1, 0]
    ax.plot(steps, full_acc, color="#16a085", lw=1.6)
    for v in val_pts:
        if v["full_acc"] is not None:
            ax.axhline(v["full_acc"], color="#888", ls="--", lw=1, alpha=0.7)
            ax.scatter([v["step"]], [v["full_acc"]], color="#c0392b", zorder=5, s=36)
    ax.set_title("full_acc")
    ax.set_xlabel("step")
    ax.set_ylabel("rate")

    ax = axes[1, 1]
    ax.plot(steps, ce_loss, color="#e67e22", lw=1.4, label="ce_loss")
    ax.plot(steps, fkl, color="#2980b9", lw=1.4, label="topk_atom_fkl_loss")
    ax.plot(steps, loss, color="#8e44ad", lw=1.2, label="loss")
    ax.set_title("CE / FKL / loss")
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.legend(fontsize=8)

    ax = axes[2, 0]
    ax.plot(steps, lr, color="#8e44ad", lw=1.6)
    ax.set_title("learning rate")
    ax.set_xlabel("step")
    ax.set_ylabel("lr")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    ax = axes[2, 1]
    ax.axis("off")
    late = [r for r in records if r["step"] >= max(0, last["step"] - 200)]
    early = [r for r in records if r["step"] < 200]
    txt = (
        f"steps: 0 → {last['step']}  epoch={last.get('epoch')}\n"
        f"bin: 20-step median\n\n"
        f"early(<200) → late(last200):\n"
        f"  accept_len {_med(early, 'accept_len'):.3f} → {_med(late, 'accept_len'):.3f}\n"
        f"  accept_rate {_med(early, 'accept_rate'):.3f} → {_med(late, 'accept_rate'):.3f}\n"
        f"  full_acc   {_med(early, 'full_acc'):.3f} → {_med(late, 'full_acc'):.3f}\n"
        f"  ce_loss    {_med(early, 'ce_loss'):.3f} → {_med(late, 'ce_loss'):.3f}\n"
        f"  fkl_loss   {_med(early, 'topk_atom_fkl_loss'):.3f} → {_med(late, 'topk_atom_fkl_loss'):.3f}\n\n"
    )
    if val_pts:
        v = val_pts[-1]
        txt += (
            f"latest val ({v['label']} @ {v['step']}):\n"
            f"  accept_len={v['accept_len']:.3f}\n"
            f"  accept_rate={v['accept_rate']:.3f}\n"
            f"  full_acc={v['full_acc']:.3f}\n"
            f"  ce_loss={v['ce_loss']:.3f}\n"
            f"  pos_mean={v['pos_mean']:.3f} (p0={v['pos_p0']:.3f}, p14={v['pos_p14']:.3f})\n"
        )
    ax.text(
        0.02, 0.98, txt, transform=ax.transAxes, va="top", ha="left",
        family="monospace", fontsize=10,
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f7f7f7", edgecolor="#ddd"),
    )

    written: list[Path] = []
    overview = out_dir / f"{prefix}_metrics_overview.png"
    fig.savefig(overview, dpi=160)
    plt.close(fig)
    written.append(overview)

    def save_one(name: str, paint, ttl: str) -> Path:
        fig2, ax2 = plt.subplots(figsize=(10, 4), constrained_layout=True)
        paint(ax2)
        ax2.set_title(ttl)
        ax2.set_xlabel("step")
        p = out_dir / name
        fig2.savefig(p, dpi=160)
        plt.close(fig2)
        return p

    def _val_lines(ax, key):
        for v in val_pts:
            if v[key] is not None:
                ax.axhline(v[key], color="#888", ls="--", lw=1, alpha=0.7)
                ax.scatter([v["step"]], [v[key]], color="#c0392b", s=36, zorder=5)

    written.append(
        save_one(
            f"{prefix}_accept_len.png",
            lambda ax: (ax.plot(steps, accept_len, color="#e67e22", lw=1.8), _val_lines(ax, "accept_len"), ax.set_ylabel("tokens")),
            "accept_len",
        )
    )
    written.append(
        save_one(
            f"{prefix}_accept_rate.png",
            lambda ax: (ax.plot(steps, accept_rate, color="#2980b9", lw=1.8), _val_lines(ax, "accept_rate"), ax.set_ylabel("rate")),
            "accept_rate",
        )
    )
    written.append(
        save_one(
            f"{prefix}_full_acc.png",
            lambda ax: (ax.plot(steps, full_acc, color="#16a085", lw=1.8), _val_lines(ax, "full_acc"), ax.set_ylabel("rate")),
            "full_acc",
        )
    )
    written.append(
        save_one(
            f"{prefix}_ce_loss.png",
            lambda ax: (ax.plot(steps, ce_loss, color="#e67e22", lw=1.6, label="ce_loss"), ax.set_ylabel("loss"), ax.legend()),
            "ce_loss",
        )
    )
    written.append(
        save_one(
            f"{prefix}_fkl_loss.png",
            lambda ax: (
                ax.plot(steps, fkl, color="#2980b9", lw=1.6, label="topk_atom_fkl_loss"),
                ax.plot(steps, loss, color="#8e44ad", lw=1.2, label="loss"),
                ax.set_ylabel("loss"),
                ax.legend(),
            ),
            "topk_atom_fkl_loss / loss (|x|>10 dropped)",
        )
    )
    written.append(
        save_one(
            f"{prefix}_confidence.png",
            lambda ax: (
                ax.plot(steps, conf_loss, color="#e67e22", lw=1.3, label="confidence_loss"),
                ax.plot(steps, conf_abs, color="#2980b9", lw=1.3, label="confidence_abs_error"),
                ax.plot(steps, conf_mean, color="#16a085", lw=1.3, label="confidence_pred_mean"),
                ax.plot(steps, conf_bias, color="#8e44ad", lw=1.3, label="confidence_cumprod_bias"),
                ax.set_ylabel("value"),
                ax.legend(fontsize=8),
            ),
            "confidence metrics",
        )
    )
    written.append(
        save_one(
            f"{prefix}_lr.png",
            lambda ax: (ax.plot(steps, lr, color="#8e44ad", lw=1.8), ax.set_ylabel("lr"), ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))),
            "Learning rate",
        )
    )

    # position_acc decay curves: early / mid / late, over position 0..14
    def _pos_curve(sel: list[dict]) -> list[float]:
        ys = []
        for j in range(15):
            vals = [
                r[f"position_{j}_acc"]
                for r in sel
                if r.get(f"position_{j}_acc") is not None
            ]
            ys.append(statistics.median(vals) if vals else float("nan"))
        return ys

    n = len(rows)
    if n > 0:
        early_rows = rows[: max(1, n // 10)]
        mid_rows = rows[max(0, n // 2 - n // 20) : min(n, n // 2 + n // 20)]
        late_rows = rows[max(0, n - n // 10):]
        early_step = early_rows[-1]["step"] if early_rows else 0
        mid_step = mid_rows[0]["step"] if mid_rows else 0
        late_step = late_rows[0]["step"] if late_rows else 0
        written.append(
            save_one(
                f"{prefix}_position_acc.png",
                lambda ax: (
                    ax.plot(range(15), _pos_curve(early_rows), marker="o", lw=1.8, label=f"early (≤{early_step})"),
                    ax.plot(range(15), _pos_curve(mid_rows), marker="s", lw=1.8, label=f"mid (~{mid_step})"),
                    ax.plot(range(15), _pos_curve(late_rows), marker="^", lw=1.8, label=f"late (≥{late_step})"),
                    ax.axhline(b15_ref, color="#c0392b", ls="--", lw=1.2, label=f"b15 position_14≈{b15_ref}"),
                    ax.set_ylabel("acc"),
                    ax.set_xlabel("position"),
                    ax.set_xticks(range(15)),
                    ax.set_ylim(0, 1),
                    ax.legend(fontsize=9),
                ),
                "position_acc (early / mid / late decay curves)",
            )
        )
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", type=Path, default=DEFAULT_LOG, help="训练日志路径（必填）")
    ap.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT, help="checkpoint 目录（可选，画 val 点）")
    ap.add_argument("--out-dir", type=Path, default=Path(DEFAULT_OUT), help="输出根目录（默认在其下按时间建子目录）")
    ap.add_argument("--flat", action="store_true", help="不加时间戳子目录，直接输出到 --out-dir")
    ap.add_argument("--prefix", default="run")
    ap.add_argument("--title", default="DSpark training metrics")
    ap.add_argument("--bin", type=int, default=20, help="median window size")
    ap.add_argument("--b15-ref", type=float, default=0.565, help="b15 position_14 参考线（默认 0.565）")
    args = ap.parse_args()

    if args.log is None:
        ap.error("--log is required (训练日志路径)")
    records = parse_log(args.log)
    if not records:
        raise SystemExit(f"no train metrics found in {args.log}")
    rows = bin_median(records, win=args.bin)
    val_pts = load_val_points(args.ckpt_dir) if args.ckpt_dir else []
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_dir if args.flat else args.out_dir / f"{args.prefix}_{ts}"
    written = plot_all(records, rows, val_pts, out_dir, args.prefix, args.title, b15_ref=args.b15_ref)
    for p in written:
        print(p)


if __name__ == "__main__":
    main()