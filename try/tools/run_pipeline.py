#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""一键流水线：划分 -> 训练 -> 评估 -> 可视化抽检 -> 生成报告。"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]) -> None:
    print("\n>>>", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)


def main() -> None:
    parser = argparse.ArgumentParser(description="一键跑通基线")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=832)
    parser.add_argument("--model", type=str, default="yolo11s.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-split", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    py = sys.executable
    tools = root / "tools"

    if not args.skip_split:
        run([py, str(tools / "split_train_val.py"), "--mode", "symlink"])

    weights = root / "outputs" / "runs" / "yolo11s_baseline" / "weights" / "best.pt"
    if not args.skip_train:
        run([
            py, str(tools / "train.py"),
            "--epochs", str(args.epochs),
            "--batch", str(args.batch),
            "--imgsz", str(args.imgsz),
            "--model", args.model,
            "--device", args.device,
            "--name", "yolo11s_baseline",
        ])

    if not weights.exists():
        # 兜底：找最近一次 run 的 best.pt
        cands = list((root / "outputs" / "runs").rglob("best.pt"))
        if not cands:
            raise FileNotFoundError("未找到 best.pt，请先完成训练")
        weights = max(cands, key=lambda p: p.stat().st_mtime)

    run([
        py, str(tools / "eval_metrics.py"),
        "--weights", str(weights),
        "--imgsz", str(args.imgsz),
        "--conf", str(args.conf),
        "--device", args.device,
    ])

    # 从 val 列表抽几张做可视化
    val_txt = root / "datasets_yolo" / "val.txt"
    val_imgs = []
    if val_txt.exists():
        val_imgs = [
            Path(x.strip())
            for x in val_txt.read_text(encoding="utf-8").splitlines()
            if x.strip()
        ][:8]
    for img in val_imgs:
        run([
            py, str(tools / "infer.py"),
            "--weights", str(weights),
            "--source", str(img),
            "--imgsz", str(args.imgsz),
            "--conf", str(args.conf),
            "--device", args.device,
            "--save-coco",
        ])

    run([py, str(tools / "generate_report.py")])
    print("\n全部完成。请查看 outputs/reports/test_report.md")


if __name__ == "__main__":
    main()
