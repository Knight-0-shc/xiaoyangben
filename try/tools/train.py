#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""YOLO11 基线训练脚本。"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO


def load_cfg(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 YOLO11 基线")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="训练配置 YAML，默认 configs/train.yaml",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg_path = Path(args.config) if args.config else root / "configs" / "train.yaml"
    cfg = load_cfg(cfg_path)

    # 覆盖命令行参数
    for key in ("epochs", "batch", "imgsz", "model", "device", "name", "workers"):
        val = getattr(args, key)
        if val is not None:
            cfg[key] = val

    # data 路径改为绝对
    data_path = Path(cfg["data"])
    if not data_path.is_absolute():
        data_path = root / data_path
    cfg["data"] = str(data_path)

    project = Path(cfg.get("project", "outputs/runs"))
    if not project.is_absolute():
        project = root / project
    cfg["project"] = str(project)

    print("=" * 60)
    print("开始训练")
    print(f"  model : {cfg['model']}")
    print(f"  data  : {cfg['data']}")
    print(f"  epochs: {cfg['epochs']} | batch: {cfg['batch']} | imgsz: {cfg['imgsz']}")
    print(f"  device: {cfg.get('device', 0)}")
    print("=" * 60)

    model = YOLO(cfg["model"])
    train_keys = {
        "data", "epochs", "imgsz", "batch", "device", "workers", "patience",
        "optimizer", "lr0", "lrf", "weight_decay", "warmup_epochs",
        "close_mosaic", "hsv_h", "hsv_s", "hsv_v", "degrees", "translate",
        "scale", "fliplr", "flipud", "mosaic", "mixup", "copy_paste",
        "project", "name", "exist_ok", "save", "plots", "seed",
    }
    train_args = {k: cfg[k] for k in train_keys if k in cfg}
    results = model.train(**train_args)

    best = project / cfg.get("name", "exp") / "weights" / "best.pt"
    print("=" * 60)
    print("训练完成")
    print(f"  best weights: {best}")
    print("=" * 60)
    return results


if __name__ == "__main__":
    main()
