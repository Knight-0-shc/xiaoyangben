#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""分层划分 train/val，生成 Ultralytics 可用的图像路径列表（不复制原图）。

官方 images/val 为空，必须自行划分。
策略：按图像是否包含稀有类（HM=0, LQS=1）分层抽样。
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import yaml

RARE_CLASSES = {0, 1}
CLASS_NAMES = {
    0: "HM", 1: "LQS", 2: "QHS", 3: "MS",
    4: "A1_SU-35", 5: "A2_C-130", 6: "A3_C-17", 7: "A4_C-5",
    8: "A5_F-16", 9: "A6_TU-160", 10: "A7_E-3", 11: "A8_B-52",
    12: "A9_P-3C", 13: "A10_B-1B", 14: "A11_E-8", 15: "A12_TU-22",
    16: "A13_F-15", 17: "A14_KC-135", 18: "A15_F-22", 19: "A16_FA-18",
    20: "A17_TU-95", 21: "A18_KC-10", 22: "A19_SU-34", 23: "A20_SU-24",
    24: "FSC",
}


def parse_label(label_path: Path) -> list[int]:
    classes = []
    if not label_path.exists():
        return classes
    text = label_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return classes
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        classes.append(int(float(line.split()[0])))
    return classes


def main() -> None:
    parser = argparse.ArgumentParser(description="分层划分 train/val")
    parser.add_argument(
        "--src",
        type=str,
        default=r"F:\Comsen实验室\26揭榜挂帅-小样本\数据集\data",
    )
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    # 兼容旧参数
    parser.add_argument("--mode", type=str, default="list")
    parser.add_argument("--dst", type=str, default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    src = Path(args.src)
    dst = Path(args.dst) if args.dst else root / "datasets_yolo"
    split_dir = root / "outputs" / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    dst.mkdir(parents=True, exist_ok=True)

    img_dir = src / "images" / "train"
    lbl_dir = src / "labels" / "train"
    images = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))
    if not images:
        raise FileNotFoundError(f"未找到训练图像: {img_dir}")

    # 确保 labels 与 images 同级结构可被 YOLO 自动匹配：
    # Ultralytics 会把路径中的 /images/ 替换为 /labels/
    rare_imgs, normal_imgs = [], []
    class_counter = Counter()
    per_image_classes = {}

    for img in images:
        lbl = lbl_dir / f"{img.stem}.txt"
        classes = parse_label(lbl)
        per_image_classes[img.name] = classes
        class_counter.update(classes)
        if RARE_CLASSES.intersection(classes):
            rare_imgs.append(img)
        else:
            normal_imgs.append(img)

    rng = random.Random(args.seed)

    def split_list(items: list[Path]) -> tuple[list[Path], list[Path]]:
        items = items.copy()
        rng.shuffle(items)
        if len(items) <= 1:
            return items, []
        n_val = max(1, int(len(items) * args.val_ratio))
        return items[n_val:], items[:n_val]

    train_rare, val_rare = split_list(rare_imgs)
    train_norm, val_norm = split_list(normal_imgs)
    train_imgs = train_rare + train_norm
    val_imgs = val_rare + val_norm
    rng.shuffle(train_imgs)
    rng.shuffle(val_imgs)

    train_txt = dst / "train.txt"
    val_txt = dst / "val.txt"
    train_txt.write_text(
        "\n".join(str(p.resolve()).replace("\\", "/") for p in train_imgs),
        encoding="utf-8",
    )
    val_txt.write_text(
        "\n".join(str(p.resolve()).replace("\\", "/") for p in val_imgs),
        encoding="utf-8",
    )

    yaml_path = root / "configs" / "dataset.yaml"
    data_cfg = {
        "path": str(dst.resolve()).replace("\\", "/"),
        "train": "train.txt",
        "val": "val.txt",
        "nc": 25,
        "names": {i: CLASS_NAMES[i] for i in range(25)},
    }
    yaml_path.write_text(
        yaml.dump(data_cfg, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    def count_instances(img_list: list[Path]) -> Counter:
        c = Counter()
        for img in img_list:
            c.update(per_image_classes[img.name])
        return c

    train_c = count_instances(train_imgs)
    val_c = count_instances(val_imgs)
    summary = {
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "src": str(src),
        "dst": str(dst),
        "n_train_images": len(train_imgs),
        "n_val_images": len(val_imgs),
        "n_rare_images_total": len(rare_imgs),
        "n_rare_in_train": len(train_rare),
        "n_rare_in_val": len(val_rare),
        "train_instances": {CLASS_NAMES[k]: int(v) for k, v in sorted(train_c.items())},
        "val_instances": {CLASS_NAMES[k]: int(v) for k, v in sorted(val_c.items())},
        "all_instances": {CLASS_NAMES[k]: int(v) for k, v in sorted(class_counter.items())},
        "train_list": [p.name for p in train_imgs],
        "val_list": [p.name for p in val_imgs],
    }
    (split_dir / "split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (split_dir / "train.txt").write_text("\n".join(summary["train_list"]), encoding="utf-8")
    (split_dir / "val.txt").write_text("\n".join(summary["val_list"]), encoding="utf-8")

    print("=" * 60)
    print("数据划分完成")
    print(f"  train: {len(train_imgs)} | val: {len(val_imgs)}")
    print(f"  稀有类图像: total={len(rare_imgs)} train={len(train_rare)} val={len(val_rare)}")
    print(f"  dataset.yaml -> {yaml_path}")
    print("=" * 60)
    for i in range(25):
        name = CLASS_NAMES[i]
        print(f"  [{i:02d}] {name:12s}  {train_c[i]:5d} / {val_c[i]:5d} / {class_counter[i]:5d}")


if __name__ == "__main__":
    main()
