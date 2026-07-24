#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""在验证集上评估：mAP + 召回率 + 虚警率（按比赛指标口径近似）。

召回率 ≈ TP / (TP + FN)   （整体，IoU>=阈值）
虚警率 ≈ FP / (TP + FP)   （整体，预测中错误占比）
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from ultralytics import YOLO
from ultralytics.utils.metrics import box_iou


CLASS_NAMES = {
    0: "HM", 1: "LQS", 2: "QHS", 3: "MS",
    4: "A1_SU-35", 5: "A2_C-130", 6: "A3_C-17", 7: "A4_C-5",
    8: "A5_F-16", 9: "A6_TU-160", 10: "A7_E-3", 11: "A8_B-52",
    12: "A9_P-3C", 13: "A10_B-1B", 14: "A11_E-8", 15: "A12_TU-22",
    16: "A13_F-15", 17: "A14_KC-135", 18: "A15_F-22", 19: "A16_FA-18",
    20: "A17_TU-95", 21: "A18_KC-10", 22: "A19_SU-34", 23: "A20_SU-24",
    24: "FSC",
}


def xywhn_to_xyxy(box, w, h):
    cx, cy, bw, bh = box
    x1 = (cx - bw / 2) * w
    y1 = (cy - bh / 2) * h
    x2 = (cx + bw / 2) * w
    y2 = (cy + bh / 2) * h
    return [x1, y1, x2, y2]


def load_gt(label_path: Path, w: int, h: int):
    boxes, clss = [], []
    if not label_path.exists():
        return np.zeros((0, 4)), np.zeros((0,), dtype=int)
    text = label_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return np.zeros((0, 4)), np.zeros((0,), dtype=int)
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = int(float(parts[0]))
        box = [float(x) for x in parts[1:5]]
        boxes.append(xywhn_to_xyxy(box, w, h))
        clss.append(cid)
    return np.array(boxes, dtype=np.float32), np.array(clss, dtype=int)


def match_predictions(pred_boxes, pred_cls, gt_boxes, gt_cls, iou_thr=0.5):
    """贪心匹配：同类 + IoU 最大。返回 tp, fp, fn。"""
    n_pred = len(pred_boxes)
    n_gt = len(gt_boxes)
    if n_pred == 0:
        return 0, 0, n_gt, []
    if n_gt == 0:
        return 0, n_pred, 0, [False] * n_pred

    ious = box_iou(
        pred_boxes if hasattr(pred_boxes, "device") else __import__("torch").tensor(pred_boxes),
        gt_boxes if hasattr(gt_boxes, "device") else __import__("torch").tensor(gt_boxes),
    ).cpu().numpy()

    matched_gt = set()
    tp_flags = [False] * n_pred
    # 按置信度顺序已在外部排好；此处按预测顺序
    order = list(range(n_pred))
    for pi in order:
        best_iou, best_gi = 0.0, -1
        for gi in range(n_gt):
            if gi in matched_gt:
                continue
            if pred_cls[pi] != gt_cls[gi]:
                continue
            if ious[pi, gi] > best_iou:
                best_iou, best_gi = ious[pi, gi], gi
        if best_gi >= 0 and best_iou >= iou_thr:
            matched_gt.add(best_gi)
            tp_flags[pi] = True

    tp = sum(tp_flags)
    fp = n_pred - tp
    fn = n_gt - len(matched_gt)
    return tp, fp, fn, tp_flags


def main() -> None:
    parser = argparse.ArgumentParser(description="评估召回率/虚警率/mAP")
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument("--imgsz", type=int, default=832)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--split", type=str, default="val", choices=["val", "train"])
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    data_yaml = Path(args.data) if args.data else root / "configs" / "dataset.yaml"
    with data_yaml.open("r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    data_root = Path(data_cfg["path"])
    split_key = "train" if args.split == "train" else "val"
    split_entry = data_cfg[split_key]
    split_path = Path(split_entry)
    if not split_path.is_absolute():
        split_path = data_root / split_path

    # 支持目录或 train.txt/val.txt 列表
    if split_path.is_file() and split_path.suffix.lower() == ".txt":
        images = [
            Path(line.strip())
            for line in split_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        images = sorted(list(split_path.glob("*.jpg")) + list(split_path.glob("*.png")))

    out_dir = Path(args.out) if args.out else root / "outputs" / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)

    # 1) Ultralytics 官方 val（mAP）
    print("=" * 60)
    print("运行 Ultralytics 验证 (mAP) ...")
    val_metrics = model.val(
        data=str(data_yaml),
        imgsz=args.imgsz,
        conf=args.conf,
        iou=0.7,
        device=args.device,
        split=args.split,
        plots=True,
        project=str(out_dir),
        name="ultralytics_val",
        exist_ok=True,
    )
    map50 = float(val_metrics.box.map50)
    map50_95 = float(val_metrics.box.map)
    precision = float(val_metrics.box.mp)
    recall_ul = float(val_metrics.box.mr)

    # 2) 自定义整体召回 / 虚警
    print("计算比赛口径召回率 / 虚警率 ...")
    total_tp = total_fp = total_fn = 0
    per_class = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "gt": 0, "pred": 0})

    import cv2
    import torch

    def label_of(img_path: Path) -> Path:
        # Ultralytics 约定：.../images/... -> .../labels/...
        p = str(img_path)
        if "/images/" in p.replace("\\", "/"):
            return Path(p.replace("\\", "/").replace("/images/", "/labels/")).with_suffix(".txt")
        return img_path.with_suffix(".txt")

    for img_path in images:
        im = cv2.imread(str(img_path))
        if im is None:
            continue
        h, w = im.shape[:2]
        gt_boxes, gt_cls = load_gt(label_of(img_path), w, h)

        results = model.predict(
            source=str(img_path),
            imgsz=args.imgsz,
            conf=args.conf,
            device=args.device,
            verbose=False,
        )[0]

        if results.boxes is not None and len(results.boxes):
            pred_boxes = results.boxes.xyxy.cpu().numpy()
            pred_cls = results.boxes.cls.cpu().numpy().astype(int)
            pred_conf = results.boxes.conf.cpu().numpy()
            order = np.argsort(-pred_conf)
            pred_boxes = pred_boxes[order]
            pred_cls = pred_cls[order]
        else:
            pred_boxes = np.zeros((0, 4), dtype=np.float32)
            pred_cls = np.zeros((0,), dtype=int)

        tp, fp, fn, tp_flags = match_predictions(
            torch.tensor(pred_boxes),
            pred_cls,
            torch.tensor(gt_boxes) if len(gt_boxes) else torch.zeros((0, 4)),
            gt_cls,
            iou_thr=args.iou,
        )
        total_tp += tp
        total_fp += fp
        total_fn += fn

        # per-class GT
        for c in gt_cls:
            per_class[int(c)]["gt"] += 1
        # per-class pred / tp / fp
        for i, c in enumerate(pred_cls):
            c = int(c)
            per_class[c]["pred"] += 1
            if i < len(tp_flags) and tp_flags[i]:
                per_class[c]["tp"] += 1
            else:
                per_class[c]["fp"] += 1
        # FN per class
        matched = 0
        # recompute matched gt classes roughly via gt - tp per class later
        for c in range(25):
            gt_c = int((gt_cls == c).sum()) if len(gt_cls) else 0
            tp_c = sum(1 for i, pc in enumerate(pred_cls) if int(pc) == c and i < len(tp_flags) and tp_flags[i])
            per_class[c]["fn"] += max(0, gt_c - tp_c)

    recall = total_tp / (total_tp + total_fn + 1e-9)
    far = total_fp / (total_tp + total_fp + 1e-9)  # 虚警率 ≈ FP/(TP+FP)

    per_class_report = {}
    for c in range(25):
        d = per_class[c]
        r = d["tp"] / (d["tp"] + d["fn"] + 1e-9)
        f = d["fp"] / (d["tp"] + d["fp"] + 1e-9)
        per_class_report[CLASS_NAMES[c]] = {
            "gt": d["gt"],
            "pred": d["pred"],
            "tp": d["tp"],
            "fp": d["fp"],
            "fn": d["fn"],
            "recall": round(r, 4),
            "false_alarm_rate": round(f, 4),
        }

    report = {
        "weights": str(args.weights),
        "split": args.split,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou_match": args.iou,
        "n_images": len(images),
        "ultralytics": {
            "mAP50": round(map50, 4),
            "mAP50-95": round(map50_95, 4),
            "precision": round(precision, 4),
            "recall": round(recall_ul, 4),
        },
        "competition_approx": {
            "TP": int(total_tp),
            "FP": int(total_fp),
            "FN": int(total_fn),
            "recall": round(recall, 4),
            "false_alarm_rate": round(far, 4),
            "pass_recall_ge_0.85": bool(recall >= 0.85),
            "pass_far_le_0.20": bool(far <= 0.20),
        },
        "per_class": per_class_report,
    }

    out_json = out_dir / "eval_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 60)
    print("评估结果")
    print(f"  mAP50     : {map50:.4f}")
    print(f"  mAP50-95  : {map50_95:.4f}")
    print(f"  Precision : {precision:.4f}")
    print(f"  Recall(UL): {recall_ul:.4f}")
    print(f"  召回率    : {recall:.4f}  (目标 >= 0.85)  {'PASS' if recall >= 0.85 else 'FAIL'}")
    print(f"  虚警率    : {far:.4f}  (目标 <= 0.20)  {'PASS' if far <= 0.20 else 'FAIL'}")
    print(f"  TP/FP/FN  : {total_tp}/{total_fp}/{total_fn}")
    print(f"  报告已保存: {out_json}")
    print("=" * 60)


if __name__ == "__main__":
    main()
