#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""单图/目录推理，并保存可视化结果；支持导出简易 COCO JSON。"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="推理与可视化")
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--source", type=str, required=True, help="图像文件或目录")
    parser.add_argument("--imgsz", type=int, default=832)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--save-coco", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    out_dir = Path(args.out) if args.out else root / "outputs" / "vis"
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    results = model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        max_det=args.max_det,
        save=True,
        project=str(out_dir),
        name="predict",
        exist_ok=True,
    )

    coco = {
        "info": {
            "description": "XH-202625 baseline predictions",
            "date_created": datetime.now().isoformat(timespec="seconds"),
        },
        "images": [],
        "annotations": [],
        "categories": [{"id": i, "name": n} for i, n in model.names.items()],
    }
    ann_id = 1
    for img_id, r in enumerate(results, start=1):
        path = Path(r.path)
        h, w = r.orig_shape
        coco["images"].append({"id": img_id, "file_name": path.name, "width": w, "height": h})
        if r.boxes is None or len(r.boxes) == 0:
            continue
        xyxy = r.boxes.xyxy.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy().astype(int)
        confs = r.boxes.conf.cpu().numpy()
        for box, c, s in zip(xyxy, clss, confs):
            x1, y1, x2, y2 = box.tolist()
            bw, bh = x2 - x1, y2 - y1
            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": int(c),
                    "bbox": [float(x1), float(y1), float(bw), float(bh)],
                    "score": float(s),
                    "area": float(bw * bh),
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    if args.save_coco:
        coco_path = out_dir / "predictions_coco.json"
        # COCO 检测提交通常只要 results 列表；这里同时保存完整与 results-only
        results_only = [
            {
                "image_id": a["image_id"],
                "category_id": a["category_id"],
                "bbox": a["bbox"],
                "score": a["score"],
            }
            for a in coco["annotations"]
        ]
        coco_path.write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "predictions_coco_results.json").write_text(
            json.dumps(results_only, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"COCO 结果已保存: {coco_path}")

    print(f"可视化结果目录: {out_dir / 'predict'}")
    print(f"共处理 {len(results)} 张图像")


if __name__ == "__main__":
    main()
