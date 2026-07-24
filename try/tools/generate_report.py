#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""汇总评估结果，生成 Markdown 测试报告。"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", type=str, default=None)
    parser.add_argument("--split-json", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    eval_json = Path(args.eval_json) if args.eval_json else root / "outputs" / "eval" / "eval_report.json"
    split_json = Path(args.split_json) if args.split_json else root / "outputs" / "splits" / "split_summary.json"
    out_path = Path(args.out) if args.out else root / "outputs" / "reports" / "test_report.md"

    eval_data = json.loads(eval_json.read_text(encoding="utf-8")) if eval_json.exists() else {}
    split_data = json.loads(split_json.read_text(encoding="utf-8")) if split_json.exists() else {}

    ul = eval_data.get("ultralytics", {})
    comp = eval_data.get("competition_approx", {})
    per_class = eval_data.get("per_class", {})

    lines = []
    lines.append("# XH-202625 基线测试报告")
    lines.append("")
    lines.append(f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("- 框架：Ultralytics YOLO11")
    lines.append(f"- 权重：`{eval_data.get('weights', 'N/A')}`")
    lines.append(f"- 评估划分：`{eval_data.get('split', 'val')}`")
    lines.append(f"- 输入尺寸：{eval_data.get('imgsz', 'N/A')}")
    lines.append(f"- 置信度阈值：{eval_data.get('conf', 'N/A')}")
    lines.append(f"- IoU 匹配阈值：{eval_data.get('iou_match', 'N/A')}")
    lines.append("")
    lines.append("## 1. 数据划分")
    lines.append("")
    if split_data:
        lines.append(f"- 训练集图像：{split_data.get('n_train_images')}")
        lines.append(f"- 验证集图像：{split_data.get('n_val_images')}")
        lines.append(f"- 稀有类图像（含 HM/LQS）：总计 {split_data.get('n_rare_images_total')}，"
                     f"train {split_data.get('n_rare_in_train')} / val {split_data.get('n_rare_in_val')}")
        lines.append(f"- 随机种子：{split_data.get('seed')}")
    else:
        lines.append("- （未找到 split_summary.json）")
    lines.append("")
    lines.append("## 2. 核心指标（对照赛题硬门槛）")
    lines.append("")
    lines.append("| 指标 | 结果 | 赛题要求 | 是否达标 |")
    lines.append("|------|------|----------|----------|")
    recall = comp.get("recall")
    far = comp.get("false_alarm_rate")
    lines.append(
        f"| 召回率 | {recall if recall is not None else 'N/A'} | ≥ 0.85 | "
        f"{'是' if comp.get('pass_recall_ge_0.85') else '否'} |"
    )
    lines.append(
        f"| 虚警率 | {far if far is not None else 'N/A'} | ≤ 0.20 | "
        f"{'是' if comp.get('pass_far_le_0.20') else '否'} |"
    )
    lines.append("| 万级像素推理时延 | 本阶段未测 | ≤ 20s / 10000×10000 | 待后续 |")
    lines.append("")
    lines.append("## 3. 检测精度（Ultralytics）")
    lines.append("")
    lines.append(f"- mAP@0.50：**{ul.get('mAP50', 'N/A')}**")
    lines.append(f"- mAP@0.50:0.95：**{ul.get('mAP50-95', 'N/A')}**")
    lines.append(f"- Precision：{ul.get('precision', 'N/A')}")
    lines.append(f"- Recall：{ul.get('recall', 'N/A')}")
    lines.append("")
    lines.append(f"- TP / FP / FN：{comp.get('TP')} / {comp.get('FP')} / {comp.get('FN')}")
    lines.append("")
    lines.append("## 4. 每类召回 / 虚警")
    lines.append("")
    lines.append("| 类别 | GT | Pred | TP | FP | FN | Recall | FAR |")
    lines.append("|------|----|------|----|----|----|--------|-----|")
    for name, d in per_class.items():
        lines.append(
            f"| {name} | {d['gt']} | {d['pred']} | {d['tp']} | {d['fp']} | {d['fn']} | "
            f"{d['recall']:.4f} | {d['false_alarm_rate']:.4f} |"
        )
    lines.append("")
    lines.append("## 5. 结论与下一步")
    lines.append("")
    lines.append("1. 本报告为 **YOLO11s 快速基线**（短 epoch）跑通验证，指标用于确认流程可用，不代表最终冲分成绩。")
    lines.append("2. 官方原始 `val` 为空，已采用稀有类分层划分；后续正式实验请固定同一划分。")
    lines.append("3. 下一步建议：")
    lines.append("   - 将 epochs 提升至 100~150，模型可换 `yolo11m.pt`；")
    lines.append("   - 增强稀有类 Copy-Paste / 过采样，并做按类置信度阈值；")
    lines.append("   - 补齐 10000×10000 切片推理与 TensorRT 加速，冲刺时延指标。")
    lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"测试报告已生成: {out_path}")


if __name__ == "__main__":
    main()
