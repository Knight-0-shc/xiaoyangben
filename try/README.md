# XH-202625 基线工程（try）

基于 **Ultralytics YOLO11s** 的不均衡小样本光学遥感目标检测基线，用于快速跑通训练 / 评估 / 推理流程。

## 目录结构

```text
try/
├── configs/
│   ├── dataset.yaml      # 数据配置（划分后自动更新）
│   └── train.yaml        # 训练超参
├── tools/
│   ├── split_train_val.py
│   ├── train.py
│   ├── eval_metrics.py
│   ├── infer.py
│   ├── generate_report.py
│   └── run_pipeline.py   # 一键流水线
├── datasets_yolo/        # 划分后的 YOLO 数据（自动生成）
├── outputs/
│   ├── splits/
│   ├── runs/
│   ├── eval/
│   ├── vis/
│   └── reports/
├── requirements.txt
└── README.md
```

## 环境

- Python 3.10+
- CUDA 可用的 PyTorch
- `pip install -r requirements.txt`

## 快速开始（一键）

在 `try` 目录下：

```bash
python tools/run_pipeline.py --epochs 5 --batch 8 --imgsz 640 --model yolo11s.pt --device 0
```

> Windows 建议保持 `workers=0`（已在 `configs/train.yaml` 默认设置），避免 DataLoader 卡死。
> 若权重下载很慢，可用镜像：`https://ghfast.top/https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s.pt`

## 已跑通结果摘要（5 epoch 快速基线）

| 指标 | 数值 |
|------|------|
| mAP50（训练末轮） | 0.634 |
| 召回率（conf=0.25） | 0.750 |
| 虚警率（conf=0.25） | 0.371 |
| 赛题硬门槛 | 召回≥0.85 / 虚警≤0.20（当前未达标，属短训预期） |

详细报告见：`outputs/reports/test_report.md`

## 分步运行

```bash
# 1) 分层划分 train/val（官方 val 为空）
python tools/split_train_val.py --mode symlink

# 2) 训练
python tools/train.py --epochs 30 --batch 8 --model yolo11s.pt

# 3) 评估（mAP + 召回率 + 虚警率）
python tools/eval_metrics.py --weights outputs/runs/yolo11s_baseline/weights/best.pt

# 4) 推理可视化
python tools/infer.py --weights outputs/runs/yolo11s_baseline/weights/best.pt --source datasets_yolo/images/val --save-coco

# 5) 生成测试报告
python tools/generate_report.py
```

## 说明

- 数据源默认指向：`../数据集/data`
- 稀有类：`HM(0)`、`LQS(1)` 会优先保证进入验证集
- 比赛硬指标中的「万级像素 ≤20s」需后续补充切片推理与 TensorRT；本基线先跑通精度评估链路
