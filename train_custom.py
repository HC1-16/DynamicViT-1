#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
训练脚本：使用自定义数据集训练DynamicViT模型 - Python版本
避免PowerShell中命令行参数的引用问题
"""

import os
import subprocess

# 数据集路径
DATA_PATH = "C:/Users/陈飞航/Downloads/FLEXDAT_240305/FLEXDAT_240305"

# 模型选择：deit-s, deit-b, lvvit-s, lvvit-m, convnext-t, convnext-s, convnext-b, swin-t, swin-s, swin-b
MODEL = "deit-s"

# 输出目录
OUTPUT_DIR = "logs/dynamicvit_{}_custom".format(MODEL)

# 类别数量
NUM_CLASSES = 9

# 基本剪枝率
BASE_RATE = 0.9

# 训练参数
BATCH_SIZE = 16
EPOCHS = 10
INPUT_SIZE = 112
LR = 1e-3
WARMUP_EPOCHS = 5
DROP_PATH = 0.1

# 创建输出目录
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

# 构建命令行参数
cmd = [
    "d:\DynamicViT-1\.venv\Scripts\python.exe",
    "main.py",
    "--output_dir", OUTPUT_DIR,
    "--model", MODEL,
    "--data_path", DATA_PATH,
    "--data_set", "IMNET",
    "--nb_classes", str(NUM_CLASSES),
    "--batch_size", str(BATCH_SIZE),
    "--epochs", str(EPOCHS),
    "--input_size", str(INPUT_SIZE),
    "--lr", str(LR),
    "--warmup_epochs", str(WARMUP_EPOCHS),
    "--drop_path", str(DROP_PATH),
    "--base_rate", str(BASE_RATE),
    "--use_amp", "false",
    "--world_size", "1",
    "--local_rank", "-1",
    "--device", "cpu",
    "--mixup", "0.0",
    "--cutmix", "0.0"
]

# 打印命令
print("运行命令：")
print(" ".join(cmd))
print()

# 执行命令
try:
    subprocess.run(cmd, check=True)
except subprocess.CalledProcessError as e:
    print(f"命令执行失败：{e}")
except KeyboardInterrupt:
    print("训练被中断")
