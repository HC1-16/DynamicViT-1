# 数据集准备和预处理说明

## 目录结构要求

DynamicViT支持两种数据集格式：

### 1. ImageNet格式

数据集应按照以下结构组织：

```
DATASET_ROOT/
├── train/
│   ├── class1/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   ├── class2/
│   │   ├── image1.jpg
│   │   └── ...
│   └── ...
└── val/
    ├── class1/
    │   ├── image1.jpg
    │   └── ...
    ├── class2/
    │   ├── image1.jpg
    │   └── ...
    └── ...
```

### 2. 自定义图像文件夹格式

如果您的数据集没有train/val划分，可以使用以下结构：

```
TRAIN_ROOT/
├── class1/
│   ├── image1.jpg
│   └── ...
└── ...

VAL_ROOT/
├── class1/
│   ├── image1.jpg
│   └── ...
└── ...
```

## 您的数据集结构

您的数据集 `FLEXDAT_240305` 已经按照ImageNet格式组织，包含9个类别：

```
FLEXDAT_240305/
├── train/
│   ├── cloud/
│   ├── facsmoke/
│   ├── fire/
│   ├── fog/
│   ├── glare/
│   ├── ground/
│   ├── light/
│   ├── smoke/
│   └── water/
└── val/
    ├── cloud/
    ├── facsmoke/
    ├── fire/
    ├── fog/
    ├── glare/
    ├── ground/
    ├── light/
    ├── smoke/
    └── water/
```

## 数据预处理

训练脚本会自动对数据进行预处理，包括：

### 训练集预处理
- 随机裁剪
- 水平翻转
- 颜色抖动
- AutoAugment
- 随机擦除
- 归一化

### 验证集预处理
- 调整大小
- 中心裁剪
- 归一化

## 配置数据预处理参数

您可以通过命令行参数调整数据预处理：

| 参数 | 描述 | 默认值 |
|------|------|--------|
| `--input_size` | 输入图像大小 | 224 |
| `--color_jitter` | 颜色抖动因子 | 0.4 |
| `--aa` | AutoAugment策略 | rand-m9-mstd0.5-inc1 |
| `--smoothing` | 标签平滑 | 0.1 |
| `--train_interpolation` | 训练插值方法 | bicubic |
| `--reprob` | 随机擦除概率 | 0.25 |
| `--remode` | 随机擦除模式 | pixel |
| `--recount` | 随机擦除次数 | 1 |
| `--imagenet_default_mean_and_std` | 是否使用ImageNet默认均值和标准差 | true |

## 准备预训练模型

如果您计划使用预训练模型初始化，需要将预训练模型下载到 `pretrained/` 目录：

### 支持的预训练模型

| 模型 | 下载链接 |
|------|----------|
| DeiT-Small | [link](https://dl.fbaipublicfiles.com/deit/deit_small_patch16_224-cd65a155.pth) |
| DeiT-Base | [link](https://dl.fbaipublicfiles.com/deit/deit_base_patch16_224-b5f2ef4d.pth) |
| ConvNeXt-T | [link](https://dl.fbaipublicfiles.com/convnext/convnext_tiny_1k_224_ema.pth) |
| ConvNeXt-S | [link](https://dl.fbaipublicfiles.com/convnext/convnext_small_1k_224_ema.pth) |
| ConvNeXt-B | [link](https://dl.fbaipublicfiles.com/convnext/convnext_base_1k_224_ema.pth) |
| Swin-T | [link](https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_tiny_patch4_window7_224.pth) |
| Swin-S | [link](https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_small_patch4_window7_224.pth) |
| Swin-B | [link](https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_base_patch4_window7_224.pth) |
| LVViT-S | [link](https://github.com/zihangJiang/TokenLabeling/releases/download/1.0/lvvit_s-26M-224-83.3.pth.tar) |
| LVViT-M | [link](https://github.com/zihangJiang/TokenLabeling/releases/download/1.0/lvvit_m-56M-224-84.0.pth.tar) |

### 下载预训练模型示例

```bash
mkdir -p pretrained
wget -O pretrained/deit_small_patch16_224-cd65a155.pth https://dl.fbaipublicfiles.com/deit/deit_small_patch16_224-cd65a155.pth
```

## 下一步

数据集已经准备就绪，您可以直接使用提供的训练脚本开始训练模型。
