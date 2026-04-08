# 推理和评估说明

## 推理脚本使用方法

### 基本命令格式

```bash
python infer.py \
    --data_path /path/to/dataset \
    --model model_name \
    --model_path /path/to/checkpoint \
    --base_rate 0.7
```

### 参数说明

| 参数 | 描述 | 默认值 |
|------|------|--------|
| `--data_path` | 数据集路径 | /datasets01/imagenet_full_size/061417/ |
| `--model` | 模型名称 | deit_small |
| `--model_path` | 预训练模型或训练好的模型路径 | 空 |
| `--input_size` | 输入图像大小 | 224 |
| `--batch_size` | 推理批量大小 | 128 |
| `--base_rate` | 基本剪枝率 | 0.7 |
| `--num_workers` | 数据加载线程数 | 10 |
| `--pin-mem` | 是否固定内存 | True |
| `--crop_pct` | 裁剪比例 | None |

### 支持的模型名称

- `deit-s`: DeiT-Small
- `deit-b`: DeiT-Base
- `lvvit-s`: LVViT-Small
- `lvvit-m`: LVViT-Medium
- `convnext-t`: ConvNeXt-Tiny
- `convnext-s`: ConvNeXt-Small
- `convnext-b`: ConvNeXt-Base
- `swin-t`: Swin-Tiny
- `swin-s`: Swin-Small
- `swin-b`: Swin-Base

## 评估模型性能

### 评估指标

- **Acc@1**: Top-1 准确率
- **Acc@5**: Top-5 准确率
- **FLOPs**: 浮点运算次数
- **吞吐量**: 每秒处理图像数量

### 评估步骤

1. **准备数据集**：确保数据集按照要求组织（参考DATASET_PREPARATION.md）
2. **准备模型**：确保训练好的模型已经保存
3. **运行评估脚本**：使用上述命令格式运行infer.py
4. **查看评估结果**：脚本会输出Acc@1和Acc@5指标

### 示例命令

```bash
# 使用自定义数据集评估DeiT-S模型
python infer.py \
    --data_path "C:/Users/陈飞航/Downloads/FLEXDAT_240305/FLEXDAT_240305" \
    --model deit-s \
    --model_path logs/dynamicvit_deit-s_custom/best.pth \
    --base_rate 0.7 \
    --batch_size 64
```

## 计算FLOPs和吞吐量

### 计算FLOPs

使用`calc_flops.py`脚本计算模型的FLOPs：

```bash
python calc_flops.py --model deit-s --input_size 224
```

### 计算吞吐量

在训练脚本中添加`--throughput`参数可以计算模型的吞吐量：

```bash
python main.py \
    --model deit-s \
    --data_path "C:/Users/陈飞航/Downloads/FLEXDAT_240305/FLEXDAT_240305" \
    --throughput
```

## 可视化结果

### 使用Jupyter Notebook可视化

1. **安装依赖**：
   ```bash
   pip install matplotlib
   ```

2. **运行可视化示例**：
   ```bash
   jupyter notebook viz_example.ipynb
   ```

3. **Colab演示**：
   - 打开`colab_demo.ipynb`
   - 点击"Open in Colab"按钮
   - 按照提示运行代码

### 可视化内容

- **令牌保留情况**：查看模型在不同层级保留的令牌数量
- **注意力热图**：可视化模型关注的区域
- **推理速度**：比较不同剪枝率下的推理速度
- **准确性与FLOPs权衡**：展示不同剪枝率下的准确性和计算量

## 单张图像推理

### 创建单张图像推理脚本

您可以创建一个简单的脚本，使用训练好的模型对单张图像进行推理：

```python
import torch
import torchvision.transforms as transforms
from PIL import Image
from models.dyvit import VisionTransformerDiffPruning

# 加载模型
model = VisionTransformerDiffPruning(
    patch_size=16, embed_dim=384, depth=12, num_heads=6, mlp_ratio=4, qkv_bias=True,
    pruning_loc=[3, 6, 9], token_ratio=[0.7, 0.49, 0.343]
)

# 加载模型权重
checkpoint = torch.load('logs/dynamicvit_deit-s_custom/best.pth', map_location='cpu')
model.load_state_dict(checkpoint['model'])
model.eval()
model = model.cuda()

# 图像预处理
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 加载图像
image_path = 'path/to/your/image.jpg'
image = Image.open(image_path).convert('RGB')
image = transform(image).unsqueeze(0).cuda()

# 推理
with torch.no_grad():
    output = model(image)
    _, predicted = output.max(1)

# 打印结果
print(f'Predicted class: {predicted.item()}')
```

## 批量推理

### 创建批量推理脚本

您可以创建一个脚本，对多个图像进行批量推理：

```python
import torch
import torchvision.transforms as transforms
from PIL import Image
import os
from models.dyvit import VisionTransformerDiffPruning

# 加载模型
model = VisionTransformerDiffPruning(
    patch_size=16, embed_dim=384, depth=12, num_heads=6, mlp_ratio=4, qkv_bias=True,
    pruning_loc=[3, 6, 9], token_ratio=[0.7, 0.49, 0.343]
)

# 加载模型权重
checkpoint = torch.load('logs/dynamicvit_deit-s_custom/best.pth', map_location='cpu')
model.load_state_dict(checkpoint['model'])
model.eval()
model = model.cuda()

# 图像预处理
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 图像文件夹路径
image_folder = 'path/to/your/images/'

# 获取所有图像路径
image_paths = [os.path.join(image_folder, f) for f in os.listdir(image_folder) if f.endswith(('.jpg', '.jpeg', '.png'))]

# 批量大小
batch_size = 32

# 推理结果
results = []

# 批量推理
for i in range(0, len(image_paths), batch_size):
    batch_paths = image_paths[i:i+batch_size]
    batch_images = []
    
    # 加载和预处理图像
    for path in batch_paths:
        image = Image.open(path).convert('RGB')
        image = transform(image)
        batch_images.append(image)
    
    # 转换为张量并移动到GPU
    batch_tensor = torch.stack(batch_images).cuda()
    
    # 推理
    with torch.no_grad():
        outputs = model(batch_tensor)
        _, predictions = outputs.max(1)
    
    # 保存结果
    for path, pred in zip(batch_paths, predictions):
        results.append((path, pred.item()))

# 打印结果
for path, pred in results:
    print(f'{path}: {pred}')
```

## 模型导出

### 导出为ONNX格式

您可以将训练好的模型导出为ONNX格式，以便在其他框架中使用：

```python
import torch
from models.dyvit import VisionTransformerDiffPruning

# 加载模型
model = VisionTransformerDiffPruning(
    patch_size=16, embed_dim=384, depth=12, num_heads=6, mlp_ratio=4, qkv_bias=True,
    pruning_loc=[3, 6, 9], token_ratio=[0.7, 0.49, 0.343]
)

# 加载模型权重
checkpoint = torch.load('logs/dynamicvit_deit-s_custom/best.pth', map_location='cpu')
model.load_state_dict(checkpoint['model'])
model.eval()

# 导出为ONNX
dummy_input = torch.randn(1, 3, 224, 224)
torch.onnx.export(
    model, 
    dummy_input, 
    'dynamicvit_deit-s.onnx',
    input_names=['input'],
    output_names=['output'],
    opset_version=11
)
```

## 常见问题解决

### 1. 模型加载错误

**问题**：`RuntimeError: Error(s) in loading state_dict for VisionTransformerDiffPruning:`

**解决方法**：
- 确保模型名称与训练时使用的模型一致
- 检查模型路径是否正确
- 确保模型权重文件没有损坏

### 2. 内存不足

**问题**：`RuntimeError: CUDA out of memory.`

**解决方法**：
- 减小批量大小
- 使用更小的模型
- 降低输入图像大小
- 使用CPU推理（速度较慢）

### 3. 推理结果不准确

**解决方法**：
- 检查图像预处理是否正确
- 确保使用与训练时相同的均值和标准差
- 尝试调整剪枝率
- 增加训练轮数

## 下一步

现在您已经了解了如何使用DynamicViT模型进行推理和评估，可以开始使用您的数据集训练模型，并使用上述方法评估模型性能和进行推理。
