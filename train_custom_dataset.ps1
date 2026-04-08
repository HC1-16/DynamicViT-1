# 训练脚本：使用自定义数据集训练DynamicViT模型 - PowerShell版本

# 数据集路径
$DATA_PATH = "C:/Users/陈飞航/Downloads/FLEXDAT_240305/FLEXDAT_240305"

# 模型选择：deit-s, deit-b, lvvit-s, lvvit-m, convnext-t, convnext-s, convnext-b, swin-t, swin-s, swin-b
$MODEL = "deit-s"

# 输出目录
$OUTPUT_DIR = "logs/dynamicvit_${MODEL}_custom"

# 类别数量
$NUM_CLASSES = 9

# 基本剪枝率
$BASE_RATE = 0.9

# 训练参数
$BATCH_SIZE = 16
$EPOCHS = 10
$INPUT_SIZE = 112
$LR = 1e-3
$WARMUP_EPOCHS = 5
$DROP_PATH = 0.1

# 创建输出目录
if (-not (Test-Path -Path $OUTPUT_DIR)) {
    New-Item -ItemType Directory -Path $OUTPUT_DIR | Out-Null
}

# 启动训练（不使用分布式训练）
& d:\DynamicViT-1\.venv\Scripts\python.exe main.py `
    --output_dir "$OUTPUT_DIR" `
    --model "$MODEL" `
    --data_path "$DATA_PATH" `
    --data_set "IMNET" `
    --nb_classes "$NUM_CLASSES" `
    --batch_size "$BATCH_SIZE" `
    --epochs "$EPOCHS" `
    --input_size "$INPUT_SIZE" `
    --lr "$LR" `
    --warmup_epochs "$WARMUP_EPOCHS" `
    --drop_path "$DROP_PATH" `
    --base_rate "$BASE_RATE" `
    --use_amp "$false" `
    --world_size "1" `
    --local_rank "-1"
