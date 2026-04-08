@echo off

REM 训练脚本：使用自定义数据集训练DynamicViT模型

REM 数据集路径
set DATA_PATH=C:/Users/陈飞航/Downloads/FLEXDAT_240305/FLEXDAT_240305

REM 模型选择：deit-s, deit-b, lvvit-s, lvvit-m, convnext-t, convnext-s, convnext-b, swin-t, swin-s, swin-b
set MODEL=deit-s

REM 输出目录
set OUTPUT_DIR=logs/dynamicvit_%MODEL%_custom

REM 类别数量
set NUM_CLASSES=9

REM 基本剪枝率
set BASE_RATE=0.7

REM 训练参数
set BATCH_SIZE=32
set EPOCHS=30
set INPUT_SIZE=224
set LR=1e-3
set WARMUP_EPOCHS=5
set DROP_PATH=0.1

REM 创建输出目录
if not exist %OUTPUT_DIR% mkdir %OUTPUT_DIR%

REM 启动训练
d:\DynamicViT-1\.venv\Scripts\python.exe -m torch.distributed.launch --nproc_per_node=1 --use_env main.py ^
    --output_dir %OUTPUT_DIR% ^
    --model %MODEL% ^
    --data_path %DATA_PATH% ^
    --data_set IMNET ^
    --nb_classes %NUM_CLASSES% ^
    --batch_size %BATCH_SIZE% ^
    --epochs %EPOCHS% ^
    --input_size %INPUT_SIZE% ^
    --lr %LR% ^
    --warmup_epochs %WARMUP_EPOCHS% ^
    --drop_path %DROP_PATH% ^
    --base_rate %BASE_RATE% ^
    --use_amp false
