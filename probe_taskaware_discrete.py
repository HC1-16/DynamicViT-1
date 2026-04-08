import argparse
import json
from collections import defaultdict
from types import SimpleNamespace

import torch

import utils
from datasets import build_dataset
from models.dyvit import VisionTransformerDiffPruning


def build_args(args):
    return SimpleNamespace(
        input_size=args.input_size,
        crop_pct=None,
        imagenet_default_mean_and_std=True,
        data_set='IMNET',
        data_path=args.data_path,
        eval_data_path=None,
        color_jitter=0.4,
        aa='rand-m9-mstd0.5-inc1',
        train_interpolation='bicubic',
        reprob=0.25,
        remode='pixel',
        recount=1,
    )


def build_model(args, num_classes):
    model = VisionTransformerDiffPruning(
        img_size=args.input_size,
        patch_size=16,
        num_classes=num_classes,
        embed_dim=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4,
        qkv_bias=True,
        pruning_loc=[3, 6, 9],
        token_ratio=[0.7, 0.49, 0.343],
        distill=True,
        enable_task_aware_pruning=True,
        base_keep_ratio=0.7,
        min_keep_ratio=0.5,
        max_keep_ratio=0.9,
        uncertainty_alpha=args.uncertainty_alpha,
        difficulty_source='entropy',
        taskaware_mapping=args.taskaware_mapping,
        enable_token_aggregation=False,
        agg_mode='none',
        agg_detach_score=True,
        return_pruning_stats=True,
    )
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    state_dict = checkpoint['model'] if isinstance(checkpoint, dict) and 'model' in checkpoint else checkpoint
    utils.load_state_dict(model, state_dict)
    model.eval()
    return model


def summarize_stage(values):
    tensor = torch.tensor(values, dtype=torch.float32)
    integer_values = sorted({int(v) for v in values})
    return {
        'mean': float(tensor.mean().item()),
        'min': float(tensor.min().item()),
        'max': float(tensor.max().item()),
        'unique_values': integer_values,
        'num_unique_values': len(integer_values),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--data_path', required=True)
    parser.add_argument('--input_size', type=int, default=224)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--uncertainty_alpha', type=float, required=True)
    parser.add_argument('--taskaware_mapping', type=str, default='raw', choices=['raw', 'zscore'])
    parser.add_argument('--max_batches', type=int, default=-1)
    parser.add_argument('--output_json', default='')
    args = parser.parse_args()

    dataset_args = build_args(args)
    dataset_val, nb_classes = build_dataset(is_train=False, args=dataset_args)
    model = build_model(args, nb_classes)

    data_loader = torch.utils.data.DataLoader(
        dataset_val,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=False,
        drop_last=False,
    )

    dynamic_keep_ratio_values = []
    stage_target_keep_ratio = defaultdict(list)
    stage_keep_token_count = defaultdict(list)
    stage_pruned_token_count = defaultdict(list)
    stage_actual_keep_ratio = defaultdict(list)
    batch_stage_keep_unique = defaultdict(list)

    with torch.no_grad():
        for batch_idx, (images, _) in enumerate(data_loader):
            if args.max_batches > 0 and batch_idx >= args.max_batches:
                break

            logits, pruning_stats = model(images)
            del logits

            dynamic_keep_ratio_values.extend(pruning_stats['dynamic_keep_ratio'].cpu().tolist())
            for stage_idx, layer_id in enumerate(pruning_stats['pruning_layers'].tolist()):
                target_keep_ratio = pruning_stats['target_keep_ratio'][:, stage_idx].detach().cpu().tolist()
                keep_token_count = pruning_stats['keep_token_count'][:, stage_idx].detach().cpu().tolist()
                pruned_token_count = pruning_stats['pruned_token_count'][:, stage_idx].detach().cpu().tolist()
                actual_keep_ratio = pruning_stats['actual_keep_ratio'][:, stage_idx].detach().cpu().tolist()

                stage_target_keep_ratio[layer_id].extend(target_keep_ratio)
                stage_keep_token_count[layer_id].extend(keep_token_count)
                stage_pruned_token_count[layer_id].extend(pruned_token_count)
                stage_actual_keep_ratio[layer_id].extend(actual_keep_ratio)
                batch_stage_keep_unique[layer_id].append(sorted({int(v) for v in keep_token_count}))

    dynamic_tensor = torch.tensor(dynamic_keep_ratio_values, dtype=torch.float32)
    summary = {
        'uncertainty_alpha': args.uncertainty_alpha,
        'input_size': args.input_size,
        'num_samples': len(dynamic_keep_ratio_values),
        'dynamic_keep_ratio': {
            'mean': float(dynamic_tensor.mean().item()),
            'min': float(dynamic_tensor.min().item()),
            'max': float(dynamic_tensor.max().item()),
        },
        'taskaware_mapping': args.taskaware_mapping,
        'stages': {},
    }

    for layer_id in sorted(stage_keep_token_count.keys()):
        target_tensor = torch.tensor(stage_target_keep_ratio[layer_id], dtype=torch.float32)
        actual_tensor = torch.tensor(stage_actual_keep_ratio[layer_id], dtype=torch.float32)
        unique_batch_patterns = []
        for pattern in batch_stage_keep_unique[layer_id]:
            if pattern not in unique_batch_patterns:
                unique_batch_patterns.append(pattern)

        summary['stages'][str(layer_id)] = {
            'target_keep_ratio': {
                'mean': float(target_tensor.mean().item()),
                'min': float(target_tensor.min().item()),
                'max': float(target_tensor.max().item()),
            },
            'keep_token_count': summarize_stage(stage_keep_token_count[layer_id]),
            'pruned_token_count': summarize_stage(stage_pruned_token_count[layer_id]),
            'actual_keep_ratio': {
                'mean': float(actual_tensor.mean().item()),
                'min': float(actual_tensor.min().item()),
                'max': float(actual_tensor.max().item()),
                'unique_values': sorted({round(float(v), 6) for v in stage_actual_keep_ratio[layer_id]}),
            },
            'batch_keep_count_patterns': unique_batch_patterns,
            'has_discrete_variation': len({int(v) for v in stage_keep_token_count[layer_id]}) > 1,
        }

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.output_json:
        with open(args.output_json, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)


if __name__ == '__main__':
    main()
