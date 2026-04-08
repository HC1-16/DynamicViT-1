import argparse
import json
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


def summarize_tensor(name, values):
    tensor = torch.tensor(values, dtype=torch.float32)
    quantiles = torch.quantile(tensor, torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], dtype=torch.float32))
    return {
        'name': name,
        'num_samples': int(tensor.numel()),
        'mean': float(tensor.mean().item()),
        'std': float(tensor.std(unbiased=False).item()),
        'min': float(tensor.min().item()),
        'max': float(tensor.max().item()),
        'p5': float(quantiles[0].item()),
        'p25': float(quantiles[1].item()),
        'p50': float(quantiles[2].item()),
        'p75': float(quantiles[3].item()),
        'p95': float(quantiles[4].item()),
        'p95_minus_p5': float((quantiles[4] - quantiles[0]).item()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--data_path', required=True)
    parser.add_argument('--input_size', type=int, default=224)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--uncertainty_alpha', type=float, default=0.15)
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

    entropy_values = []
    mapped_uncertainty_values = []
    dynamic_keep_ratio_values = []

    with torch.no_grad():
        for batch_idx, (images, _) in enumerate(data_loader):
            if args.max_batches > 0 and batch_idx >= args.max_batches:
                break

            x = model.patch_embed(images)
            cls_tokens = model.cls_token.expand(images.size(0), -1, -1)
            x = torch.cat((cls_tokens, x), dim=1)
            x = x + model.pos_embed
            x = model.pos_drop(x)
            policy = torch.ones(images.size(0), model.init_n + 1, 1, dtype=x.dtype, device=x.device)
            first_pruning_loc = model.pruning_loc[0]
            for block_idx in range(first_pruning_loc):
                x = model.blocks[block_idx](x, policy)
            cls_token = x[:, :1]

            uncertainty_score = model._estimate_uncertainty(cls_token)
            base_ratio = uncertainty_score.new_full(uncertainty_score.shape, model.base_keep_ratio)
            dynamic_keep_ratio, mapped_uncertainty = model._map_uncertainty_to_keep_ratio(base_ratio, uncertainty_score)

            entropy_values.extend(uncertainty_score.cpu().tolist())
            mapped_uncertainty_values.extend(mapped_uncertainty.cpu().tolist())
            dynamic_keep_ratio_values.extend(dynamic_keep_ratio.cpu().tolist())

    entropy_summary = summarize_tensor('entropy', entropy_values)
    mapped_summary = summarize_tensor('mapped_uncertainty', mapped_uncertainty_values)
    keep_ratio_summary = summarize_tensor('dynamic_keep_ratio', dynamic_keep_ratio_values)

    summary = {
        'input_size': args.input_size,
        'uncertainty_alpha': args.uncertainty_alpha,
        'taskaware_mapping': args.taskaware_mapping,
        'entropy': entropy_summary,
        'mapped_uncertainty': mapped_summary,
        'dynamic_keep_ratio': keep_ratio_summary,
        'entropy_is_highly_concentrated': entropy_summary['p95_minus_p5'] < 0.01,
    }

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.output_json:
        with open(args.output_json, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)


if __name__ == '__main__':
    main()
