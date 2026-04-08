import torch

from models.dyvit import VisionTransformerDiffPruning


def build_model_config(**extra_kwargs):
    return dict(
        patch_size=16,
        embed_dim=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4,
        qkv_bias=True,
        pruning_loc=[3, 6, 9],
        token_ratio=[0.7, 0.49, 0.343],
        distill=False,
        base_keep_ratio=0.7,
        min_keep_ratio=0.5,
        max_keep_ratio=0.9,
        uncertainty_alpha=0.15,
        difficulty_source='entropy',
        taskaware_mapping='raw',
        agg_detach_score=True,
        return_pruning_stats=True,
        **extra_kwargs,
    )


def validate_pruning_stats(mode_name, pruning_stats):
    required_keys = [
        'dynamic_keep_ratio',
        'dynamic_keep_ratio_mean',
        'dynamic_keep_ratio_min',
        'dynamic_keep_ratio_max',
        'target_keep_ratio',
        'keep_token_count',
        'pruned_token_count',
        'actual_keep_ratio',
        'agg_token_generated',
        'pruning_layers',
        'aggregation_mode',
    ]
    for key in required_keys:
        assert key in pruning_stats, f'{mode_name}: missing pruning_stats[{key}]'

    print(
        f"{mode_name}: dynamic_keep_ratio mean/min/max = "
        f"{pruning_stats['dynamic_keep_ratio_mean'].item():.4f}/"
        f"{pruning_stats['dynamic_keep_ratio_min'].item():.4f}/"
        f"{pruning_stats['dynamic_keep_ratio_max'].item():.4f}"
    )
    for stage_idx, layer_id in enumerate(pruning_stats['pruning_layers'].tolist()):
        target_keep_ratio = pruning_stats['target_keep_ratio'][:, stage_idx].detach().cpu().tolist()
        keep_token_count = pruning_stats['keep_token_count'][:, stage_idx].detach().cpu().tolist()
        pruned_token_count = pruning_stats['pruned_token_count'][:, stage_idx].detach().cpu().tolist()
        actual_keep_ratio = pruning_stats['actual_keep_ratio'][:, stage_idx].detach().cpu().tolist()
        agg_token_generated = pruning_stats['agg_token_generated'][:, stage_idx].detach().cpu().tolist()
        print(
            f"{mode_name}: layer {layer_id} target_keep_ratio={target_keep_ratio} "
            f"keep_token_count={keep_token_count} pruned_token_count={pruned_token_count} "
            f"actual_keep_ratio={actual_keep_ratio} agg_token_generated={agg_token_generated}"
        )


def run_mode(mode_name, **model_kwargs):
    torch.manual_seed(0)
    model = VisionTransformerDiffPruning(**build_model_config(**model_kwargs))
    model.train()

    x = torch.randn(2, 3, 224, 224)
    target = torch.randint(0, model.num_classes, (2,))

    output = model(x)
    assert isinstance(output, tuple), f'{mode_name}: training output should be tuple'
    logits = output[0]
    pruning_stats = output[-1]

    assert logits.shape == (2, model.num_classes), f'{mode_name}: unexpected logits shape {logits.shape}'
    validate_pruning_stats(mode_name, pruning_stats)

    loss = torch.nn.CrossEntropyLoss()(logits, target)
    loss.backward()

    predictor_grad = model.score_predictor[0].out_conv[0].weight.grad
    assert predictor_grad is not None, f'{mode_name}: predictor gradient is missing'
    assert torch.isfinite(predictor_grad).all(), f'{mode_name}: predictor gradient is not finite'

    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.no_grad():
        eval_output = model(x)
    assert isinstance(eval_output, tuple), f'{mode_name}: eval output should include pruning stats'
    eval_logits, eval_stats = eval_output
    assert eval_logits.shape == (2, model.num_classes), f'{mode_name}: unexpected eval logits shape {eval_logits.shape}'
    validate_pruning_stats(f'{mode_name} eval', eval_stats)

    print(f'{mode_name}: forward/backward/eval passed')


def main():
    test_modes = [
        ('baseline', dict(enable_task_aware_pruning=False, enable_token_aggregation=False, agg_mode='none')),
        ('task-aware only', dict(enable_task_aware_pruning=True, enable_token_aggregation=False, agg_mode='none')),
        ('task-aware + mean', dict(enable_task_aware_pruning=True, enable_token_aggregation=True, agg_mode='mean')),
        ('task-aware + weighted', dict(enable_task_aware_pruning=True, enable_token_aggregation=True, agg_mode='weighted')),
    ]

    for mode_name, model_kwargs in test_modes:
        run_mode(mode_name, **model_kwargs)

    print('All DynamicViT smoke tests passed.')


if __name__ == '__main__':
    main()
