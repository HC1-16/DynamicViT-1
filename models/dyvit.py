""" Vision Transformer (ViT) in PyTorch

A PyTorch implement of Vision Transformers as described in
'An Image Is Worth 16 x 16 Words: Transformers for Image Recognition at Scale' - https://arxiv.org/abs/2010.11929

The official jax code is released and available at https://github.com/google-research/vision_transformer

Acknowledgments:
* The paper authors for releasing code and weights, thanks!
* I fixed my class token impl based on Phil Wang's https://github.com/lucidrains/vit-pytorch ... check it out
for some einops/einsum fun
* Simple transformer style inspired by Andrej Karpathy's https://github.com/karpathy/minGPT
* Bert reference code checks against Huggingface Transformers and Tensorflow Bert

DeiT model defs and weights from https://github.com/facebookresearch/deit,
paper `DeiT: Data-efficient Image Transformers` - https://arxiv.org/abs/2012.12877

Hacked together by / Copyright 2020 Ross Wightman
"""
import math
import logging
from functools import partial
from collections import OrderedDict
from copy import Error, deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import batch_index_select

from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.models.layers import DropPath, to_2tuple, trunc_normal_

_logger = logging.getLogger(__name__)


def _cfg(url='', **kwargs):
    return {
        'url': url,
        'num_classes': 1000, 'input_size': (3, 224, 224), 'pool_size': None,
        'crop_pct': .9, 'interpolation': 'bicubic',
        'mean': IMAGENET_DEFAULT_MEAN, 'std': IMAGENET_DEFAULT_STD,
        'first_conv': 'patch_embed.proj', 'classifier': 'head',
        **kwargs
    }


default_cfgs = {
    # patch models (my experiments)
    'vit_small_patch16_224': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-weights/vit_small_p16_224-15ec54c9.pth',
    ),

    # patch models (weights ported from official Google JAX impl)
    'vit_base_patch16_224': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_p16_224-80ecf9dd.pth',
        mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5),
    ),
    'vit_base_patch32_224': _cfg(
        url='',  # no official model weights for this combo, only for in21k
        mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    'vit_base_patch16_384': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_p16_384-83fb41ba.pth',
        input_size=(3, 384, 384), mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), crop_pct=1.0),
    'vit_base_patch32_384': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_p32_384-830016f5.pth',
        input_size=(3, 384, 384), mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), crop_pct=1.0),
    'vit_large_patch16_224': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_large_p16_224-4ee7a4dc.pth',
        mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    'vit_large_patch32_224': _cfg(
        url='',  # no official model weights for this combo, only for in21k
        mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    'vit_large_patch16_384': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_large_p16_384-b3be5167.pth',
        input_size=(3, 384, 384), mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), crop_pct=1.0),
    'vit_large_patch32_384': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_large_p32_384-9b920ba8.pth',
        input_size=(3, 384, 384), mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), crop_pct=1.0),

    # patch models, imagenet21k (weights ported from official Google JAX impl)
    'vit_base_patch16_224_in21k': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_patch16_224_in21k-e5005f0a.pth',
        num_classes=21843, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    'vit_base_patch32_224_in21k': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_patch32_224_in21k-8db57226.pth',
        num_classes=21843, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    'vit_large_patch16_224_in21k': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_large_patch16_224_in21k-606da67d.pth',
        num_classes=21843, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    'vit_large_patch32_224_in21k': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_large_patch32_224_in21k-9046d2e7.pth',
        num_classes=21843, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    'vit_huge_patch14_224_in21k': _cfg(
        hf_hub='timm/vit_huge_patch14_224_in21k',
        num_classes=21843, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),

    # hybrid models (weights ported from official Google JAX impl)
    'vit_base_resnet50_224_in21k': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_resnet50_224_in21k-6f7c7740.pth',
        num_classes=21843, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), crop_pct=0.9, first_conv='patch_embed.backbone.stem.conv'),
    'vit_base_resnet50_384': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_resnet50_384-9fd3c705.pth',
        input_size=(3, 384, 384), mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), crop_pct=1.0, first_conv='patch_embed.backbone.stem.conv'),

    # hybrid models (my experiments)
    'vit_small_resnet26d_224': _cfg(),
    'vit_small_resnet50d_s3_224': _cfg(),
    'vit_base_resnet26d_224': _cfg(),
    'vit_base_resnet50d_224': _cfg(),

    # deit models (FB weights)
    'vit_deit_tiny_patch16_224': _cfg(
        url='https://dl.fbaipublicfiles.com/deit/deit_tiny_patch16_224-a1311bcf.pth'),
    'vit_deit_small_patch16_224': _cfg(
        url='https://dl.fbaipublicfiles.com/deit/deit_small_patch16_224-cd65a155.pth'),
    'vit_deit_base_patch16_224': _cfg(
        url='https://dl.fbaipublicfiles.com/deit/deit_base_patch16_224-b5f2ef4d.pth',),
    'vit_deit_base_patch16_384': _cfg(
        url='https://dl.fbaipublicfiles.com/deit/deit_base_patch16_384-8de9b5d1.pth',
        input_size=(3, 384, 384), crop_pct=1.0),
    'vit_deit_tiny_distilled_patch16_224': _cfg(
        url='https://dl.fbaipublicfiles.com/deit/deit_tiny_distilled_patch16_224-b40b3cf7.pth'),
    'vit_deit_small_distilled_patch16_224': _cfg(
        url='https://dl.fbaipublicfiles.com/deit/deit_small_distilled_patch16_224-649709d9.pth'),
    'vit_deit_base_distilled_patch16_224': _cfg(
        url='https://dl.fbaipublicfiles.com/deit/deit_base_distilled_patch16_224-df68dfff.pth', ),
    'vit_deit_base_distilled_patch16_384': _cfg(
        url='https://dl.fbaipublicfiles.com/deit/deit_base_distilled_patch16_384-d0272ac0.pth',
        input_size=(3, 384, 384), crop_pct=1.0),
}


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x



class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def softmax_with_policy(self, attn, policy, eps=1e-6):
        B, N, _ = policy.size()
        B, H, N, N = attn.size()
        attn_policy = policy.reshape(B, 1, 1, N)  # * policy.reshape(B, 1, N, 1)
        eye = torch.eye(N, dtype=attn_policy.dtype, device=attn_policy.device).view(1, 1, N, N)
        attn_policy = attn_policy + (1.0 - attn_policy) * eye
        max_att = torch.max(attn, dim=-1, keepdim=True)[0]
        attn = attn - max_att
        # attn = attn.exp_() * attn_policy
        # return attn / attn.sum(dim=-1, keepdim=True)

        # for stable training
        attn = attn.to(torch.float32).exp_() * attn_policy.to(torch.float32)
        attn = (attn + eps/N) / (attn.sum(dim=-1, keepdim=True) + eps)
        return attn.type_as(max_att)

    def forward(self, x, policy):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]   # make torchscript happy (cannot use tensor as tuple)

        attn = (q @ k.transpose(-2, -1)) * self.scale

        if policy is None:
            attn = attn.softmax(dim=-1)
        else:
            attn = self.softmax_with_policy(attn, policy)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x



class Block(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, policy=None):
        x = x + self.drop_path(self.attn(self.norm1(x), policy=policy))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchEmbed(nn.Module):
    """ Image to Patch Embedding
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        B, C, H, W = x.shape
        # FIXME look at relaxing size constraints
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x


class HybridEmbed(nn.Module):
    """ CNN Feature Map Embedding
    Extract feature map from CNN, flatten, project to embedding dim.
    """
    def __init__(self, backbone, img_size=224, feature_size=None, in_chans=3, embed_dim=768):
        super().__init__()
        assert isinstance(backbone, nn.Module)
        img_size = to_2tuple(img_size)
        self.img_size = img_size
        self.backbone = backbone
        if feature_size is None:
            with torch.no_grad():
                # FIXME this is hacky, but most reliable way of determining the exact dim of the output feature
                # map for all networks, the feature metadata has reliable channel and stride info, but using
                # stride to calc feature dim requires info about padding of each stage that isn't captured.
                training = backbone.training
                if training:
                    backbone.eval()
                o = self.backbone(torch.zeros(1, in_chans, img_size[0], img_size[1]))
                if isinstance(o, (list, tuple)):
                    o = o[-1]  # last feature if backbone outputs list/tuple of features
                feature_size = o.shape[-2:]
                feature_dim = o.shape[1]
                backbone.train(training)
        else:
            feature_size = to_2tuple(feature_size)
            if hasattr(self.backbone, 'feature_info'):
                feature_dim = self.backbone.feature_info.channels()[-1]
            else:
                feature_dim = self.backbone.num_features
        self.num_patches = feature_size[0] * feature_size[1]
        self.proj = nn.Conv2d(feature_dim, embed_dim, 1)

    def forward(self, x):
        x = self.backbone(x)
        if isinstance(x, (list, tuple)):
            x = x[-1]  # last feature if backbone outputs list/tuple of features
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x


class PredictorLG(nn.Module):
    """ Image to Patch Embedding
    """
    def __init__(self, embed_dim=384):
        super().__init__()
        self.in_conv = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU()
        )

        self.out_conv = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, embed_dim // 4),
            nn.GELU(),
            nn.Linear(embed_dim // 4, 2),
            nn.LogSoftmax(dim=-1)
        )

    def forward(self, x, policy):
        x = self.in_conv(x)
        B, N, C = x.size()
        local_x = x[:,:, :C//2]
        global_x = (x[:,:, C//2:] * policy).sum(dim=1, keepdim=True) / torch.sum(policy, dim=1, keepdim=True)
        x = torch.cat([local_x, global_x.expand(B, N, C//2)], dim=-1)
        return self.out_conv(x)


class VisionTransformerDiffPruning(nn.Module):
    """ Vision Transformer

    A PyTorch impl of : `An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale`  -
        https://arxiv.org/abs/2010.11929
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=1000, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4., qkv_bias=True, qk_scale=None, representation_size=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0., hybrid_backbone=None, norm_layer=None, 
                 pruning_loc=None, token_ratio=None, distill=False,
                 enable_task_aware_pruning=False, base_keep_ratio=None, min_keep_ratio=0.5,
                 max_keep_ratio=0.9, uncertainty_alpha=0.1, difficulty_source='entropy',
                 taskaware_mapping='raw',
                 enable_token_aggregation=False, agg_mode='none', agg_detach_score=True,
                 return_pruning_stats=False):
        """
        Args:
            img_size (int, tuple): input image size
            patch_size (int, tuple): patch size
            in_chans (int): number of input channels
            num_classes (int): number of classes for classification head
            embed_dim (int): embedding dimension
            depth (int): depth of transformer
            num_heads (int): number of attention heads
            mlp_ratio (int): ratio of mlp hidden dim to embedding dim
            qkv_bias (bool): enable bias for qkv if True
            qk_scale (float): override default qk scale of head_dim ** -0.5 if set
            representation_size (Optional[int]): enable and set representation layer (pre-logits) to this value if set
            drop_rate (float): dropout rate
            attn_drop_rate (float): attention dropout rate
            drop_path_rate (float): stochastic depth rate
            hybrid_backbone (nn.Module): CNN backbone to use in-place of PatchEmbed module
            norm_layer: (nn.Module): normalization layer
        """
        super().__init__()

        print('## diff vit pruning method')
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)

        if hybrid_backbone is not None:
            self.patch_embed = HybridEmbed(
                hybrid_backbone, img_size=img_size, in_chans=in_chans, embed_dim=embed_dim)
        else:
            self.patch_embed = PatchEmbed(
                img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer)
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)

        # Representation layer
        if representation_size:
            self.num_features = representation_size
            self.pre_logits = nn.Sequential(OrderedDict([
                ('fc', nn.Linear(embed_dim, representation_size)),
                ('act', nn.Tanh())
            ]))
        else:
            self.pre_logits = nn.Identity()

        # Classifier head
        self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity()

        pruning_loc = pruning_loc or []
        token_ratio = token_ratio or []

        predictor_list = [PredictorLG(embed_dim) for _ in range(len(pruning_loc))]

        self.score_predictor = nn.ModuleList(predictor_list)

        self.distill = distill

        self.init_n = num_patches
        self.pruning_loc = pruning_loc
        self.token_ratio = token_ratio
        self.enable_task_aware_pruning = enable_task_aware_pruning
        self.base_keep_ratio = float(base_keep_ratio if base_keep_ratio is not None else (token_ratio[0] if len(token_ratio) > 0 else 1.0))
        self.min_keep_ratio = min_keep_ratio
        self.max_keep_ratio = max_keep_ratio
        self.uncertainty_alpha = uncertainty_alpha
        self.difficulty_source = difficulty_source
        self.taskaware_mapping = taskaware_mapping
        self.enable_token_aggregation = enable_token_aggregation and agg_mode != 'none'
        self.agg_mode = agg_mode
        self.agg_detach_score = agg_detach_score
        self.return_pruning_stats = return_pruning_stats
        if self.difficulty_source == 'difficulty_head':
            difficulty_hidden_dim = max(embed_dim // 4, 1)
            self.difficulty_head = nn.Sequential(
                norm_layer(embed_dim),
                nn.Linear(embed_dim, difficulty_hidden_dim),
                nn.GELU(),
                nn.Linear(difficulty_hidden_dim, 1)
            )
        else:
            self.difficulty_head = None

        trunc_normal_(self.pos_embed, std=.02)
        trunc_normal_(self.cls_token, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed', 'cls_token'}

    def get_classifier(self):
        return self.head

    def reset_classifier(self, num_classes, global_pool=''):
        self.num_classes = num_classes
        self.head = nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()

    def _use_extended_pruning(self):
        return self.enable_task_aware_pruning or self.enable_token_aggregation or self.return_pruning_stats

    def _split_tokens(self, x):
        cls_token = x[:, :1]
        patch_tokens = x[:, 1:1 + self.init_n]
        agg_token = x[:, 1 + self.init_n:]
        return cls_token, patch_tokens, agg_token

    def _compose_tokens(self, cls_token, patch_tokens, agg_token=None):
        if agg_token is None:
            return torch.cat((cls_token, patch_tokens), dim=1)
        return torch.cat((cls_token, patch_tokens, agg_token), dim=1)

    def _compose_policy(self, patch_policy, agg_policy=None):
        cls_policy = torch.ones(
            patch_policy.size(0), 1, 1, dtype=patch_policy.dtype, device=patch_policy.device
        )
        if agg_policy is None:
            return torch.cat([cls_policy, patch_policy], dim=1)
        return torch.cat([cls_policy, patch_policy, agg_policy], dim=1)

    def _get_cls_feature(self, cls_token):
        normalized_cls = self.norm(cls_token).squeeze(1)
        return self.pre_logits(normalized_cls)

    def _estimate_uncertainty(self, cls_token):
        cls_feature = self._get_cls_feature(cls_token)
        if self.difficulty_source == 'difficulty_head':
            difficulty_score = torch.sigmoid(self.difficulty_head(cls_feature)).squeeze(-1)
            return difficulty_score

        with torch.no_grad():
            logits = self.head(cls_feature)
            probs = torch.softmax(logits, dim=-1)
            if self.difficulty_source == 'maxprob':
                uncertainty_score = 1.0 - probs.max(dim=-1)[0]
            else:
                entropy = -(probs * torch.log(probs.clamp_min(1e-6))).sum(dim=-1)
                uncertainty_score = entropy / math.log(max(probs.size(-1), 2))
        return uncertainty_score.detach()

    def _map_uncertainty_to_keep_ratio(self, base_ratio, uncertainty_score):
        if self.taskaware_mapping == 'zscore':
            normalized_uncertainty = uncertainty_score - uncertainty_score.mean()
            normalized_uncertainty = normalized_uncertainty / uncertainty_score.std(unbiased=False).clamp_min(1e-6)
        else:
            normalized_uncertainty = uncertainty_score

        dynamic_keep_ratio = torch.clamp(
            base_ratio + self.uncertainty_alpha * normalized_uncertainty,
            min=self.min_keep_ratio,
            max=self.max_keep_ratio
        )
        return dynamic_keep_ratio, normalized_uncertainty

    def _get_global_keep_ratio(self, cls_token):
        B = cls_token.size(0)
        base_ratio = cls_token.new_full((B,), self.base_keep_ratio)
        if not self.enable_task_aware_pruning:
            uncertainty_score = cls_token.new_zeros(B)
            return base_ratio, uncertainty_score, uncertainty_score

        uncertainty_score = self._estimate_uncertainty(cls_token)
        dynamic_keep_ratio, mapped_uncertainty = self._map_uncertainty_to_keep_ratio(base_ratio, uncertainty_score)
        return dynamic_keep_ratio, uncertainty_score, mapped_uncertainty

    def _get_stage_keep_ratio(self, global_keep_ratio, stage_idx):
        stage_base_ratio = global_keep_ratio.new_full(global_keep_ratio.shape, float(self.token_ratio[stage_idx]))
        if not self.enable_task_aware_pruning:
            return stage_base_ratio

        keep_ratio_delta = global_keep_ratio - self.base_keep_ratio
        stage_keep_ratio = torch.clamp(
            stage_base_ratio + keep_ratio_delta,
            min=self.min_keep_ratio,
            max=self.max_keep_ratio
        )
        return stage_keep_ratio

    def _build_topk_keep_decision(self, score, prev_decision, stage_keep_ratio):
        score = score.masked_fill(prev_decision.squeeze(-1) < 0.5, float('-inf'))
        keep_count = torch.floor(stage_keep_ratio * self.init_n).to(dtype=torch.long)
        available_count = prev_decision.squeeze(-1).sum(dim=1).to(dtype=torch.long)
        keep_count = torch.minimum(keep_count.clamp(min=1), available_count.clamp(min=1))

        keep_decision = prev_decision.new_zeros(prev_decision.size(0), prev_decision.size(1))
        max_keep_count = int(keep_count.max().item())
        if max_keep_count > 0:
            sorted_idx = torch.argsort(score, dim=1, descending=True)
            top_idx = sorted_idx[:, :max_keep_count]
            rank_mask = (
                torch.arange(max_keep_count, device=score.device).unsqueeze(0) < keep_count.unsqueeze(1)
            ).to(dtype=keep_decision.dtype)
            keep_decision.scatter_(1, top_idx, rank_mask)

        keep_decision = keep_decision.unsqueeze(-1) * prev_decision
        return keep_decision

    def _build_straight_through_keep_decision(self, pred_score, prev_decision, stage_keep_ratio):
        keep_score = pred_score[:, :, 0]
        soft_keep_decision = torch.softmax(pred_score, dim=-1)[:, :, 0:1] * prev_decision
        hard_keep_decision = self._build_topk_keep_decision(keep_score, prev_decision, stage_keep_ratio)
        # First engineering version: forward follows exact top-k, backward keeps gradient from soft scores.
        keep_decision = hard_keep_decision + soft_keep_decision - soft_keep_decision.detach()
        return keep_decision, hard_keep_decision, keep_score

    def _aggregate_pruned_tokens(self, patch_tokens, keep_decision, prev_decision, keep_score, agg_token, agg_count):
        if self.agg_mode == 'none':
            agg_mask = prev_decision.new_zeros(prev_decision.size(0), 1, 1)
            agg_generated = prev_decision.new_zeros(prev_decision.size(0))
            return agg_token, agg_count, agg_mask, agg_generated

        pruned_mask = ((prev_decision > 0.5) & (keep_decision < 0.5)).squeeze(-1)
        pruned_count = pruned_mask.sum(dim=1, keepdim=True).to(dtype=patch_tokens.dtype).unsqueeze(-1)
        agg_generated = (pruned_count.squeeze(-1).squeeze(-1) > 0).to(dtype=patch_tokens.dtype)

        if self.agg_mode == 'mean':
            agg_weight = pruned_mask.to(dtype=patch_tokens.dtype)
        else:
            agg_score = keep_score.detach() if self.agg_detach_score else keep_score
            agg_score = agg_score.masked_fill(~pruned_mask, -1e4)
            agg_weight = torch.softmax(agg_score, dim=1) * pruned_mask.to(dtype=patch_tokens.dtype)

        agg_weight = agg_weight / agg_weight.sum(dim=1, keepdim=True).clamp_min(1e-6)
        new_agg_token = (patch_tokens * agg_weight.unsqueeze(-1)).sum(dim=1, keepdim=True)

        total_agg_count = agg_count + pruned_count
        updated_agg_token = (
            agg_token * agg_count + new_agg_token * pruned_count
        ) / total_agg_count.clamp_min(1.0)
        updated_agg_token = torch.where(total_agg_count > 0, updated_agg_token, agg_token)
        agg_mask = (total_agg_count > 0).to(dtype=patch_tokens.dtype)
        return updated_agg_token, total_agg_count, agg_mask, agg_generated

    def _finalize_pruning_stats(self, pruning_stats, global_keep_ratio, uncertainty_score, mapped_uncertainty):
        pruning_stats['dynamic_keep_ratio'] = global_keep_ratio.detach()
        pruning_stats['dynamic_keep_ratio_mean'] = global_keep_ratio.detach().mean()
        pruning_stats['dynamic_keep_ratio_min'] = global_keep_ratio.detach().min()
        pruning_stats['dynamic_keep_ratio_max'] = global_keep_ratio.detach().max()
        pruning_stats['uncertainty_score'] = uncertainty_score.detach()
        pruning_stats['mapped_uncertainty'] = mapped_uncertainty.detach()
        pruning_stats['aggregation_mode'] = self.agg_mode
        pruning_stats['taskaware_mapping'] = self.taskaware_mapping

        if pruning_stats['stage_indices']:
            pruning_stats['pruning_layers'] = torch.tensor(
                pruning_stats['stage_indices'], device=global_keep_ratio.device, dtype=torch.long
            )
            pruning_stats['target_keep_ratio'] = torch.stack(pruning_stats['target_keep_ratio'], dim=1)
            for key in [
                'original_token_count',
                'keep_token_count',
                'pruned_token_count',
                'actual_keep_ratio',
                'agg_token_generated',
            ]:
                pruning_stats[key] = torch.stack(pruning_stats[key], dim=1).detach()
        else:
            pruning_stats['pruning_layers'] = torch.empty(0, device=global_keep_ratio.device, dtype=torch.long)
        del pruning_stats['stage_indices']
        return pruning_stats

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)  # stole cls_tokens impl from Phil Wang, thanks
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        p_count = 0
        out_pred_prob = []
        init_n = self.init_n
        prev_decision = torch.ones(B, init_n, 1, dtype=x.dtype, device=x.device)
        policy = torch.ones(B, init_n + 1, 1, dtype=x.dtype, device=x.device)

        if not self._use_extended_pruning():
            for i, blk in enumerate(self.blocks):
                if i in self.pruning_loc:
                    spatial_x = x[:, 1:]
                    pred_score = self.score_predictor[p_count](spatial_x, prev_decision).reshape(B, -1, 2)
                    if self.training:
                        hard_keep_decision = F.gumbel_softmax(pred_score, hard=True, dim=-1)[:, :, 0:1] * prev_decision
                        out_pred_prob.append(hard_keep_decision.reshape(B, init_n))
                        cls_policy = torch.ones(B, 1, 1, dtype=hard_keep_decision.dtype, device=hard_keep_decision.device)
                        policy = torch.cat([cls_policy, hard_keep_decision], dim=1)
                        x = blk(x, policy=policy)
                        prev_decision = hard_keep_decision
                    else:
                        score = pred_score[:, :, 0]
                        num_keep_node = int(init_n * self.token_ratio[p_count])
                        keep_policy = torch.argsort(score, dim=1, descending=True)[:, :num_keep_node]
                        cls_policy = torch.zeros(B, 1, dtype=keep_policy.dtype, device=keep_policy.device)
                        now_policy = torch.cat([cls_policy, keep_policy + 1], dim=1)
                        x = batch_index_select(x, now_policy)
                        prev_decision = batch_index_select(prev_decision, keep_policy)
                        x = blk(x)
                    p_count += 1
                else:
                    if self.training:
                        x = blk(x, policy)
                    else:
                        x = blk(x)

            x = self.norm(x)
            features = x[:, 1:]
            x = x[:, 0]
            x = self.pre_logits(x)
            x = self.head(x)
            if self.training:
                if self.distill:
                    return x, features, prev_decision.detach(), out_pred_prob
                else:
                    return x, out_pred_prob
            else:
                return x

        global_keep_ratio = x.new_full((B,), self.base_keep_ratio)
        uncertainty_score = x.new_zeros(B)
        mapped_uncertainty = x.new_zeros(B)
        agg_token = x.new_zeros(B, 1, self.embed_dim)
        agg_count = x.new_zeros(B, 1, 1)
        agg_policy = x.new_zeros(B, 1, 1)
        pruning_stats = {
            'stage_indices': [],
            'target_keep_ratio': [],
            'original_token_count': [],
            'keep_token_count': [],
            'pruned_token_count': [],
            'actual_keep_ratio': [],
            'agg_token_generated': [],
        }
        for i, blk in enumerate(self.blocks):
            cls_token, patch_tokens, maybe_agg_token = self._split_tokens(x)
            if maybe_agg_token.size(1) > 0:
                agg_token = maybe_agg_token[:, :1]
            if i in self.pruning_loc:
                if p_count == 0:
                    global_keep_ratio, uncertainty_score, mapped_uncertainty = self._get_global_keep_ratio(cls_token)
                pred_score = self.score_predictor[p_count](patch_tokens, prev_decision).reshape(B, -1, 2)
                stage_keep_ratio = self._get_stage_keep_ratio(global_keep_ratio, p_count)
                if self.training:
                    keep_decision, hard_keep_decision, score = self._build_straight_through_keep_decision(
                        pred_score, prev_decision, stage_keep_ratio
                    )
                else:
                    score = pred_score[:, :, 0]
                    hard_keep_decision = self._build_topk_keep_decision(score, prev_decision, stage_keep_ratio)
                    keep_decision = hard_keep_decision

                out_pred_prob.append(keep_decision.reshape(B, init_n))
                prev_token_count = prev_decision.sum(dim=1).squeeze(-1)
                keep_token_count = hard_keep_decision.sum(dim=1).squeeze(-1)
                pruned_token_count = prev_token_count - keep_token_count

                if self.enable_token_aggregation:
                    agg_token, agg_count, agg_policy, agg_generated = self._aggregate_pruned_tokens(
                        patch_tokens, hard_keep_decision, prev_decision, score, agg_token, agg_count
                    )
                    x = self._compose_tokens(cls_token, patch_tokens, agg_token)
                    policy = self._compose_policy(keep_decision, agg_policy)
                else:
                    agg_generated = keep_token_count.new_zeros(keep_token_count.shape)
                    x = self._compose_tokens(cls_token, patch_tokens)
                    policy = self._compose_policy(keep_decision)

                x = blk(x, policy=policy)
                prev_decision = hard_keep_decision

                pruning_stats['stage_indices'].append(i)
                pruning_stats['target_keep_ratio'].append(stage_keep_ratio)
                pruning_stats['original_token_count'].append(prev_token_count.detach())
                pruning_stats['keep_token_count'].append(keep_token_count.detach())
                pruning_stats['pruned_token_count'].append(pruned_token_count.detach())
                pruning_stats['actual_keep_ratio'].append((keep_token_count / float(init_n)).detach())
                pruning_stats['agg_token_generated'].append(agg_generated.detach())
                p_count += 1
            else:
                x = blk(x, policy)

        x = self.norm(x)
        cls_token, patch_tokens, _ = self._split_tokens(x)
        features = patch_tokens
        x = self.pre_logits(cls_token[:, 0])
        x = self.head(x)
        pruning_stats = self._finalize_pruning_stats(pruning_stats, global_keep_ratio, uncertainty_score, mapped_uncertainty)
        if self.training:
            if self.distill:
                return x, features, prev_decision.detach(), out_pred_prob, pruning_stats
            else:
                return x, out_pred_prob, pruning_stats
        else:
            if self.return_pruning_stats:
                return x, pruning_stats
            return x

class VisionTransformerTeacher(nn.Module):
    """ Vision Transformer

    A PyTorch impl of : `An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale`  -
        https://arxiv.org/abs/2010.11929
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=1000, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4., qkv_bias=True, qk_scale=None, representation_size=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0., hybrid_backbone=None, norm_layer=None):
        """
        Args:
            img_size (int, tuple): input image size
            patch_size (int, tuple): patch size
            in_chans (int): number of input channels
            num_classes (int): number of classes for classification head
            embed_dim (int): embedding dimension
            depth (int): depth of transformer
            num_heads (int): number of attention heads
            mlp_ratio (int): ratio of mlp hidden dim to embedding dim
            qkv_bias (bool): enable bias for qkv if True
            qk_scale (float): override default qk scale of head_dim ** -0.5 if set
            representation_size (Optional[int]): enable and set representation layer (pre-logits) to this value if set
            drop_rate (float): dropout rate
            attn_drop_rate (float): attention dropout rate
            drop_path_rate (float): stochastic depth rate
            hybrid_backbone (nn.Module): CNN backbone to use in-place of PatchEmbed module
            norm_layer: (nn.Module): normalization layer
        """
        super().__init__()

        print('## diff vit pruning method')
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)

        if hybrid_backbone is not None:
            self.patch_embed = HybridEmbed(
                hybrid_backbone, img_size=img_size, in_chans=in_chans, embed_dim=embed_dim)
        else:
            self.patch_embed = PatchEmbed(
                img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer)
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)

        # Representation layer
        if representation_size:
            self.num_features = representation_size
            self.pre_logits = nn.Sequential(OrderedDict([
                ('fc', nn.Linear(embed_dim, representation_size)),
                ('act', nn.Tanh())
            ]))
        else:
            self.pre_logits = nn.Identity()

        # Classifier head
        self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity()

        trunc_normal_(self.pos_embed, std=.02)
        trunc_normal_(self.cls_token, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed', 'cls_token'}

    def get_classifier(self):
        return self.head

    def reset_classifier(self, num_classes, global_pool=''):
        self.num_classes = num_classes
        self.head = nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)  # stole cls_tokens impl from Phil Wang, thanks
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        for i, blk in enumerate(self.blocks):
            x = blk(x)

        feature = self.norm(x)
        cls = feature[:, 0]
        tokens = feature[:, 1:]
        cls = self.pre_logits(cls)
        cls = self.head(cls)
        return cls, tokens

def resize_pos_embed(posemb, posemb_new):
    # Rescale the grid of position embeddings when loading from state_dict. Adapted from
    # https://github.com/google-research/vision_transformer/blob/00883dd691c63a6830751563748663526e811cee/vit_jax/checkpoint.py#L224
    _logger.info('Resized position embedding: %s to %s', posemb.shape, posemb_new.shape)
    ntok_new = posemb_new.shape[1]
    if True:
        posemb_tok, posemb_grid = posemb[:, :1], posemb[0, 1:]
        ntok_new -= 1
    else:
        posemb_tok, posemb_grid = posemb[:, :0], posemb[0]
    gs_old = int(math.sqrt(len(posemb_grid)))
    gs_new = int(math.sqrt(ntok_new))
    _logger.info('Position embedding grid-size from %s to %s', gs_old, gs_new)
    posemb_grid = posemb_grid.reshape(1, gs_old, gs_old, -1).permute(0, 3, 1, 2)
    posemb_grid = F.interpolate(posemb_grid, size=(gs_new, gs_new), mode='bilinear')
    posemb_grid = posemb_grid.permute(0, 2, 3, 1).reshape(1, gs_new * gs_new, -1)
    posemb = torch.cat([posemb_tok, posemb_grid], dim=1)
    return posemb


def checkpoint_filter_fn(state_dict, model):
    """ convert patch embedding weight from manual patchify + linear proj to conv"""
    out_dict = {}
    if 'model' in state_dict:
        # For deit models
        state_dict = state_dict['model']
    for k, v in state_dict.items():
        if 'patch_embed.proj.weight' in k and len(v.shape) < 4:
            # For old models that I trained prior to conv based patchification
            O, I, H, W = model.patch_embed.proj.weight.shape
            v = v.reshape(O, -1, H, W)
        elif k == 'pos_embed' and v.shape != model.pos_embed.shape:
            # To resize pos embedding when using model at different size from pretrained weights
            v = resize_pos_embed(v, model.pos_embed)
        out_dict[k] = v
    return out_dict


