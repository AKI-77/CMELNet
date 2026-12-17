"""CMELNet: TransNeXt-T with a class-conditioned Local Evidence Branch."""

import math
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from .kan import KANMatcher
from .transnext import TransNeXt


WEIGHTS_URL = ("https://huggingface.co/DaiShiResearch/transnext-tiny-224-1k/"
               "resolve/main/transnext_tiny_224_1k.pth")
WEIGHTS_SHA256 = "93cf9d0725e42687079d401d20d506b2d48237c0d71d91a47f30dabc4cce6725"


def load_imagenet(backbone, weights):
    if weights == "imagenet":
        state = torch.hub.load_state_dict_from_url(
            WEIGHTS_URL, map_location="cpu", weights_only=True, check_hash=True,
            file_name=f"transnext_tiny-{WEIGHTS_SHA256}.pth",
        )
    else:
        state = torch.load(weights, map_location="cpu", weights_only=True)
    # Replace only the ImageNet classifier. Reject incomplete backbone weights.
    state["head.weight"] = backbone.head.weight.detach()
    state["head.bias"] = backbone.head.bias.detach()
    backbone.load_state_dict(state)


class LocalEvidenceHead(nn.Module):
    def __init__(self, num_classes, topk_fraction, dim=64):
        super().__init__()
        self.topk_fraction = topk_fraction
        self.query = nn.Parameter(torch.empty(num_classes, dim))
        nn.init.normal_(self.query, std=0.02)
        self.token_norm = nn.LayerNorm(dim)
        self.match_norm = nn.LayerNorm(3 * dim)
        self.matcher = KANMatcher(3 * dim, 32)
        self.dropout = nn.Dropout(0.1)
        self.output = nn.Linear(32, 1, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, feature_map):
        batch, _, height, width = feature_map.shape
        tokens = torch.tanh(self.token_norm(feature_map.flatten(2).transpose(1, 2)))
        query = F.normalize(self.query, dim=-1)
        scores = torch.einsum("bnd,cd->bcn", F.normalize(tokens, dim=-1), query)
        k = max(1, math.ceil(height * width * self.topk_fraction))
        values, indices = scores.topk(k, dim=-1)
        # Only the selected positions participate in the temperature softmax.
        weights = (values / 0.2).softmax(-1)
        attention = torch.zeros_like(scores).scatter(-1, indices, weights)
        local = torch.einsum("bcn,bnd->bcd", attention, tokens)
        context = tokens.mean(1, keepdim=True)
        evidence = torch.cat([local, local - context, local * query], dim=-1)
        evidence = torch.tanh(self.match_norm(evidence))
        hidden = self.matcher(evidence.flatten(0, 1))
        delta = self.output(self.dropout(hidden)).reshape(batch, -1)
        delta = delta - delta.mean(-1, keepdim=True)
        return delta, attention.reshape(batch, -1, height, width)


class CMELNet(nn.Module):
    """Return [batch, classes] logits for RGB images of size 224 x 224."""

    def __init__(self, num_classes, *, topk_fraction=0.1, local_weight=1.0, weights=None):
        super().__init__()
        if num_classes < 2 or not 0 < topk_fraction <= 1:
            raise ValueError("Require at least two classes and 0 < topk_fraction <= 1")
        if not math.isfinite(local_weight) or local_weight < 0:
            raise ValueError("local_weight must be finite and nonnegative")
        self.backbone = TransNeXt(
            img_size=224, pretrain_size=224, patch_size=4, num_classes=num_classes,
            embed_dims=[72, 144, 288, 576], num_heads=[3, 6, 12, 24],
            mlp_ratios=[8, 8, 4, 4], qkv_bias=True, depths=[2, 2, 15, 2],
            norm_layer=partial(nn.LayerNorm, eps=1e-6), sr_ratios=[8, 4, 2, 1],
            drop_path_rate=0.25,
        )
        if weights is not None:
            load_imagenet(self.backbone, weights)
        self.project2 = nn.Conv2d(144, 64, 1, bias=False)
        self.project3 = nn.Conv2d(288, 64, 1, bias=False)
        self.local_head = LocalEvidenceHead(num_classes, topk_fraction)
        self.local_weight = local_weight
        self.register_buffer("local_gain", torch.tensor(1.0))

    def set_training_epoch(self, epoch):
        """Use one-based epochs. The selected gain is saved with the model."""
        self.local_gain.fill_(min(1.0, max(0.0, (epoch - 5) / 10)))

    def forward(self, x, return_details=False):
        gain = self.local_weight * self.local_gain
        if not return_details and float(gain) == 0:
            return self.backbone(x)
        global_logits, stage2, stage3 = self.backbone(x, return_stages=True)
        deep = F.interpolate(self.project3(stage3), size=stage2.shape[-2:],
                             mode="bilinear", align_corners=False)
        delta, attention = self.local_head(self.project2(stage2) + deep)
        logits = global_logits + gain * delta
        if return_details:
            return logits, {"global_logits": global_logits, "local_gain": gain,
                            "local_correction": delta, "attention": attention}
        return logits
