"""ViT ReID backbone (timm) with BNNeck, intermediate CLS taps and optional LoRA.

Backbones (timm names, weights loaded offline from weights/, see reid/weights.py):
  vit_in21k : vit_base_patch16_224.orig_in21k_ft_in1k  (jx_vit_base_p16_224, the TransReID ViT-B init)
  clip      : vit_base_patch16_clip_224.openai          (CLIP-ReID style image encoder)
Inputs are [0,1] images; normalisation is applied inside forward().
"""
import copy
import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from .weights import WEIGHTS, pretrained_kwargs, timm_name

BACKBONES = {k: v["timm_name"] for k, v in WEIGHTS.items()}


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank, alpha=None):
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = (alpha or rank) / rank
        self.A = nn.Parameter(torch.empty(rank, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scale

    def merged(self):
        lin = self.base
        lin.weight.data += (self.B @ self.A).to(lin.weight.dtype) * self.scale
        return lin


LORA_TARGETS = ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")


class SwitchLoRALinear(nn.Module):
    """SANER's switchable adapter: a forgetting and a retaining LoRA branch on one frozen linear layer.
    `route` (set by ReIDNet.forward) is a per-sample 0/1 tensor: 1 -> F-branch, 0 -> R-branch, None -> base only.
    `out_mask` restricts the update to some output rows (q and v of the fused qkv, as in SANER)."""

    def __init__(self, base: nn.Linear, rank, alpha, out_mask=None):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.route = None
        for b in ("f", "r"):
            A = nn.Parameter(torch.empty(rank, base.in_features))
            nn.init.kaiming_uniform_(A, a=math.sqrt(5))
            setattr(self, f"A_{b}", A)
            setattr(self, f"B_{b}", nn.Parameter(torch.zeros(base.out_features, rank)))
        self.register_buffer("out_mask", out_mask if out_mask is not None else torch.ones(base.out_features))

    def forward(self, x):
        y = self.base(x)
        if self.route is None:
            return y
        d_f = F.linear(F.linear(x, self.A_f), self.B_f)
        d_r = F.linear(F.linear(x, self.A_r), self.B_r)
        m = self.route.view(-1, *([1] * (x.dim() - 1))).to(x.dtype)
        return y + (m * d_f + (1 - m) * d_r) * (self.scale * self.out_mask.to(x.dtype))


class ReIDNet(nn.Module):
    def __init__(self, backbone="vit_in21k", num_classes=0, img_size=(256, 128), pretrained=True,
                 inter_layers=(5, 8)):
        super().__init__()
        self.cfg = dict(backbone=backbone, num_classes=num_classes, img_size=list(img_size),
                        inter_layers=list(inter_layers))
        pk = pretrained_kwargs(backbone) if pretrained else dict(pretrained=False)
        self.vit = timm.create_model(timm_name(backbone), num_classes=0, img_size=tuple(img_size), **pk)
        pc = self.vit.pretrained_cfg
        self.register_buffer("mean", torch.tensor(pc.get("mean", (0.5, 0.5, 0.5))).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(pc.get("std", (0.5, 0.5, 0.5))).view(1, 3, 1, 1))
        dim = self.vit.num_features
        self.dim = dim
        self.inter_layers = tuple(inter_layers)
        self.bnneck = nn.BatchNorm1d(dim)
        self.bnneck.bias.requires_grad_(False)
        self.classifier = nn.Linear(dim, num_classes, bias=False) if num_classes > 0 else None
        if self.classifier is not None:
            nn.init.normal_(self.classifier.weight, std=0.001)

    # ------------------------------------------------------------------ forward
    def forward(self, x, with_logits=False, route=None):
        """Returns dict(global=pre-BN CLS, feat=post-BN embedding (retrieval feature),
        inter=[raw CLS after block l for l in inter_layers], logits=optional).
        With switchable adapters (add_switch) the adapter branch is chosen per sample: `route` if given,
        else by route_mode ('auto' = SANER's test-time routing, 'r' / 'f' = force a branch, 'base' = none)."""
        if not getattr(self, "switched", False):
            return self._forward(x, with_logits)
        if route is None and self.route_mode == "auto":
            route = self.route_of(x)
        elif route is None and self.route_mode in ("r", "f"):
            route = torch.full((len(x),), float(self.route_mode == "f"), device=x.device)
        self._set_route(route)
        try:
            out = self._forward(x, with_logits)
        finally:
            self._set_route(None)
        if route is not None:
            out["route"] = route
        return out

    def _forward(self, x, with_logits=False):
        v = self.vit
        x = (x - self.mean) / self.std
        x = v.patch_embed(x)
        x = v._pos_embed(x)
        x = v.patch_drop(x)
        x = v.norm_pre(x)
        inter = []
        for i, blk in enumerate(v.blocks):
            x = blk(x)
            if i in self.inter_layers:
                inter.append(x[:, 0])
        x = v.norm(x)
        g = x[:, 0]
        f = self.bnneck(g)
        # feat_pre_bn: retrieve with the pre-BN feature (TransReID / official De-ReID test setting NECK_FEAT=before)
        out = {"global": g, "feat": g if self.cfg.get("feat_pre_bn") else f, "inter": inter}
        if with_logits and self.classifier is not None:
            out["logits"] = self.classifier(f)
        return out

    # ------------------------------------------------------------------ LoRA
    def add_lora(self, rank, alpha=None):
        """Freeze the backbone and inject LoRA into every block. Returns per-block param groups."""
        for p in self.parameters():
            p.requires_grad_(False)
        groups = []
        for blk in self.vit.blocks:
            params = []
            for name in LORA_TARGETS:
                parent_name, attr = name.split(".")
                parent = getattr(blk, parent_name)
                lin = getattr(parent, attr)
                if isinstance(lin, LoRALinear):
                    lin = lin.merged()
                lora = LoRALinear(lin, rank, alpha).to(lin.weight.device)
                setattr(parent, attr, lora)
                params += [lora.A, lora.B]
            groups.append(params)
        return groups

    def merge_lora(self):
        for blk in self.vit.blocks:
            for name in LORA_TARGETS:
                parent_name, attr = name.split(".")
                parent = getattr(blk, parent_name)
                lin = getattr(parent, attr)
                if isinstance(lin, LoRALinear):
                    setattr(parent, attr, lin.merged())
        return self

    # ------------------------------------------------------------------ SANER (switchable adapter + routing)
    def add_switch(self, rank=4, mlp_rank=8, alpha=32, first_block=6, n_protos=0):
        """Freeze everything and add F/R LoRA branches to q, v and the MLP of blocks >= first_block
        (SANER's Market config). Routing prototypes / threshold are buffers filled by set_routing()."""
        for p in self.parameters():
            p.requires_grad_(False)
        d = self.dim
        qv = torch.cat([torch.ones(d), torch.zeros(d), torch.ones(d)])
        for blk in self.vit.blocks[first_block:]:
            for name, r, mask in (("attn.qkv", rank, qv), ("mlp.fc1", mlp_rank, None), ("mlp.fc2", mlp_rank, None)):
                parent_name, attr = name.split(".")
                parent = getattr(blk, parent_name)
                lin = getattr(parent, attr)
                setattr(parent, attr, SwitchLoRALinear(lin, r, alpha, mask).to(lin.weight.device))
        dev = self.mean.device
        self.register_buffer("route_protos", torch.zeros(n_protos, d, device=dev))
        self.register_buffer("route_tau", torch.tensor(2.0, device=dev))
        self.cfg["switch"] = dict(rank=rank, mlp_rank=mlp_rank, alpha=alpha, first_block=first_block,
                                  n_protos=n_protos)
        self.switched = True
        self.route_mode = "auto"
        return [p for n, p in self.named_parameters() if n.split(".")[-1] in ("A_f", "B_f", "A_r", "B_r")]

    def set_routing(self, protos, tau):
        self.route_protos = F.normalize(protos.float(), dim=1).to(self.mean.device)
        self.route_tau.fill_(float(tau))
        self.cfg["switch"]["n_protos"] = len(protos)

    def _set_route(self, route):
        for m in self.modules():
            if isinstance(m, SwitchLoRALinear):
                m.route = route

    @torch.no_grad()
    def route_of(self, x):
        """1 where the query's original-model feature is closer than tau to some forgotten prototype."""
        return (self.route_sim(x) > self.route_tau).float()

    @torch.no_grad()
    def route_sim(self, x):
        if len(self.route_protos) == 0:
            return torch.full((len(x),), -1.0, device=x.device)
        self._set_route(None)
        f = F.normalize(self._forward(x)["feat"].float(), dim=1)
        return (f @ self.route_protos.t()).max(1)[0]

    def freeze_bn(self):
        """Keep BNNeck statistics fixed (target-only batches would corrupt them), also across .train()."""
        self._bn_frozen = True
        self.bnneck.eval()
        for p in self.bnneck.parameters():
            p.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        if getattr(self, "_bn_frozen", False):
            self.bnneck.eval()
        return self


def save_model(model, path, extra=None):
    m = copy.deepcopy(model).cpu().merge_lora()
    torch.save({"cfg": m.cfg, "state_dict": m.state_dict(), "extra": extra or {}}, path)


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    m = ReIDNet(cfg["backbone"], cfg["num_classes"], tuple(cfg["img_size"]), pretrained=False,
                inter_layers=tuple(cfg["inter_layers"]))
    m.cfg["feat_pre_bn"] = bool(cfg.get("feat_pre_bn", False))
    if cfg.get("switch"):
        m.add_switch(**cfg["switch"])
    m.load_state_dict(ck["state_dict"])
    m.extra = ck.get("extra", {})
    return m.to(device)
