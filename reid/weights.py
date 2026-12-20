"""Offline pretrained weights (the training server cannot reach HuggingFace).

Weights live in $REID_WEIGHTS_DIR (default <repo>/weights) and are fetched once with
`python tools/fetch_weights.py`. GitHub URLs go through a proxy prefix ($GH_PROXY, default
https://ghfast.top/); non-GitHub URLs are tried directly. Every file is checked by SHA-256.

  vit_in21k : timm vit_base_patch16_224.orig_in21k_ft_in1k = jx_vit_base_p16_224-80ecf9dd.pth
              (original Google ViT-B/16, IN-21k -> IN-1k; the TransReID-style ReID initialisation),
              hosted on a GitHub release -> reachable through the proxy.
  clip      : OpenAI CLIP ViT-B/16 image tower. Only hosted on OpenAI's Azure CDN (not GitHub);
              if the server cannot reach it, download ViT-B-16.pt on any machine with internet and
              import it with `tools/fetch_weights.py --backbones clip --src ViT-B-16.pt`.
"""
import os

EXP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PROXY = "https://ghfast.top/"

WEIGHTS = {
    "vit_in21k": dict(
        timm_name="vit_base_patch16_224.orig_in21k_ft_in1k",
        file="jx_vit_base_p16_224-80ecf9dd.pth",
        urls=["https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/"
              "jx_vit_base_p16_224-80ecf9dd.pth"],
        sha256_prefix="80ecf9dd",
        kind="state_dict",
    ),
    "clip": dict(
        timm_name="vit_base_patch16_clip_224.openai",
        file="clip_vit_b16_openai_state_dict.pth",  # converted from the TorchScript archive
        urls=["https://openaipublic.azureedge.net/clip/models/"
              "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt"],
        sha256_prefix="5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f",
        kind="openai_jit",
    ),
}


def weights_dir():
    return os.environ.get("REID_WEIGHTS_DIR", os.path.join(EXP_ROOT, "weights"))


def local_path(backbone):
    return os.path.join(weights_dir(), WEIGHTS[backbone]["file"])


def timm_name(backbone):
    return WEIGHTS[backbone]["timm_name"] if backbone in WEIGHTS else backbone


def pretrained_kwargs(backbone):
    """kwargs for timm.create_model: load from the local file; never touch the network.
    Set REID_ALLOW_HUB=1 to fall back to timm's default (HuggingFace) download."""
    if backbone in WEIGHTS:
        p = local_path(backbone)
        if os.path.isfile(p):
            return dict(pretrained=True, pretrained_cfg_overlay=dict(file=p))
    if os.environ.get("REID_ALLOW_HUB") == "1":
        return dict(pretrained=True)
    raise FileNotFoundError(
        f"pretrained weights for '{backbone}' not found at {local_path(backbone) if backbone in WEIGHTS else '?'}.\n"
        f"Run: python tools/fetch_weights.py --backbones {backbone}   (see reid/weights.py), "
        f"or set REID_ALLOW_HUB=1 on a machine that can reach HuggingFace.")
