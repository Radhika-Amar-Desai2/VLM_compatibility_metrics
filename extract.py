"""One forward pass per (model, resolution); features stay on the GPU as float32.

Encoders mirror the vision encoders in OCL-Property-Prediction, including layer / resolution variants.
Layers follow that codebase's convention: HF `hidden_states[layer]` (-1 = last, pre final LayerNorm) and, for
Perception Encoder, the 0-indexed block `layer_idx` (so "layer_41" in their checkpoint names is idx 40).
Global image feature = last-layer CLS token when the model has one, else the mean of the patch tokens.
All layers of a group are captured in the same forward pass.
"""
import os
import sys
from dataclasses import dataclass

import torch

PE_REPO = os.environ.get(
    "PE_REPO",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../OCL-Property-Prediction/perception_models"),
)

LLM_NAME = "Qwen/Qwen2.5-7B-Instruct"


@dataclass
class Group:
    gid: str
    kind: str        # clip | dinov2 | dinov3 | siglip | ijepa | vjepa2 | pe
    ident: str       # HF repo id, or PE config name
    layers: tuple    # layers captured in one pass
    res: int = 0     # PE operating resolution
    prefix: int = 1  # number of leading non-patch tokens (CLS etc.); 0 -> mean-pool patches


GROUPS = [
    Group("clip_l14_336", "clip", "openai/clip-vit-large-patch14-336", (-1, -2)),
    Group("dinov2_b14", "dinov2", "facebook/dinov2-base", (-1, -2)),
    Group("dinov3_b16", "dinov3", "facebook/dinov3-vitb16-pretrain-lvd1689m", (-1,), prefix=5),  # CLS + 4 registers
    Group("siglip_b16_224", "siglip", "google/siglip-base-patch16-224", (-1,), prefix=0),
    Group("ijepa_h14", "ijepa", "facebook/ijepa_vith14_1k", (-1,), prefix=0),
    Group("vjepa2_l", "vjepa2", "facebook/vjepa2-vitl-fpc64-256", (-1,), prefix=0),
    Group("pe_core_g14@448", "pe", "PE-Core-G14-448", (-1, 31, 40), res=448, prefix=0),
    Group("pe_core_g14@336", "pe", "PE-Core-G14-448", (-1, 31, 40, 46), res=336, prefix=0),
    Group("pe_core_l14@336", "pe", "PE-Core-L14-336", (-1,), res=336),
    Group("pe_lang_g14@336", "pe", "PE-Lang-G14-448", (31, 40), res=336, prefix=0),
    Group("pe_spatial_g14@336", "pe", "PE-Spatial-G14-448", (-1,), res=336, prefix=0),
    Group("pe_spatial_g14@448", "pe", "PE-Spatial-G14-448", (-1,), res=448, prefix=0),
    Group("pe_spatial_l14@336", "pe", "PE-Spatial-L14-448", (-1,), res=336),
    Group("pe_spatial_l14@448", "pe", "PE-Spatial-L14-448", (-1,), res=448),
]


def variant_name(g: Group, layer: int) -> str:
    return f"{g.gid}_L{layer}"


def all_variants():
    return {variant_name(g, l): g for g in GROUPS for l in g.layers}


def _batches(items, bs):
    for i in range(0, len(items), bs):
        yield items[i:i + bs]


@torch.no_grad()
def extract_text(captions, device, batch_size=16, pool="mean"):
    """Second-to-last-layer hidden state of the LLM, pooled over tokens (paper's text feature)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(LLM_NAME)
    tok.padding_side = "right"
    llm = AutoModelForCausalLM.from_pretrained(LLM_NAME, torch_dtype=torch.bfloat16).to(device).eval()
    feats = []
    for batch in _batches(captions, batch_size):
        enc = tok(batch, return_tensors="pt", padding=True).to(device)
        h = llm.model(**enc, output_hidden_states=True).hidden_states[-2].float()
        mask = enc["attention_mask"].unsqueeze(-1).float()
        if pool == "mean":
            feats.append((h * mask).sum(1) / mask.sum(1))
        else:  # last non-pad token
            idx = enc["attention_mask"].sum(1) - 1
            feats.append(h[torch.arange(h.shape[0], device=device), idx])
    del llm
    torch.cuda.empty_cache()
    return torch.cat(feats)


def _pool(tokens, prefix):
    return tokens[:, 0] if prefix >= 1 else tokens.mean(1)


def _patch_tokens(tokens, prefix):
    return tokens[:, prefix:]


@torch.no_grad()
def extract_group(g: Group, images, device, batch_size=16):
    """Returns {variant_name: (N, D) float32 GPU tensor} for every layer in the group, from one pass."""
    if g.kind == "pe":
        return _extract_pe(g, images, device, batch_size)
    import torchvision.transforms as T
    if g.kind == "vjepa2":
        from transformers import AutoModel
        model = AutoModel.from_pretrained(g.ident).to(device).eval()
        tf = T.Compose([T.Resize(256, T.InterpolationMode.BICUBIC), T.CenterCrop(256), T.ToTensor(),
                        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        proc = lambda ims: torch.stack([tf(i) for i in ims])
    else:
        from transformers import AutoImageProcessor, AutoModel, CLIPImageProcessor, CLIPVisionModel, SiglipVisionModel
        cls = {"clip": CLIPVisionModel, "siglip": SiglipVisionModel}.get(g.kind, AutoModel)
        model = cls.from_pretrained(g.ident, use_safetensors=True).to(device).eval()
        ip = (CLIPImageProcessor if g.kind == "clip" else AutoImageProcessor).from_pretrained(g.ident)
        proc = lambda ims: ip(images=ims, return_tensors="pt")["pixel_values"]

    out = {l: [] for l in g.layers}
    for batch in _batches(images, batch_size):
        x = proc(batch).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if g.kind == "vjepa2":  # image repeated over 16 frames, as in OCL-Property-Prediction
                o = model(pixel_values_videos=x.unsqueeze(1).repeat(1, 16, 1, 1, 1), output_hidden_states=True)
            else:
                o = model(pixel_values=x, output_hidden_states=True)
        for l in g.layers:
            # I-JEPA / V-JEPA2 use last_hidden_state (post final LN), as in the codebase
            h = o.last_hidden_state if g.kind in ("ijepa", "vjepa2") else o.hidden_states[l]
            out[l].append(_pool(h, g.prefix).float())
    del model
    torch.cuda.empty_cache()
    return {variant_name(g, l): torch.cat(v) for l, v in out.items()}


@torch.no_grad()
def _extract_pe(g: Group, images, device, batch_size):
    sys.path.insert(0, PE_REPO)
    import torchvision.transforms as T
    from core.vision_encoder.pe import VisionTransformer
    model = VisionTransformer.from_config(g.ident, pretrained=True).to(device).eval()
    n_layers = model.layers
    tf = T.Compose([T.Resize((g.res, g.res), T.InterpolationMode.BILINEAR), T.ToTensor(),
                    T.Normalize([0.5] * 3, [0.5] * 3)])
    assert model.use_cls_token == (g.prefix == 1), g.gid

    captured = {}
    hooks = []
    for l in g.layers:
        idx = (n_layers + l) % n_layers  # same indexing as Transformer.forward(layer_idx=...)
        hooks.append(model.transformer.resblocks[idx].register_forward_hook(
            lambda m, i, o, l=l: captured.__setitem__(l, o)))

    out = {l: [] for l in g.layers}
    for batch in _batches(images, batch_size):
        x = torch.stack([tf(i) for i in batch]).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model.forward_features(x, norm=True, layer_idx=max((n_layers + l) % n_layers for l in g.layers))
            for l in g.layers:
                out[l].append(_pool(model.ln_post(captured[l]), g.prefix).float())  # norm=True -> ln_post
    for h in hooks:
        h.remove()
    del model
    torch.cuda.empty_cache()
    return {variant_name(g, l): torch.cat(v) for l, v in out.items()}
