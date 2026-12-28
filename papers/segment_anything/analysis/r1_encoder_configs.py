"""R1: 03 §2의 디코더 대 인코더 비용 비율을 SAM 2, MobileSAM, EfficientSAM, EdgeSAM 설정으로 확장한다.

방법: 각 공식 저장소의 인코더·디코더 소스(`data/r1_sources/`, gitignore)를 meta 장치(메모리 0)에서 무작위 초기화로 만들고
`torch.utils.flop_counter.FlopCounterMode`로 곱셈 횟수(MAC = FLOPs / 2)를 센다. 가중치 로드, 학습, 실제 순전파는 없다.
기준 검증: 같은 방법으로 센 SAM ViT-B/L/H 인코더가 minimal_impl.py의 닫힌 식(scale_arith_results.json)과 일치하는지 먼저 확인한다.

실행: python r1_encoder_configs.py (torch 필요, timm은 필요 없음)
소스(`data/r1_sources/`)는 저장소에 넣지 않았다. 결과 JSON의 "sources"에 적힌 공식 저장소 파일을 받아 같은 구조로 놓아야 다시 돌릴 수 있다.
"""
import importlib.util
import json
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

HERE = Path(__file__).parent
SRC = HERE.parent / "data" / "r1_sources"
REPO = HERE.parent / "repo"
OUT = HERE / "r1_encoder_configs_results.json"
G = 1e9
DEV = torch.device("meta")
torch.set_default_device(DEV)  # 모든 모듈을 처음부터 meta에서 만들어 메모리를 쓰지 않는다
_linspace = torch.linspace
torch.linspace = lambda *a, **k: _linspace(*a, **{**k, "device": "cpu"})  # 소스가 .item()으로 드롭패스 확률을 읽음


# ---- timm 대체(설치하지 않음): 이 소스들이 쓰는 이름만 만든다 -------------------------------------
def _stub_timm():
    class DropPath(nn.Identity):
        def __init__(self, drop_prob=0.0, *a, **k):
            super().__init__()

    class SqueezeExcite(nn.Module):  # timm 구현과 같은 구조: 1x1 합성곱 둘, 전역 평균
        def __init__(self, in_chs, rd_ratio=0.25, **k):
            super().__init__()
            rd = max(1, round(in_chs * rd_ratio))
            self.conv_reduce = nn.Conv2d(in_chs, rd, 1)
            self.act1 = nn.ReLU()
            self.conv_expand = nn.Conv2d(rd, in_chs, 1)

        def forward(self, x):
            s = x.mean((2, 3), keepdim=True)
            return x * torch.sigmoid(self.conv_expand(self.act1(self.conv_reduce(s))))

    def to_2tuple(x):
        return x if isinstance(x, tuple) else (x, x)

    def trunc_normal_(t, *a, **k):
        return t

    def register_model(f):
        return f

    for name, attrs in {
        "timm": {}, "timm.models": {},
        "timm.models.layers": dict(DropPath=DropPath, SqueezeExcite=SqueezeExcite, to_2tuple=to_2tuple, trunc_normal_=trunc_normal_),
        "timm.models.registry": dict(register_model=register_model),
        "timm.models.vision_transformer": dict(trunc_normal_=trunc_normal_),
    }.items():
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
    # sam2: iopath, sam2.utils.misc
    iop = types.ModuleType("iopath"); iop_c = types.ModuleType("iopath.common"); iop_f = types.ModuleType("iopath.common.file_io")
    iop_f.g_pathmgr = None
    sys.modules.update({"iopath": iop, "iopath.common": iop_c, "iopath.common.file_io": iop_f})
    su = types.ModuleType("sam2.utils"); sm = types.ModuleType("sam2.utils.misc"); sm.mask_to_box = None
    sys.modules.update({"sam2.utils": su, "sam2.utils.misc": sm})


def load_pkg(name, path):
    spec = importlib.util.spec_from_file_location(name, path, submodule_search_locations=[str(path.parent)] if path.name == "__init__.py" else None)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def count(module, *inputs, **kw):
    module = module.to(DEV)
    module.eval()
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        module(*inputs, **kw)
    return fc.get_total_flops() / 2  # MAC


def nparams(m):
    return sum(p.numel() for p in m.parameters())


def img():
    return torch.empty(1, 3, 1024, 1024, device=DEV)


res = {"sources": {
    "sam2": "facebookresearch/sam2, sam2/modeling/backbones/{hieradet,image_encoder}.py, sam2/modeling/sam/{mask_decoder,transformer}.py, configs/sam2.1/sam2.1_hiera_{t,s,b+,l}.yaml",
    "mobilesam": "ChaoningZhang/MobileSAM, mobile_sam/modeling/tiny_vit_sam.py, mobile_sam/build_sam.py (TinyViT 5M 설정)",
    "efficientsam": "yformer/EfficientSAM, efficient_sam/{efficient_sam,efficient_sam_encoder}.py (ViT-Ti, ViT-S 설정)",
    "edgesam": "chongzhou96/EdgeSAM, edge_sam/modeling/{rep_vit,common}.py, edge_sam/build_sam.py (RepViT m1)",
    "method": "meta 장치 + FlopCounterMode, MAC = FLOPs/2, 가중치 없음, 실제 순전파 없음",
}}
_stub_timm()

# ---- 0. 기준 검증: 공식 SAM ViT-B/L/H -------------------------------------------------------------
from functools import partial  # noqa: E402

# 공식 패키지 __init__은 torchvision을 부르므로, modeling 하위 두 파일만 파일 경로로 불러온다
_p = types.ModuleType("samv1"); _p.__path__ = [str(REPO / "segment_anything" / "modeling")]; sys.modules["samv1"] = _p
load_pkg("samv1.common", REPO / "segment_anything" / "modeling" / "common.py")
ImageEncoderViT = load_pkg("samv1.image_encoder", REPO / "segment_anything" / "modeling" / "image_encoder.py").ImageEncoderViT

base = json.loads((HERE / "scale_arith_results.json").read_text())
res["sam_check"] = {}
for name, dim, depth, heads, gidx in [("ViT-B", 768, 12, 12, (2, 5, 8, 11)), ("ViT-L", 1024, 24, 16, (5, 11, 17, 23)), ("ViT-H", 1280, 32, 16, (7, 15, 23, 31))]:
    enc = ImageEncoderViT(depth=depth, embed_dim=dim, img_size=1024, mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), num_heads=heads,
                          patch_size=16, qkv_bias=True, use_rel_pos=True, global_attn_indexes=gidx, window_size=14, out_chans=256)
    macs = count(enc, img())
    res["sam_check"][name] = dict(counted_gmacs=macs / G, closed_form_gmacs=base["encoder_params_by_size"][name]["gmacs"],
                                  params_m=nparams(enc.to(DEV)) / 1e6)

# ---- 1. SAM 2 (Hiera T/S/B+/L, 설정 yaml 값 그대로) ---------------------------------------------
sys.path.insert(0, str(SRC / "sam2pkg"))
hd = importlib.import_module("sam2.modeling.backbones.hieradet")
ie = importlib.import_module("sam2.modeling.backbones.image_encoder")
md = importlib.import_module("sam2.modeling.sam.mask_decoder")
tr = importlib.import_module("sam2.modeling.sam.transformer")
pe = importlib.import_module("sam2.modeling.position_encoding")

sam2_cfg = {
    "SAM2.1 Hiera-T": dict(embed_dim=96, num_heads=1, stages=(1, 2, 7, 2), global_att_blocks=(5, 7, 9), chans=[768, 384, 192, 96]),
    "SAM2.1 Hiera-S": dict(embed_dim=96, num_heads=1, stages=(1, 2, 11, 2), global_att_blocks=(7, 10, 13), chans=[768, 384, 192, 96]),
    "SAM2.1 Hiera-B+": dict(embed_dim=112, num_heads=2, chans=[896, 448, 224, 112]),  # stages, window, global은 Hiera 기본값(yaml에 없음)
    "SAM2.1 Hiera-L": dict(embed_dim=144, num_heads=2, stages=(2, 6, 36, 4), global_att_blocks=(23, 33, 43), window_spec=(8, 4, 16, 8), chans=[1152, 576, 288, 144]),
}


def sam2_decoder():
    d = md.MaskDecoder(transformer_dim=256, transformer=tr.TwoWayTransformer(depth=2, embedding_dim=256, mlp_dim=2048, num_heads=8),
                       num_multimask_outputs=3, use_high_res_features=True, iou_prediction_use_sigmoid=True, pred_obj_scores=True,
                       pred_obj_scores_mlp=True, use_multimask_token_for_obj_ptr=True)
    return d


res["sam2_encoders"] = {}
for name, c in sam2_cfg.items():
    kw = {k: v for k, v in c.items() if k != "chans"}
    kw["window_pos_embed_bkg_spatial_size"] = (7, 7)
    trunk = hd.Hiera(**kw)
    neck = ie.FpnNeck(position_encoding=pe.PositionEmbeddingSine(num_pos_feats=256, normalize=True, scale=None, temperature=10000),
                      d_model=256, backbone_channel_list=c["chans"], fpn_top_down_levels=[2, 3], fpn_interp_model="nearest")
    enc = ie.ImageEncoder(trunk=trunk, neck=neck, scalp=1)
    macs = count(enc, img())
    res["sam2_encoders"][name] = dict(gmacs=macs / G, params_m=nparams(enc) / 1e6, trunk_params_m=nparams(trunk) / 1e6)

dec2 = sam2_decoder().to(DEV).eval()
hr = [torch.empty(1, 32, 256, 256, device=DEV), torch.empty(1, 64, 128, 128, device=DEV)]
with torch.no_grad(), FlopCounterMode(display=False) as fc:
    dec2(image_embeddings=torch.empty(1, 256, 64, 64, device=DEV), image_pe=torch.empty(1, 256, 64, 64, device=DEV),
         sparse_prompt_embeddings=torch.empty(1, 2, 256, device=DEV), dense_prompt_embeddings=torch.empty(1, 256, 64, 64, device=DEV),
         multimask_output=True, repeat_image=False, high_res_features=hr)
res["sam2_decoder"] = dict(gmacs_one_point=fc.get_total_flops() / 2 / G, params_m=nparams(dec2) / 1e6,
                           note="점 1개(토큰 2개: 점+빈 점) 프롬프트, 고해상도 특징(256x256x32, 128x128x64)과 객체 점수 포함. 프롬프트 인코더·기억 모듈은 제외")

# ---- 2. MobileSAM (TinyViT-5M) ---------------------------------------------------------------------
tv = load_pkg("tiny_vit_sam", SRC / "tiny_vit_sam.py")
tiny = tv.TinyViT(img_size=1024, in_chans=3, num_classes=1000, embed_dims=[64, 128, 160, 320], depths=[2, 2, 6, 2], num_heads=[2, 4, 5, 10],
                  window_sizes=[7, 7, 14, 7], mlp_ratio=4.0, drop_rate=0.0, drop_path_rate=0.0, use_checkpoint=False,
                  mbconv_expand_ratio=4.0, local_conv_size=3, layer_lr_decay=0.8)
res["mobilesam_encoder"] = dict(gmacs=count(tiny, img()) / G, params_m=nparams(tiny) / 1e6)

# ---- 3. EfficientSAM (ViT-Ti, ViT-S) ---------------------------------------------------------------
pkg = types.ModuleType("effpkg"); pkg.__path__ = [str(SRC / "eff")]; sys.modules["effpkg"] = pkg
for f in ["mlp"]:
    load_pkg(f"effpkg.{f}", SRC / "eff" / f"{f}.py")
eenc = load_pkg("effpkg.efficient_sam_encoder", SRC / "eff" / "efficient_sam_encoder.py")
res["efficientsam_encoders"] = {}
for name, dim, heads in [("EfficientSAM ViT-Ti", 192, 3), ("EfficientSAM ViT-S", 384, 6)]:
    e = eenc.ImageEncoderViT(img_size=1024, patch_size=16, in_chans=3, patch_embed_dim=dim, normalization_type="layer_norm", depth=12,
                             num_heads=heads, mlp_ratio=4.0, neck_dims=[256, 256], act_layer=nn.GELU)
    res["efficientsam_encoders"][name] = dict(gmacs=count(e, img()) / G, params_m=nparams(e) / 1e6)

# ---- 4. EdgeSAM (RepViT m1) ------------------------------------------------------------------------
epkg = types.ModuleType("edgepkg"); epkg.__path__ = [str(SRC / "edge")]; sys.modules["edgepkg"] = epkg
load_pkg("edgepkg.common", SRC / "edge" / "common.py")
src = (SRC / "edge" / "rep_vit.py").read_text().replace("from .common", "from edgepkg.common")
rv = types.ModuleType("edgepkg.rep_vit"); rv.__package__ = "edgepkg"; sys.modules["edgepkg.rep_vit"] = rv
exec(compile(src, "rep_vit.py", "exec"), rv.__dict__)
edge = rv.RepViT(arch="m1", img_size=1024, upsample_mode="bicubic", fuse=True)
res["edgesam_encoder"] = dict(gmacs=count(edge, img()) / G, params_m=nparams(edge) / 1e6,
                              note="공식 build_edge_sam의 설정(fuse=True: 단계 2·3 특징을 256채널로 합치는 구조). 합성곱+BN과 RepVGG 가지는 학습 구조 그대로 센 값이라 추론용 재매개화 뒤에는 이보다 작을 수 있음. 출력은 256채널 64x64")

# ---- 5. SAM형 디코더(MobileSAM, EfficientSAM, EdgeSAM 공통 가정) 대 인코더 ------------------------
sam_dec = base["decoder_by_prompt"]["점 1개"]["gmacs"]
rows = []


def add(name, enc_g, dec_g, params_m, source):
    rows.append(dict(model=name, encoder_gmacs=enc_g, decoder_gmacs=dec_g, decoder_over_encoder=dec_g / enc_g,
                     break_even_prompts=enc_g / dec_g, encoder_params_m=params_m, decoder_source=source))


for n in ("ViT-H", "ViT-L", "ViT-B"):
    add(f"SAM {n}", base["encoder_params_by_size"][n]["gmacs"], sam_dec, base["encoder_params_by_size"][n]["total_with_neck"] / 1e6, "닫힌 식(minimal_impl)")
for n, v in res["sam2_encoders"].items():
    add(n, v["gmacs"], res["sam2_decoder"]["gmacs_one_point"], v["params_m"], "공식 sam2 MaskDecoder 센 값")
add("MobileSAM (TinyViT-5M)", res["mobilesam_encoder"]["gmacs"], sam_dec, res["mobilesam_encoder"]["params_m"], "SAM 디코더와 같은 구조 가정(공식 build_sam.py: 같은 TwoWayTransformer 설정)")
for n, v in res["efficientsam_encoders"].items():
    add(n, v["gmacs"], sam_dec, v["params_m"], "SAM 디코더와 같은 차원 가정(디코더 소스는 세지 않음, 아래 주의)")
add("EdgeSAM (RepViT m1)", res["edgesam_encoder"]["gmacs"], sam_dec, res["edgesam_encoder"]["params_m"], "공식 build_sam.py: SAM과 같은 TwoWayTransformer(2층, 2048)")
res["table"] = rows
res["break_even_note"] = "break_even_prompts = 인코더 MAC / 점 1개 디코더 MAC. 프롬프트가 이 수를 넘으면 디코더 총합이 인코더 1회를 넘는다."
OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False))

print(json.dumps(res["sam_check"], indent=1))
for r in rows:
    print(f"{r['model']:28s} enc {r['encoder_gmacs']:9.2f}  dec {r['decoder_gmacs']:6.3f}  dec/enc {r['decoder_over_encoder']*100:7.3f}%  break-even {r['break_even_prompts']:8.1f}  params {r['encoder_params_m']:.2f}M")
