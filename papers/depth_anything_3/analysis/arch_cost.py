"""DA3 파라미터 수와 어텐션 비용의 닫힌 식 계산 (표준 라이브러리만).

공식 코드(repo/src/depth_anything_3, 커밋은 README 참조)의 config와 모듈 정의를 읽고 직접 센다.
HF 체크포인트 파라미터 수(모델 카드 API의 safetensors total)와 대조한다.
실행: python3 -I analysis/arch_cost.py  -> analysis/arch_cost_results.json
"""
import json
from pathlib import Path

OUT = Path(__file__).with_name("arch_cost_results.json")


def lin(i, o, bias=True):
    return i * o + (o if bias else 0)


def ln(d):
    return 2 * d


def conv(i, o, k, bias=True, groups=1):
    return (i // groups) * o * k * k + (o if bias else 0)


def block(d, heads, ffn="mlp", qk_norm=False, ls=True, ratio=4):
    hd = d // heads
    p = ln(d) + lin(d, 3 * d) + lin(d, d) + ln(d)
    if qk_norm:
        p += 2 * ln(hd)
    if ls:
        p += 2 * d
    if ffn == "mlp":
        h = int(d * ratio)
        p += lin(d, h) + lin(h, d)
    else:  # swiglufused
        h = (int(d * ratio * 2 / 3) + 7) // 8 * 8
        p += lin(d, 2 * h) + lin(h, d)
    return p


VIT = {  # name: (dim, depth, heads, ffn)
    "vits": (384, 12, 6, "mlp"),
    "vitb": (768, 12, 12, "mlp"),
    "vitl": (1024, 24, 16, "mlp"),
    "vitg": (1536, 40, 24, "swiglu"),
}


def backbone(name, alt_start, qknorm_start, img=518, patch=14):
    d, L, h, ffn = VIT[name]
    n_pos = (img // patch) ** 2 + 1
    p = conv(3, d, patch) + d + n_pos * d + 2 * d  # patch_embed, cls, pos_embed, camera_token(2,d)
    for i in range(L):
        p += block(d, h, ffn, qk_norm=(qknorm_start != -1 and i >= qknorm_start))
    p += ln(d)
    return p


def fusion(f, residual=True):
    rcu = 2 * conv(f, f, 3)
    return (rcu if residual else 0) + rcu + conv(f, f, 1)


def dual_dpt(dim_in, f, oc):
    p = ln(dim_in) + sum(conv(dim_in, c, 1) for c in oc)
    p += oc[0] * oc[0] * 16 + oc[0] + oc[1] * oc[1] * 4 + oc[1] + conv(oc[3], oc[3], 3)
    p += sum(conv(oc[i], f, 3, bias=False) for i in range(4))  # layer*_rn
    main = 3 * fusion(f) + fusion(f, residual=False) + conv(f, f // 2, 3) + conv(f // 2, 32, 3) + conv(32, 2, 1)
    aux_fus = 3 * fusion(f) + fusion(f, residual=False)
    pre = [conv(f, f // 2, 3), conv(f // 2, f, 3), conv(f, f // 2, 3), conv(f // 2, f, 3), conv(f, f // 2, 3)]
    aux_pre = 4 * sum(pre)
    aux_out = 4 * (conv(f // 2, 32, 3) + ln(32) + conv(32, 7, 1))
    used_aux = fusion(f) * 3 + fusion(f, residual=False) + sum(pre) + (conv(f // 2, 32, 3) + ln(32) + conv(32, 7, 1))
    total = p + main + aux_fus + aux_pre + aux_out
    # forward가 쓰는 보조 가지: 4단계 중 마지막 단계의 pre/out만 최종 출력에 기여
    dead_aux = 3 * sum(pre) + 3 * (conv(f // 2, 32, 3) + ln(32) + conv(32, 7, 1))
    return total, dead_aux


def plain_dpt(dim_in, f, oc, sky=True):
    p = sum(conv(dim_in, c, 1) for c in oc)
    p += oc[0] * oc[0] * 16 + oc[0] + oc[1] * oc[1] * 4 + oc[1] + conv(oc[3], oc[3], 3)
    p += sum(conv(oc[i], f, 3, bias=False) for i in range(4))
    p += 3 * fusion(f) + fusion(f, residual=False) + conv(f, f // 2, 3) + conv(f // 2, 32, 3) + conv(32, 1, 1)
    if sky:
        p += conv(f // 2, 32, 3) + conv(32, 1, 1)
    return p


def cam_enc(d):
    p = lin(9, d // 2) + lin(d // 2, d) + ln(d) + ln(d)
    p += 4 * block(d, 16, "mlp", ls=True)
    return p


def cam_dec(d):
    return 2 * lin(d, d) + lin(d, 3) + lin(d, 4) + lin(d, 2)


CFG = {  # 이름: (vit, alt_start, qknorm_start, features, out_channels, cam_enc dim_out, cam_dec dim_in)
    "DA3-Small": ("vits", 4, 4, 64, [48, 96, 192, 384], 384, 768),
    "DA3-Base": ("vitb", 4, 4, 128, [96, 192, 384, 768], 768, 1536),
    "DA3-Large": ("vitl", 8, 8, 256, [256, 512, 1024, 1024], 1024, 2048),
    "DA3-Giant": ("vitg", 13, 13, 256, [256, 512, 1024, 1024], 1536, 3072),
}
HF = {"DA3-Small": 34299463, "DA3-Base": 135366599, "DA3-Large": 410941767, "DA3-Giant": 1355674125,
      "DA3METRIC-LARGE": 334171394, "DA3NESTED-GIANT-LARGE": 1689845519}
PAPER_T2 = {"DA3-Small": 0.03e9, "DA3-Base": 0.11e9, "DA3-Large": 0.36e9, "DA3-Giant": 1.10e9}
PAPER_T8 = {  # backbone, DualDPT, CameraHead (논문 표 8, B)
    "DA3-Small": (0.022, 0.003, 0.001), "DA3-Base": (0.086, 0.015, 0.004),
    "DA3-Large": (0.300, 0.047, 0.008), "DA3-Giant": (1.130, 0.050, 0.018)}
README_PARAMS = {"DA3-Small": 0.08e9, "DA3-Base": 0.12e9, "DA3-Large": 0.35e9, "DA3-Giant": 1.15e9}

R = {"models": {}}
for name, (vit, alt, qk, f, oc, ce_d, cd_in) in CFG.items():
    d, L, h, ffn = VIT[vit]
    bb = backbone(vit, alt, qk)
    head, dead = dual_dpt(cd_in, f, oc)
    ce = cam_enc(ce_d)
    cd = cam_dec(cd_in)
    tot = bb + head + ce + cd
    n_global = sum(1 for i in range(L) if i >= alt and i % 2 == 1)
    R["models"][name] = {
        "backbone": bb, "dual_dpt": head, "dead_aux_in_dual_dpt": dead, "cam_enc": ce, "cam_dec": cd,
        "total_no_gs": tot, "hf_safetensors_total": HF[name],
        "diff_vs_hf": HF[name] - tot, "rel_diff_vs_hf_pct": round(100 * (HF[name] - tot) / HF[name], 3),
        "paper_table2_params": PAPER_T2[name], "readme_params": README_PARAMS[name],
        "paper_table8_sum_B": round(sum(PAPER_T8[name]), 3), "paper_table8": PAPER_T8[name],
        "layers": L, "alt_start": alt, "global_layers": n_global, "local_only_layers": L - n_global,
        "frac_global": round(n_global / L, 3), "ratio_Ls_to_Lg_code": f"{alt}:{L - alt}",
    }

# 단일 이미지 메트릭/단안 모델
d, L, h, ffn = VIT["vitl"]
mono = backbone("vitl", -1, -1) - 2 * d + plain_dpt(1024, 256, [256, 512, 1024, 1024], sky=True)
R["models"]["DA3METRIC-LARGE(DA3MONO-LARGE)"] = {"total": mono, "hf_safetensors_total": HF["DA3METRIC-LARGE"], "diff_vs_hf": HF["DA3METRIC-LARGE"] - mono}

# 글로벌 어텐션 비교: VGGT 48블록 중 24 글로벌, DA3 L/3 글로벌 (프레임 N, 토큰 T=패치수+1)
def attn_macs(N, T, d, layers_global, layers_local):
    # QK^T와 AV: 2 * tokens^2 * d. 글로벌은 (N*T)^2, 로컬은 N*T^2
    g = layers_global * 2 * (N * T) ** 2 * d
    l = layers_local * 2 * N * T ** 2 * d
    return g + l


T = (504 // 14) * (336 // 14) + 1  # 504x336 입력(표 8 설정) -> 36x24 패치
R["tokens_504x336"] = T
vg = {}
for N in (2, 10, 32, 100, 500, 1000):
    # VGGT: DINO L 24층 로컬(d=1024) + 교대 24 글로벌 + 24 프레임, 트렁크 d=1024
    v = attn_macs(N, T + 5, 1024, 24, 24 + 24)
    g_giant = attn_macs(N, T, 1536, R["models"]["DA3-Giant"]["global_layers"], 40 - R["models"]["DA3-Giant"]["global_layers"])
    g_large = attn_macs(N, T, 1024, R["models"]["DA3-Large"]["global_layers"], 24 - R["models"]["DA3-Large"]["global_layers"])
    vg[N] = {"vggt_attn_GMACs": round(v / 1e9, 1), "da3_giant_attn_GMACs": round(g_giant / 1e9, 1), "da3_large_attn_GMACs": round(g_large / 1e9, 1)}
R["attn_macs_504x336"] = vg
OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False))
for k, v in R["models"].items():
    print(k, {a: v[a] for a in v if a in ("backbone", "dual_dpt", "cam_enc", "cam_dec", "total_no_gs", "total", "hf_safetensors_total", "diff_vs_hf", "rel_diff_vs_hf_pct", "ratio_Ls_to_Lg_code", "frac_global")})
print(vg)
