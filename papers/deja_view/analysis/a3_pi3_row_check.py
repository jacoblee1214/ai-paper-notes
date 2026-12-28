"""A3: Déjà View 표 3의 Pi3 행(959M, 153.8 TFLOPs, 장당 6.4, 최대 메모리 6.6 GiB, IR 77.4, AUC@30 88.6)을
`pi3_geometry/` 분석의 닫힌 식(매개변수·구조)과 대조한다. 표집·모델 호출 없음.
- 매개변수: ../pi3_geometry/analysis/pi3_checks_results.json (V7)
- FLOPs: pi3_geometry의 구조(인코더 24블록 + 교대 36블록 + 디코더 3x5블록 + 헤드)로 24장 FLOPs를 같은 관례(2 FLOPs/MAC)로 센다.
실행: python3 analysis/a3_pi3_row_check.py
"""
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
PI3 = HERE.parent.parent / "pi3_geometry" / "analysis" / "pi3_checks_results.json"
d = 1024
R = {}
deja = {"params_M": 959, "TFLOPs": 153.8, "TFLOPs_per_img": 6.4, "peak_GiB": 6.6, "IR": 77.4, "AUC30": 88.6}
R["deja_view_table3_pi3_row"] = deja

# 1. 매개변수
if PI3.exists():
    v7 = json.load(open(PI3))["V7_params_and_macs"]
    R["params"] = {"pi3_geometry_closed_form": v7["total_closed_form"], "HF_metadata": v7["HF_metadata_total_params"],
                   "deja_table3_M": 959, "closed_form_M": v7["total_closed_form"] / 1e6, "match_at_M_rounding": round(v7["total_closed_form"] / 1e6) == 959}

# 2. FLOPs (MAC x 2). 토큰 구성: 시점당 패치 P + DINOv2 cls 1 + 레지스터 4 = P + 5. 트렁크도 같은 P + 5 (등록 토큰 5개를 인코더 출력에 더함)
def blk_lin(t):  # 토큰 t개에 대한 한 블록의 선형 MAC (qkv 3d^2 + proj d^2 + mlp 8 d^2)
    return 12 * d * d * t
def attn(seq, n_seq):  # 길이 seq 시퀀스 n_seq개의 QK^T + AV MAC
    return 2 * seq * seq * d * n_seq

def pi3_flops(N, P, include_heads=True):
    t = P + 5; T = N * t
    macs = {}
    macs["patch_embed"] = N * P * 3 * 14 * 14 * d
    macs["encoder_24"] = 24 * (blk_lin(T) + attn(t, N))
    macs["trunk_36"] = 36 * blk_lin(T) + 18 * attn(t, N) + 18 * attn(T, 1)
    dec_one = T * 2 * d * d + 5 * (blk_lin(T) + attn(t, N)) + T * d * 1024          # 투영 2048->1024, 5블록(프레임 어텐션), 출력 선형(1024 또는 512)
    macs["decoders_3x5"] = 3 * dec_one
    if include_heads:
        macs["point_head"] = N * P * d * 3 * 196
        macs["conf_head"] = N * P * d * 196
        macs["camera_head"] = N * P * (8 * 512 * 512)      # ResConv 2개(각 3 선형) + 선형 2개 (512 폭), 토큰 단위로 가정
    tot = sum(macs.values())
    return {k: v * 2 / 1e12 for k, v in macs.items()}, tot * 2 / 1e12
rows = {}
for name, P in (("504x504", 36 * 36), ("518x518", 37 * 37), ("504x378", 36 * 27)):
    parts, tot = pi3_flops(24, P)
    _, tot_nohead = pi3_flops(24, P, include_heads=False)
    rows[name] = {"patches": P, "TFLOPs_total": tot, "TFLOPs_without_heads": tot_nohead, "per_img": tot / 24,
                  "ratio_to_deja_153.8": tot / 153.8, "parts_TFLOPs": {k: round(v, 2) for k, v in parts.items()}}
R["flops_closed_form_N24"] = rows
# Déjà View의 같은 방식이 이 모델에 대해 504x504에서 75.96(논문 75.9)로 맞으므로, 같은 형태에서 Pi3가 153.8과 맞는지가 확인 대상
R["deja_shape_ours_75.96_at_504x504_ratio_pi3_over_ours"] = rows["504x504"]["TFLOPs_total"] / 75.96
R["note"] = "헤드 구성(점·신뢰도 헤드의 선형, 카메라 헤드의 토큰 단위 ResConv)은 pi3_geometry의 구조 읽기에서 가정한 것이며 측정이 아니다. 최대 메모리 6.6 GiB, IR, AUC@30은 Déjà View 자신의 측정이라 pi3_geometry에서 확인할 수 없다."
json.dump(R, open(HERE / "a3_pi3_row_check_results.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: R[k] for k in ("params",) if k in R}, ensure_ascii=False))
for n, r in rows.items(): print(n, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "parts_TFLOPs"}, r["parts_TFLOPs"])
print(R["deja_shape_ours_75.96_at_504x504_ratio_pi3_over_ours"])
