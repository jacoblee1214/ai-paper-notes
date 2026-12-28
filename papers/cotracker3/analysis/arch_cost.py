"""CoTracker3 구조의 파라미터 수를 코드 구조에서 계산하고 공개 체크포인트 파일 크기와 대조한다. 표준 라이브러리만 쓴다.

실행: python3 -I analysis/arch_cost.py   -> analysis/arch_cost_results.json
입력은 공식 코드(facebookresearch/co-tracker main 82e02e8)의 cotracker3_online.py, cotracker.py(EfficientUpdateFormer),
blocks.py(BasicEncoder)와 논문 부록 A, 표 2에서 옮긴 값이다. 모델은 만들지도 실행하지도 않는다.
체크포인트 크기는 HTTP HEAD(content-length)로만 확인했고 파일은 받지 않았다(2026-12-28).
"""
import json
from pathlib import Path

OUT = Path(__file__).with_name("arch_cost_results.json")
R = {}

D, MLPR, K, LAT = 384, 4, 64, 128
INPUT_DIM = 1110          # 1 vis + 1 conf + 4*256 상관 임베딩 + 84 위치 인코딩
CORR_IN = 49 * 49         # (2*3+1)^2 x (2*3+1)^2, 수준마다


def lin(i, o, bias=True):
    return i * o + (o if bias else 0)


def conv(i, o, k, bias=True):
    return i * o * k * k + (o if bias else 0)


attn = lin(D, D) + lin(D, 2 * D) + lin(D, D)           # to_q, to_kv, to_out (qkv_bias=True)
mlp = lin(D, MLPR * D) + lin(MLPR * D, D)
attn_block = attn + mlp                                 # LayerNorm(elementwise_affine=False)
cross_block = attn + mlp + 2 * D                        # norm_context 는 affine

enc = conv(3, 64, 7)


def resblock(i, o, stride):
    p = conv(i, o, 3) + conv(o, o, 3)
    if stride != 1:
        p += conv(i, o, 1)
    return p


enc += resblock(64, 64, 1) + resblock(64, 64, 1)
enc += resblock(64, 96, 2) + resblock(96, 96, 1)
enc += resblock(96, 128, 2) + resblock(128, 128, 1)
enc += resblock(128, 128, 2) + resblock(128, 128, 1)
enc += conv(128 * 3 + 128 // 4, 256, 3) + conv(256, 128, 1)

corr_mlp = lin(CORR_IN, 384) + lin(384, 256)
heads = lin(INPUT_DIM, D) + lin(D, 2) + lin(D, 2)       # input_transform, flow_head(2), vis_conf_head(2)
virtual = K * D
former = 3 * attn_block + 3 * attn_block + 3 * cross_block + 3 * cross_block + heads + virtual
total = enc + corr_mlp + former

# 비교: CoTracker2 (이전 분석 cotracker/analysis/arch_cost.py 의 구조 계산, 45.46M)
cot2 = 45_460_000
R["params"] = {
    "attn_block": attn_block, "cross_block": cross_block, "feature_cnn": enc, "corr_mlp": corr_mlp,
    "updateformer (3 time + 3 virt-self + 3 p2v + 3 v2p + heads + virtual)": former,
    "total": total, "total_M": round(total / 1e6, 2),
    "blocks_total": 3 + 3 + 3 + 3, "blocks_cotracker2": 6 + 6 + 6 + 6,
    "ratio_cotracker2_over_cotracker3 (paper: '2x fewer')": round(cot2 / total, 2),
    "paper_table2_size_M": {"CoTracker3": 25, "CoTracker": 45, "LocoTrack": 12, "TAPIR": 31, "BootsTAPIR": 78},
}

# 체크포인트 크기 대조: 4 B x (파라미터 + time_emb 버퍼(window_len x 1110))
actual = {"baseline_online": 101694458, "baseline_offline": 101889786, "scaled_online": 101695610, "scaled_offline": 101890938}
pred = {}
for name, w in (("online", 16), ("offline", 60)):
    pred[name] = 4 * (total + w * INPUT_DIM)
R["checkpoint_size_check"] = {
    "actual_bytes (HF facebook/cotracker3, 2026-12-28)": actual,
    "predicted_bytes_online (window 16)": pred["online"],
    "predicted_bytes_offline (window 60)": pred["offline"],
    "ratio_actual_over_predicted_online": round(actual["baseline_online"] / pred["online"], 4),
    "ratio_actual_over_predicted_offline": round(actual["baseline_offline"] / pred["offline"], 4),
    "actual offline-online (bytes)": actual["baseline_offline"] - actual["baseline_online"],
    "predicted offline-online (bytes) = 4 x 44 x 1110": 4 * 44 * INPUT_DIM,
    "scaled-baseline (bytes, online/offline)": [actual["scaled_online"] - actual["baseline_online"], actual["scaled_offline"] - actual["baseline_offline"]],
}

# 속도 주장(표 2, 부록 B): us/프레임/점
t = {"TAPIR": 293, "CoTracker": 472, "LocoTrack": 290, "CoTracker3 online": 405, "CoTracker3 offline": 209, "BootsTAPIR": 303}
R["speed_claims"] = {
    "offline vs LocoTrack: time reduction": round(1 - t["CoTracker3 offline"] / t["LocoTrack"], 3),
    "offline vs LocoTrack: throughput x": round(t["LocoTrack"] / t["CoTracker3 offline"], 2),
    "online vs LocoTrack: time ratio (>1 = slower)": round(t["CoTracker3 online"] / t["LocoTrack"], 2),
    "online vs CoTracker: time reduction": round(1 - t["CoTracker3 online"] / t["CoTracker"], 3),
    "paper claim": "27% faster than LocoTrack (본문), approximately 30% faster (부록 B)",
    "note": "27%는 offline에서만 시간 28% 감소(처리량 1.39배)로 성립. online은 LocoTrack보다 40% 느림. 논문에 GPU 종류와 배치 설정이 없다.",
}

# 학습 계산량 산술 (부록 A, 표 10)
R["training_arith"] = {
    "pretrain: iterations x GPUs x batch": 50000 * 32 * 1,
    "finetune: iterations x GPUs x batch (15k its)": 15000 * 32 * 1,
    "finetune sample passes / unique videos (15k)": round(15000 * 32 / 15000, 1),
    "finetune frames per pass online (T=64) x tracks 384": 64 * 384,
    "teacher forward passes per finetune pass": 1,
    "ratio unique videos BootsTAPIR/CoTracker3": 15_000_000 / 15_000,
    "note": "1000배는 고유 영상 수의 비. 미세조정 샘플 통과 수는 CoTracker3가 48만이고 BootsTAPIR의 값은 이 논문에 없어 학습 계산량 비교는 불가능.",
}
OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False))
print(json.dumps(R, indent=1, ensure_ascii=False))
