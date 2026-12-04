"""SAM 2 구조 산술: 파라미터 수, 곱셈-덧셈(MAC) 근사식, 메모리 크기. 표준 라이브러리만 쓴다.

실행: python3 analysis/arch_cost.py   -> analysis/arch_cost_results.json
입력은 공식 저장소(facebookresearch/sam2 커밋 2b90b9f5ceec)의 SAM 2.1 설정 yaml 과 hieradet.py 구조를 손으로 옮긴 것이다.
코드를 import 하거나 실행하지 않았다. 식에 넣지 않은 것: LayerNorm, 소프트맥스, RoPE, 보간, 활성함수, 마스크 디코더의 작은 항(근사식으로만).
"""
import json
import math
from pathlib import Path

OUT = Path(__file__).with_name("arch_cost_results.json")
R = {}

# ---- Hiera 설정 (sam2/configs/sam2.1/*.yaml + hieradet.py 기본값)
CFG = {
    "T": dict(d0=96, h0=1, stages=(1, 2, 7, 2), glob=(5, 7, 9), win=(8, 4, 14, 7), pos_bk=7),
    "S": dict(d0=96, h0=1, stages=(1, 2, 11, 2), glob=(7, 10, 13), win=(8, 4, 14, 7), pos_bk=7),
    "B+": dict(d0=112, h0=2, stages=(2, 3, 16, 3), glob=(12, 16, 20), win=(8, 4, 14, 7), pos_bk=14),  # B+ 는 pos_bk 기본값 14
    "L": dict(d0=144, h0=2, stages=(2, 6, 36, 4), glob=(23, 33, 43), win=(8, 4, 16, 8), pos_bk=7),
}
README_PARAMS_M = {"T": 38.9, "S": 46.0, "B+": 80.8, "L": 224.4}  # README 표 (SAM 2.1, 7월 SAM 2 와 같음)
README_FPS_21 = {"T": 91.2, "S": 84.8, "B+": 64.1, "L": 39.5}      # SAM 2.1, A100, 전체 컴파일(README)
README_FPS_20 = {"T": 91.5, "S": 85.6, "B+": 64.8, "L": 39.7}      # SAM 2 (7월)
PAPER_FPS_VIDEO = {"B+": 43.8, "L": 30.2}                          # 논문 §7 (VOS, A100, batch 1)
PAPER_FPS_IMAGE = {"B+": 130.1, "L": 61.4}                         # 논문 표 15
D = 256  # 메모리 어텐션, 마스크 디코더의 폭


def hiera_blocks(c):
    stages = c["stages"]
    depth = sum(stages)
    ends = [sum(stages[:i]) - 1 for i in range(1, len(stages) + 1)]
    qpool = [e + 1 for e in ends[:-1]][:3]
    blocks, dim, heads, cur = [], c["d0"], c["h0"], 1
    for i in range(depth):
        dim_out = dim
        win = c["win"][cur - 1]
        if i in c["glob"]:
            win = 0
        if i - 1 in ends:
            dim_out = dim * 2
            heads *= 2
            cur += 1
        blocks.append(dict(i=i, dim=dim, dim_out=dim_out, win=win, qpool=i in qpool))
        dim = dim_out
    return blocks


def hiera_params(c):
    d0 = c["d0"]
    p = 3 * d0 * 49 + d0                      # patch embed conv 7x7
    p += d0 * c["pos_bk"] ** 2 + d0 * 8 * 8    # pos_embed, pos_embed_window (window_spec[0]=8)
    for b in hiera_blocks(c):
        di, do = b["dim"], b["dim_out"]
        p += 2 * di                            # norm1
        p += di * 3 * do + 3 * do              # qkv
        p += do * do + do                      # proj
        p += 2 * do                            # norm2
        p += do * 4 * do + 4 * do + 4 * do * do + do  # mlp
        if di != do:
            p += di * do + do                  # shortcut proj
    return p


def neck_params(c):
    d0 = c["d0"]
    return sum(ch * D + D for ch in (8 * d0, 4 * d0, 2 * d0, d0))


def hiera_macs(c, r):
    """이미지 인코더(Hiera 트렁크 + FPN 목) MAC. 입력 r x r."""
    d0 = c["d0"]
    H = r // 4
    macs = H * H * 3 * d0 * 49
    for b in hiera_blocks(c):
        di, do, w = b["dim"], b["dim_out"], b["win"]
        if w > 0:
            Hp = math.ceil(H / w) * w
            n_in, n_win, keys = Hp * Hp, (Hp // w) ** 2, w * w
        else:
            n_in, n_win, keys = H * H, 1, H * H
        macs += n_in * di * 3 * do                          # qkv
        nq = n_in // 4 if b["qpool"] else n_in               # q 풀링
        macs += 2 * nq * keys * do                           # QK^T + AV
        macs += nq * do * do                                 # proj
        if di != do:
            macs += H * H * di * do                          # shortcut proj
        if b["qpool"]:
            H = H // 2
        macs += H * H * (do * 4 * do) * 2                    # mlp
    # FPN 목: 1x1 conv, 스테이지 1..4 해상도 r/4, r/8, r/16, r/32
    for s, (ch, div) in enumerate(zip((d0, 2 * d0, 4 * d0, 8 * d0), (4, 8, 16, 32))):
        macs += (r // div) ** 2 * ch * D
    return macs


def memattn_params(layers=4, dff=2048, kv=64):
    per = 4 * (D * D + D) + (2 * (D * D + D) + 2 * (kv * D + D)) + (D * dff + dff + dff * D + D) + 3 * 2 * D
    return layers * per + 2 * D


def memattn_macs(r, n_frames, layers=4, n_ptr=64, kv=64, dff=2048, sa_layers=None):
    """메모리 어텐션 MAC (객체 1개, 프레임 1장). n_frames = 메모리에 들어가는 공간 특징 프레임 수(조건 + 최근)."""
    N = (r // 16) ** 2
    M = n_frames * N + n_ptr
    sa = layers if sa_layers is None else sa_layers
    per_self = 4 * N * D * D + 2 * N * N * D
    per_cross = 2 * N * D * D + M * kv * D * 2 + 2 * N * M * D
    per_ffn = 2 * N * D * dff
    return sa * per_self + layers * (per_cross + per_ffn)


def decoder_macs(r):
    """SAM 형 마스크 디코더 근사(토큰 약 9개, 2층 양방향 트랜스포머, 내부 폭 128, 업샘플). 작은 항이다."""
    N = (r // 16) ** 2
    layer = N * D * 128 * 4 + 2 * 9 * N * 128 * 2
    final = N * D * 128 * 2
    up = N * D * 64 * 4 + 4 * N * 64 * 32 * 4
    return 2 * layer + final + up


def memenc_macs(r):
    """메모리 인코더 근사: 마스크 다운샘플러 4단 + 1x1, 2개의 CX 블록(dwconv7 + 폭 4배 MLP), 출력 투영."""
    N = (r // 16) ** 2
    n512, n256, n128 = (r // 2) ** 2, (r // 4) ** 2, (r // 8) ** 2
    down = n512 * 4 * 9 + n256 * 16 * 4 * 9 + n128 * 64 * 16 * 9 + N * 256 * 64 * 9 + N * 256 * 256
    fuse = 2 * (N * D * 49 + 2 * N * D * 1024)
    return down + fuse + N * D * 64


# ---------------------------------------------------------------- 1. 파라미터
R["params"] = {}
rest = {}
for k, c in CFG.items():
    tr, nk = hiera_params(c), neck_params(c)
    R["params"][k] = {"trunk_M": round(tr / 1e6, 3), "neck_M": round(nk / 1e6, 3),
                      "readme_total_M": README_PARAMS_M[k],
                      "rest_M (=total-trunk-neck)": round(README_PARAMS_M[k] - (tr + nk) / 1e6, 3)}
    rest[k] = README_PARAMS_M[k] - (tr + nk) / 1e6
R["params_rest_spread_M"] = round(max(rest.values()) - min(rest.values()), 3)
R["params_note"] = ("트렁크+목을 닫힌 식으로 구하고 README 총량에서 빼면 나머지(메모리 어텐션, 메모리 인코더, 디코더, 프롬프트 인코더, "
                    "임베딩)가 크기와 무관하게 같아야 한다. 네 크기에서 퍼짐이 README 반올림(0.05M) 안이면 트렁크 식이 맞다.")
R["params_rest_closed_form_M"] = {
    "memory_attention (4 layers, kv 64)": round(memattn_params() / 1e6, 3),
    "approx rest total (README B+ - trunk - neck)": round(rest["B+"], 3)}

# ---------------------------------------------------------------- 2. 이미지 인코더 MAC
R["encoder_GMACs"] = {}
for k, c in CFG.items():
    R["encoder_GMACs"][k] = {str(r): round(hiera_macs(c, r) / 1e9, 1) for r in (512, 768, 1024)}
R["encoder_ratio_L_over_B+_1024"] = round(hiera_macs(CFG["L"], 1024) / hiera_macs(CFG["B+"], 1024), 3)
R["encoder_ratio_B+_over_L_fps_paper_image"] = round(PAPER_FPS_IMAGE["B+"] / PAPER_FPS_IMAGE["L"], 3)

# ---------------------------------------------------------------- 3. 한 프레임 총 MAC (객체 1개), 기본 설정
def frame_macs(k, r, n_mem_frames, objs=1, layers=4):
    enc = hiera_macs(CFG[k], r)
    per_obj = memattn_macs(r, n_mem_frames, layers=layers) + decoder_macs(r) + memenc_macs(r)
    return enc + objs * per_obj, enc, per_obj


R["frame_GMACs_1024_K7"] = {}
for k in CFG:
    tot, enc, per = frame_macs(k, 1024, 7)
    R["frame_GMACs_1024_K7"][k] = {"encoder": round(enc / 1e9, 1), "per_object (mem-attn+dec+mem-enc)": round(per / 1e9, 1),
                                    "total_1obj": round(tot / 1e9, 1),
                                    "mem_attn_cross_share_of_total_pct": round(100 * (4 * 2 * 4096 * (7 * 4096 + 64) * D) / tot, 1)}
base = frame_macs("B+", 1024, 7)[0]
R["relative_cost_vs_B+"] = {k: round(frame_macs(k, 1024, 7)[0] / base, 3) for k in CFG}
R["relative_fps_readme_vs_B+ (SAM2.1)"] = {k: round(README_FPS_21[k] / README_FPS_21["B+"], 3) for k in CFG}
R["predicted_fps_ratio_vs_B+ (=1/cost)"] = {k: round(base / frame_macs(k, 1024, 7)[0], 3) for k in CFG}
R["fps_model_note"] = ("FPS 가 MAC 에 반비례한다고 가정한 예측과 README 의 측정 비. 불일치는 커널 효율, 컴파일, 메모리 전송, 제외한 항 때문이며 "
                       "정확한 FPS 예측이 아니라 순서와 대략적 비율만 본다.")

# ---------------------------------------------------------------- 4. 표 9 속도(상대 처리량)와 비용 모델 비교
def total_512(res=512, nmem=6, kv=64, layers=4, sa=None, enc="B+"):
    e = hiera_macs(CFG[enc], res)
    m = memattn_macs(res, nmem + 1, layers=layers, kv=kv, sa_layers=sa) + decoder_macs(res) + memenc_macs(res)
    return e + m


b0 = total_512()
tab9 = {
    "9a res 768 (논문 0.43x)": round(b0 / total_512(res=768), 3),
    "9a res 1024 (논문 0.22x)": round(b0 / total_512(res=1024), 3),
    "9c #mem 4 (논문 1.01x)": round(b0 / total_512(nmem=4), 3),
    "9c #mem 8 (논문 0.93x)": round(b0 / total_512(nmem=8), 3),
    "9d mem chan 256 (논문 0.92x)": round(b0 / total_512(kv=256), 3),
    "9e (2,2) (논문 1.13x)": round(b0 / total_512(layers=2), 3),
    "9e (3,2) (논문 1.08x)": round(b0 / total_512(layers=2, sa=3), 3),
    "9f S (논문 1.33x)": round(b0 / total_512(enc="S"), 3),
    "9f L (논문 0.60x)": round(b0 / total_512(enc="L"), 3),
}
R["table9_speed_model"] = tab9
R["table9_note"] = ("(2,2) 와 (3,2) 는 (자기어텐션 층 수, 교차어텐션 층 수)로 해석했다. 논문 정의가 없어 해석이다. 메모리 수 4 와 8 은 "
                    "공간 메모리 프레임 수 = N+1(조건 프레임 포함)로 가정했다.")

# ---------------------------------------------------------------- 5. 해상도와 메모리 프레임에 따른 메모리 어텐션 MAC (근사식)
R["memattn_GMACs"] = {}
for r in (512, 768, 1024):
    R["memattn_GMACs"][str(r)] = {f"K={K}": round(memattn_macs(r, K) / 1e9, 1) for K in (1, 3, 7, 11, 15)}
N1024 = 4096
R["memattn_closed_form"] = {
    "식": "층당 (자기 4 N d^2 + 2 N^2 d) + (교차 2 N d^2 + 2 M kv d + 2 N M d) + (FFN 2 N d d_ff), N=(r/16)^2, M=K N+P, d=256, kv=64, d_ff=2048, 4층",
    "교차어텐션 지배항 8 N^2 K d (4층)": "N 과 K 에 대해 N^2 K = r^4 K / 16^4, 즉 해상도의 4제곱, 메모리 프레임 수에 선형",
    "r=1024, K=7: cross QK+AV GMACs": round(4 * 2 * N1024 * 7 * N1024 * D / 1e9, 1),
    "r=1024, K=7: 메모리 어텐션 전체 GMACs": round(memattn_macs(1024, 7) / 1e9, 1),
    "r=1024: 이미지 인코더 B+ GMACs": round(hiera_macs(CFG["B+"], 1024) / 1e9, 1),
}
R["memattn_vs_encoder_ratio_1024_K7_B+"] = round(memattn_macs(1024, 7) / hiera_macs(CFG["B+"], 1024), 2)
R["memattn_vs_encoder_ratio_512_K7_B+"] = round(memattn_macs(512, 7) / hiera_macs(CFG["B+"], 512), 2)

# 다중 객체 비용: 인코더는 공유, 나머지는 객체별(논문 §D.1, README 12/11 릴리스 노트)
R["multi_object_GMACs_1024_B+_K7"] = {}
for n in (1, 3, 5, 10):
    tot, enc, per = frame_macs("B+", 1024, 7, objs=n)
    R["multi_object_GMACs_1024_B+_K7"][str(n)] = {"total": round(tot / 1e9, 1), "x_of_1obj": round(tot / frame_macs("B+", 1024, 7)[0], 2)}
R["multi_object_note"] = "객체 수에 거의 선형으로 늘어난다(인코더만 공유). 실시간 FPS 는 단일 객체 기준(논문 §7, batch 1)."

# ---------------------------------------------------------------- 6. 메모리 크기
tok = (1024 // 16) ** 2
bf16 = 2
R["memory_bytes"] = {
    "공간 메모리 1프레임 1객체 (4096 토큰 x 64 ch, bfloat16)": tok * 64 * bf16,
    "공간 메모리 1프레임 1객체 MiB": round(tok * 64 * bf16 / 2 ** 20, 3),
    "메모리 어텐션 입력 토큰 수 (K=7, 포인터 64)": 7 * tok + 64,
    "비디오 입력 텐서 1프레임 (3x1024x1024 float32, 코드 init_state)": 3 * 1024 * 1024 * 4,
    "비디오 입력 텐서 1프레임 MiB": round(3 * 1024 * 1024 * 4 / 2 ** 20, 2),
    "1분 30fps 영상 입력 텐서 GiB (코드가 전부 올림, offload_video_to_cpu 로 CPU 에 둘 수 있음)": round(1800 * 3 * 1024 * 1024 * 4 / 2 ** 30, 1),
    "1분 영상, 프레임마다 공간 메모리를 계속 쌓을 때 객체 1개 GiB (inference_state 에 전부 보관)": round(1800 * tok * 64 * bf16 / 2 ** 30, 2),
}
R["memory_note"] = ("공식 코드는 추론 상태(inference_state)의 non_cond_frame_outputs 에 프레임별 메모리를 계속 보관한다. 어텐션에는 직전 6프레임만 쓰지만 "
                    "저장은 비우지 않는 것으로 읽힌다(`04` 에서 코드 위치). 이 값은 코드 정적 독해의 산술이고 실행으로 확인하지 않았다.")

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=2), encoding="utf-8")
print("wrote", OUT)
