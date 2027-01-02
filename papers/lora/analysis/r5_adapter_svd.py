"""R5: 공개 LoRA 어댑터 두 개(같은 기저 Qwen2.5-0.5B-Instruct, r = 16, alpha = 32, 7개 선형 모듈 x 24층)의 dW = (alpha/r) B A 분석.

입력: data/<이름>/adapter_model.safetensors (gitignore, 게시하지 않음). 텐서만 읽고 추론·학습은 하지 않는다. 선형대수(QR, 작은 SVD)만 쓴다.
계산: dW의 특이값(B, A의 QR로 r x r 핵심 행렬만 SVD하므로 정확), 안정 순위와 상위 k 에너지 비율, 두 어댑터 사이 식 (4)의 phi를 두 가지로:
  (a) A의 오른쪽 특이벡터 기준(논문 정의, (B, A) 게이지에 의존), (b) dW의 오른쪽 특이벡터 기준(게이지 무관).
독립 무작위 부분공간의 기댓값 max(i, j)/d_in과 비교한다. 침입 차원(기저 W0의 특이벡터와의 코사인)은 W0가 필요해 계산하지 않는다.
결과: r5_adapter_svd_results.json. 실행: python3 -I r5_adapter_svd.py (torch, safetensors 필요)
"""
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open

HERE = Path(__file__).parent
DATA = HERE.parent / "data"
NAMES = ["banking77", "python"]
MODS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LAYERS = 24
KS = [1, 4, 8, 16]
DT = torch.float64


def load(name):
    cfg = json.loads((DATA / name / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    f = safe_open(str(DATA / name / "adapter_model.safetensors"), "pt")
    out = {}
    for l in range(LAYERS):
        for m in MODS:
            sub = "self_attn" if m in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            pre = f"base_model.model.model.layers.{l}.{sub}.{m}"
            A = f.get_tensor(pre + ".lora_A.weight").to(DT)
            B = f.get_tensor(pre + ".lora_B.weight").to(DT)
            out[(l, m)] = (A, B)
    return scale, out


def dw_svd(A, B, scale):
    """dW = scale * B A (d_out x d_in). 반환: 특이값 s, 왼쪽 U (d_out x r), 오른쪽 V (d_in x r)."""
    QB, RB = torch.linalg.qr(B)
    QA, RA = torch.linalg.qr(A.T)
    Uc, s, Vch = torch.linalg.svd(scale * RB @ RA.T)
    return s, QB @ Uc, QA @ Vch.T


def phi(U1, U2, i, j):
    return float((U1[:, :i].T @ U2[:, :j]).pow(2).sum() / min(i, j))


def spectrum_stats(s):
    e = s.pow(2)
    p = e / e.sum()
    ent = -(p[p > 0] * p[p > 0].log()).sum()
    return {"sigma1": float(s[0]), "sigma_r": float(s[-1]), "cond": float(s[0] / s[-1]) if s[-1] > 0 else None,
            "fro": float(e.sum().sqrt()), "stable_rank": float(e.sum() / e[0]), "effective_rank": float(ent.exp()),
            "top1_energy": float(p[0]), "top4_energy": float(p[:4].sum()), "top8_energy": float(p[:8].sum())}


def agg(vals):
    t = torch.tensor(vals, dtype=DT)
    return {"mean": float(t.mean()), "min": float(t.min()), "max": float(t.max())}


res = {"adapters": {}, "spectrum": {}, "phi": {}}
loaded, svd = {}, {}
for n in NAMES:
    scale, w = load(n)
    loaded[n] = (scale, w)
    svd[n] = {k: dw_svd(A, B, scale) for k, (A, B) in w.items()}
    res["adapters"][n] = {"scale_alpha_over_r": scale, "n_modules": len(w), "A_shape_example": list(w[(0, "q_proj")][0].shape)}

# ---- 1. dW 스펙트럼, 모듈 종류별 (24층 평균·최소·최대), 게이지 의존 B·A 노름과 대비 ----
for n in NAMES:
    scale, w = loaded[n]
    per_mod = {}
    for m in MODS:
        rows = [spectrum_stats(svd[n][(l, m)][0]) for l in range(LAYERS)]
        ab = [(float(w[(l, m)][0].norm()), float(w[(l, m)][1].norm())) for l in range(LAYERS)]
        d = {k: agg([r[k] for r in rows]) for k in rows[0]}
        d["A_fro"] = agg([a for a, _ in ab])
        d["B_fro"] = agg([b for _, b in ab])
        d["A_fro_over_B_fro"] = agg([a / b for a, b in ab])
        per_mod[m] = d
    allrows = [spectrum_stats(svd[n][k][0]) for k in svd[n]]
    res["spectrum"][n] = {"per_module_type": per_mod, "all_168": {k: agg([r[k] for r in allrows]) for k in allrows[0]},
                          "mean_normalized_sigma_profile": [float(torch.stack([svd[n][k][0] / svd[n][k][0].norm() for k in svd[n]]).mean(0)[t]) for t in range(16)]}

# ---- 2. 어댑터 사이 phi: A 기준(논문 식 4 정의, 게이지 의존) 대 dW 기준(게이지 무관) ----
def right_A(A):  # A = U S V^T 의 오른쪽 특이벡터 V (d_in x r)
    return torch.linalg.svd(A, full_matrices=False)[2].T


for m in MODS:
    d_in = loaded[NAMES[0]][1][(0, m)][0].shape[1]
    d_out = loaded[NAMES[0]][1][(0, m)][1].shape[0]
    cell = {"d_in": d_in, "d_out": d_out}
    for tag in ("A_based", "dW_right", "dW_left"):
        cell[tag] = {}
    for k in KS:
        vals = {"A_based": [], "dW_right": [], "dW_left": []}
        for l in range(LAYERS):
            VA1, VA2 = right_A(loaded[NAMES[0]][1][(l, m)][0]), right_A(loaded[NAMES[1]][1][(l, m)][0])
            _, U1, V1 = svd[NAMES[0]][(l, m)]
            _, U2, V2 = svd[NAMES[1]][(l, m)]
            vals["A_based"].append(phi(VA1, VA2, k, k))
            vals["dW_right"].append(phi(V1, V2, k, k))
            vals["dW_left"].append(phi(U1, U2, k, k))
        for tag in vals:
            cell[tag][f"phi_{k}_{k}"] = agg(vals[tag])
    cell["random_baseline_right"] = {f"phi_{k}_{k}": k / d_in for k in KS}
    cell["random_baseline_left"] = {f"phi_{k}_{k}": k / d_out for k in KS}
    res["phi"][m] = cell
# 같은 층·모듈 대신 다른 층의 A끼리(귀무 대조): 층 l의 어댑터 1과 층 (l+1)의 어댑터 2, 같은 모듈 종류
ctrl = {}
for m in MODS:
    vals = {k: [] for k in KS}
    for l in range(LAYERS - 1):
        if loaded[NAMES[0]][1][(l, m)][0].shape != loaded[NAMES[1]][1][(l + 1, m)][0].shape:
            continue
        VA1, VA2 = right_A(loaded[NAMES[0]][1][(l, m)][0]), right_A(loaded[NAMES[1]][1][(l + 1, m)][0])
        for k in KS:
            vals[k].append(phi(VA1, VA2, k, k))
    ctrl[m] = {f"phi_{k}_{k}": agg(v) for k, v in vals.items()}
res["phi_control_A_based_adjacent_layer_pairs"] = ctrl
# 같은 어댑터의 A와 dW 오른쪽 특이 부분공간 (게이지 정도): phi_{1,1}(A 기준, dW 기준)
gauge = {}
for n in NAMES:
    g = {}
    for m in MODS:
        v1, vfull = [], []
        for l in range(LAYERS):
            VA = right_A(loaded[n][1][(l, m)][0])
            V = svd[n][(l, m)][2]
            v1.append(phi(VA, V, 1, 1))
            vfull.append(phi(VA, V, 16, 16))
        g[m] = {"phi_1_1": agg(v1), "phi_16_16": agg(vfull)}
    gauge[n] = g
res["A_vs_dW_right_same_adapter"] = gauge
# 같은 위치의 A 행끼리 코사인(같은 초기화 시드를 썼다면 행 단위로 정렬된 채 높게 남는다), 무작위 기대는 약 sqrt(2/(pi d_in))
rowcos = {}
for m in MODS:
    vals, null = [], []
    for l in range(LAYERS):
        A1, A2 = loaded[NAMES[0]][1][(l, m)][0], loaded[NAMES[1]][1][(l, m)][0]
        vals.append(float(torch.nn.functional.cosine_similarity(A1, A2, dim=1).mean()))
        B2 = loaded[NAMES[1]][1][(l, m)][0]
        null.append(float(torch.nn.functional.cosine_similarity(A1, B2.roll(1, 0), dim=1).abs().mean()))
    rowcos[m] = {"same_row_cos_mean": agg(vals), "shifted_row_abs_cos_mean": agg(null)}
res["A_row_aligned_cosine_between_adapters"] = rowcos
(HERE / "r5_adapter_svd_results.json").write_text(json.dumps(res, indent=1))

# ---- 요약 출력 ----
for m in MODS:
    print(m, "row cos same %.3f shifted|abs| %.4f" % (rowcos[m]["same_row_cos_mean"]["mean"], rowcos[m]["shifted_row_abs_cos_mean"]["mean"]))
for n in NAMES:
    a = res["spectrum"][n]["all_168"]
    print(n, "scale", loaded[n][0], "stable_rank %.2f eff_rank %.2f top1 %.3f top4 %.3f cond %.1f" % (a["stable_rank"]["mean"], a["effective_rank"]["mean"], a["top1_energy"]["mean"], a["top4_energy"]["mean"], a["cond"]["mean"]))
    print(" profile", [round(x, 3) for x in res["spectrum"][n]["mean_normalized_sigma_profile"]])
for m in MODS:
    c = res["phi"][m]
    print(m, "d_in", c["d_in"], "A11 %.4f dWr11 %.4f dWl11 %.4f base %.5f | A16 %.4f dWr16 %.4f dWl16 %.4f base %.5f" % (
        c["A_based"]["phi_1_1"]["mean"], c["dW_right"]["phi_1_1"]["mean"], c["dW_left"]["phi_1_1"]["mean"], c["random_baseline_right"]["phi_1_1"],
        c["A_based"]["phi_16_16"]["mean"], c["dW_right"]["phi_16_16"]["mean"], c["dW_left"]["phi_16_16"]["mean"], c["random_baseline_right"]["phi_16_16"]))
    print("   control A11 %.4f A16 %.4f" % (ctrl[m]["phi_1_1"]["mean"], ctrl[m]["phi_16_16"]["mean"]))
