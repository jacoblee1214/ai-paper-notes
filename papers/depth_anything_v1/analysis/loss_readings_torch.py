"""R3: 식 9(특징 정렬)와 식 5–8(CutMix 영역 정렬)의 두 읽기를 PyTorch로 구현하고 고정 텐서에서 손실과 기울기 크기를 비교한다.
학습이 아니라 손실과 autograd 기울기를 한 번씩 계산하는 단위 검사이다(CPU, 소형 텐서, 시드 고정).
실행: tools/memguard.sh 1024 (venv python) loss_readings_torch.py -> loss_readings_torch_results.json"""
import json, math, os
import torch

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
HERE = os.path.dirname(os.path.abspath(__file__))
out = {}

# ---------------------------------------------------------------- 식 9
g = torch.Generator().manual_seed(0)
N, D, ALPHA = 4096, 64, 0.85
fp = torch.randn(N, D, generator=g)                                       # 고정(교사) 특징
ns = torch.where(torch.rand(N, generator=g) < 0.5, 0.25, 1.6)[:, None]     # 절반은 정렬된 화소, 절반은 어긋난 화소
f = (fp + ns * torch.randn(N, D, generator=g)).requires_grad_(True)       # 학생 특징

def eq9(f, fp, reading, alpha=ALPHA):
    c = torch.nn.functional.cosine_similarity(f, fp, dim=1)
    if reading == "no_margin":
        return (1 - c).mean()
    active = (c < alpha).to(c.dtype)                                      # 여백 이상 화소는 손실에서 제외
    s = ((1 - c) * active).sum()
    return s / N if reading == "div_HW" else s / active.sum()

def grad_stats(reading):
    f.grad = None
    L = eq9(f, fp, reading)
    L.backward()
    gn = f.grad.norm().item()
    return L.item(), gn

r9 = {k: dict(zip(("loss", "grad_norm"), map(lambda x: round(x, 6), grad_stats(k)))) for k in ("no_margin", "div_HW", "div_active")}
c = torch.nn.functional.cosine_similarity(f, fp, dim=1)
n_act = int((c < ALPHA).sum())
# 검사 1: 나누는 수만 다르므로 div_active 기울기 = (N / n_active) x div_HW 기울기
f.grad = None; eq9(f, fp, "div_HW").backward(); g_hw = f.grad.clone()
f.grad = None; eq9(f, fp, "div_active").backward(); g_ac = f.grad.clone()
r9["n_active"] = n_act
r9["grad_ratio_active_over_HW"] = round(g_ac.norm().item() / g_hw.norm().item(), 4)
r9["N_over_n_active"] = round(N / n_act, 4)
r9["test_grad_proportional"] = bool(torch.allclose(g_ac, g_hw * (N / n_act), atol=1e-12))
# 검사 2: 여백 이상 화소의 기울기는 0, 나머지 화소는 같은 기울기(HW 읽기와 여백 없음의 차이는 제외된 화소 몫만)
f.grad = None; eq9(f, fp, "no_margin").backward(); g_nm = f.grad.clone()
excl = c.detach() >= ALPHA
r9["test_excluded_pixels_zero_grad"] = bool(g_hw[excl].abs().max().item() == 0.0)
r9["test_active_pixels_same_grad_as_no_margin"] = bool(torch.allclose(g_hw[~excl], g_nm[~excl], atol=1e-14))
r9["grad_norm_ratio_div_HW_over_no_margin"] = round(g_hw.norm().item() / g_nm.norm().item(), 4)
r9["grad_norm_share_removed_by_margin_pct"] = round(100 * (1 - (g_hw.norm() ** 2 / g_nm.norm() ** 2).item()), 2)
out["eq9"] = r9

# ---------------------------------------------------------------- 식 1–3, 5–8
H = W = 32
yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float64), torch.arange(W, dtype=torch.float64), indexing="ij")
gt = 1.0 + 0.5 * torch.sin(xx / 5.0) + 0.3 * torch.cos(yy / 7.0)
pred0 = 3.7 * gt + 2.0                                                    # 정답과 아핀 관계(정확한 예측)

def align(d, t=None, s=None):
    t = d.median() if t is None else t
    s = (d - t).abs().mean() if s is None else s
    return (d - t) / s

def rho_full(p, q):  # 식 1: (1/HW) sum |align(p) - align(q)|
    return (align(p) - align(q)).abs().mean()

res = {}
for frac in (0.1, 0.25, 0.5, 0.75):
    h = int(round(H * math.sqrt(frac)))
    M = torch.zeros(H, W, dtype=torch.float64); M[:h, :h] = 1
    p = M.mean().item()
    idx = M.bool()
    out_noise = torch.where(idx, torch.zeros_like(gt), 5.0 * torch.sin(xx * 1.7 + yy))   # 마스크 밖은 임의 값(영역 정렬이면 무관)
    pred = (pred0 + out_noise).clone().requires_grad_(True)
    # 읽기 A(문자 그대로): 마스크로 가린 전체 지도에 식 3 적용
    LA = rho_full(pred * M, gt * M)
    # 읽기 B(영역 정렬): 마스크 안 화소만으로 정렬
    LB = (align(pred[idx]) - align(gt[idx])).abs().mean()
    gA = torch.autograd.grad(LA, pred, retain_graph=True)[0]
    # 읽기 B의 기울기는 최적점(손실 0)에서 L1의 부분기울기라 부동소수점 부호에 좌우되므로 보고하지 않는다
    res[f"area={p:.2f}"] = {"loss_A_literal": round(LA.item(), 6), "loss_B_region": round(LB.item(), 12),
                            "grad_norm_A": round(gA.norm().item(), 6),
                            "median_of_masked_map_zero": bool(((pred * M).median() == 0).item()),
                            "grad_A_outside_mask_norm": round(gA[~idx].norm().item(), 6),
                            "note": "torch 중앙값은 짝수 개일 때 낮은 쪽 값을 써서 numpy 평균 중앙값과 면적 0.52 칸이 0.4418 대 0.4383으로 다름" if abs(p-0.516)<0.01 else ""}
out["eq5_7_two_readings(정답과 아핀 관계인 예측, 마스크 밖은 임의)"] = res
# 식 8 가중 합: 읽기 A의 손실은 (1/HW) 합이라 면적 비율이 한 번 더 곱해진다. 영역 평균 읽기의 가중합 1과 비교
out["eq8_effective_weight_sum"] = {f"p={p}": {"region_mean_reading": 1.0, "one_over_HW_reading": round(p * p + (1 - p) ** 2, 4)} for p in (0.1, 0.25, 0.5, 0.75)}
# 단위 검사: 마스크 없음(M=1)이면 두 읽기가 같다
Mfull = torch.ones(H, W, dtype=torch.float64)
pr = pred0.clone()
out["test_full_mask_readings_equal"] = bool(torch.allclose(rho_full(pr * Mfull, gt * Mfull), (align(pr.flatten()) - align(gt.flatten())).abs().mean()))
json.dump(out, open(os.path.join(HERE, "loss_readings_torch_results.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
