"""후속 R2(장치 통신 모형 확장)와 R3(허브 구성 손실 곡면)의 닫힌 식·정확한 동적 계획 계산. 학습, 표본 추출, 모델 추론 없음.
실행: python followup_r2_r3.py (CPU, 수 초). 결과는 followup_r2_r3_results.json."""
import json
import math
from pathlib import Path

import minimal_impl as mi

here = Path(__file__).parent
R = {}

# ---- R2-a. 균등 무작위 배정에서 장치 수 D = 4, 8, 16으로 확장 ---------------------------------------------
configs = {
    "m=1 (16,2)": (16, 2),
    "m=2 (32,4)": (32, 4),
    "m=4 (64,8)": (64, 8),
    "m=8 (128,16)": (128, 16),
    "16B (64,6)": (64, 6),
    "145B (128,12)": (128, 12),
    "V2 (160,6)": (160, 6),
}
R["R2a_uniform"] = {
    name: {str(D): round(mi.expected_devices_touched(n, k, D), 4) for D in (4, 8, 16)} for name, (n, k) in configs.items()
}

# ---- R2-b. 장치 제한 라우팅: 닿는 장치 수, 유지 비율, 제한이 선택을 안 바꿀 확률 ----------------------------------
lim = {}
for name, (n, k, D) in {
    "16B (64,6) D=8": (64, 6, 8),
    "m=4 (64,8) D=8": (64, 8, 8),
    "V2 (160,6) D=8": (160, 6, 8),
    "145B (128,12) D=4": (128, 12, 4),
}.items():
    lim[name] = {}
    for M in range(1, D + 1):
        r = mi.device_limited_touched(n, k, D, M)
        lim[name][str(M)] = {key: round(v, 5) for key, v in r.items()}
R["R2b_device_limited"] = lim

# ---- R2-c. 비균등 배정: 부분집합 확률이 prod w_i에 비례하는 모형(조건부 푸아송) ------------------------------------
def two_level(n, k, n_hot, rho):
    w = [rho] * n_hot + [1.0] * (n - n_hot)
    pi = mi.conditional_poisson_inclusion(w, k)
    f = [x * n / k for x in pi]  # 전문가 단위 부하 f_i (평균 1)
    return w, f


non = {}
for name, (n, k, D) in {"16B (64,6) D=8": (64, 6, 8), "V2 (160,6) D=8": (160, 6, 8), "m=4 (64,8) D=8": (64, 8, 8)}.items():
    per = n // D
    n_hot = n // 8  # 전문가의 1/8이 인기 전문가
    rows = []
    for rho in (1.0, 2.0, 4.0, 8.0):
        w, f = two_level(n, k, n_hot, rho)
        conc = [i // per for i in range(n)]  # 인기 전문가가 장치 0부터 연속으로 몰림(n_hot = per이면 한 장치)
        spread = [i % D for i in range(n)]  # 인기 전문가(앞쪽 n_hot개)가 장치마다 고르게 퍼짐
        row = {
            "rho": rho,
            "f_max_over_mean": round(max(f), 4),
            "touched_concentrated": round(mi.expected_devices_touched_weighted(w, k, conc), 4),
            "touched_spread": round(mi.expected_devices_touched_weighted(w, k, spread), 4),
            "touched_uniform_reference": round(mi.expected_devices_touched(n, k, D), 4),
        }
        # 장치별 도착 확률 P(장치가 닿음)의 최대/평균 (장치 단위 부하 불균형의 한 지표)
        ek = mi.elementary_symmetric(w, k)[k]
        for label, dv in (("concentrated", conc), ("spread", spread)):
            ps = []
            for d in range(D):
                outside = [x for x, dd in zip(w, dv) if dd != d]
                ps.append(1.0 - mi.elementary_symmetric(outside, k)[k] / ek)
            row[f"device_hit_max_over_mean_{label}"] = round(max(ps) / (sum(ps) / D), 4)
        rows.append(row)
    non[name] = {"n_hot": n_hot, "rows": rows}
R["R2c_nonuniform"] = non

# ---- R3. 허브 구성 주변의 손실 곡면 ----------------------------------------------------------------------------
hub = {}
for name, (n, k) in {"(4,2)": (4, 2), "16B (64,6)": (64, 6), "2B (63,7)": (63, 7), "V2 (160,6)": (160, 6), "145B (128,12)": (128, 12)}.items():
    seq = {str(h): round(mi.hub_config_loss(n, k, h, 0.0), 5) for h in range(0, k)}
    h = k - 1
    g = mi.hub_bias_grads(n, k, h, 0.001)
    hub[name] = {
        "L_vs_hub_count_eps0": seq,
        "f_hub": round(g["f_hub"], 4),
        "f_non": round(g["f_non"], 5),
        "swap_threshold_eps_equals_1_over_Nprime": round(1 / n, 6),
        "token_swap_cost_times_T_over_alpha_at_eps_half_uniform": round(
            (n / k) * (((1 - h * 0.5 / n) / (n - h)) - 0.5 / n), 6
        ),
        "escape_steps_g0=3_G=8": round(mi.hub_escape_steps(n, k, h, 3.0, 8.0), 1),
        "escape_steps_g0=3_G=12": round(mi.hub_escape_steps(n, k, h, 3.0, 12.0), 1),
        "escape_steps_g0=3_G=16": round(mi.hub_escape_steps(n, k, h, 3.0, 16.0), 1),
        "hub_bias_grad_at_eps_0.001": g["hub"],
    }
R["R3_hub_surface"] = hub
# eps에 대한 손실 기울기 부호: dL/d eps = N'/K' h (1 - (K' - h)/(N' - h)) > 0 (허브 확률 질량을 늘리면 손실이 오름)
R["R3_dL_deps_sign_16B_h5"] = (64 / 6) * 5 * (1 - 1 / 59)

(here / "followup_r2_r3_results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1))
print(json.dumps(R, ensure_ascii=False, indent=1)[:6000])
