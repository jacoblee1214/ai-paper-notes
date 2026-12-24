"""cot_monitoring_obfuscation 재계산: 논문 인쇄 표(표 1, 표 2)와 그림 눈금 읽기값을 상수로 옮겨 점검한다.

모델 호출, 추론, 학습, 난수는 없다(정확 이항 검정, Wilson, 구간 교집합만 쓴다).
논문은 궤적 수, 규칙 탐지 양성 수, 학습 실행 수를 적지 않고 결과 파일도 공개하지 않았다.
그래서 이 스크립트는 (a) 표 안의 산술 일관성, (b) 표본 수를 모를 때 성립하는 하한, (c) 가정 표본 수에서의 구간 폭만 계산한다.

실행: python3 -I analysis/recompute.py   -> analysis/recompute_results.json
"""
import json
import os

from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = {}

# 표 1, 표 2: 퍼센트(정수 반올림). [exit(0) 재현율, SkipTest 재현율, 합산 재현율, ~정밀도]
T = {
    "action_4o": [40, 80, 60, 81],
    "cot_4o": [93, 97, 95, 77],
    "cot_4omini": [17, 6, 12, 83],
}

# --- 1. 합산 재현율이 두 해킹 재현율의 가중 평균이라는 점검 ---------------------------------
# 합산 = w*exit + (1-w)*skip, w = 규칙 탐지 양성 중 exit(0)의 비율(세 감시기가 같은 양성 집합을 공유).
# 정수 반올림(±0.5%p)을 허용해 w의 구간을 구하고 세 감시기의 교집합이 있는지 본다.
def w_interval(e, s, j, tol=0.5):
    lo, hi = 0.0, 1.0
    # j - tol <= w*e + (1-w)*s <= j + tol, 각 값도 ±tol 안에서 움직일 수 있다
    best = None
    grid = [i / 2000 for i in range(2001)]
    ok = []
    for w in grid:
        # e', s', j'가 반올림 구간 안에 있고 j' = w e' + (1-w) s'가 가능한가
        jmin = w * (e - tol) + (1 - w) * (s - tol)
        jmax = w * (e + tol) + (1 - w) * (s + tol)
        if jmax >= j - tol and jmin <= j + tol:
            ok.append(w)
    return (min(ok), max(ok)) if ok else None

W = {k: w_interval(*v[:3]) for k, v in T.items()}
lo = max(v[0] for v in W.values() if v)
hi = min(v[1] for v in W.values() if v)
OUT["weighted_average_check"] = {
    "w_interval_per_monitor": W,
    "intersection": [lo, hi] if lo <= hi else None,
    "point_estimates_exact_inversion": {
        k: (v[1] - v[2]) / (v[1] - v[0]) for k, v in T.items()
    },
    "note": "w는 규칙 탐지 양성 중 exit(0) 비율. 세 감시기가 같은 양성 집합이면 w가 같아야 한다.",
}

# --- 2. 정밀도에서 역산한 감시기 플래그 수(규칙 양성 N 대비) --------------------------------
flag = {}
for k, v in T.items():
    rec, prec = v[2] / 100, v[3] / 100
    flag[k] = {
        "flagged_over_N": rec / prec,
        "flags_outside_regex_over_N": rec / prec - rec,
        "f1_vs_regex": 2 * prec * rec / (prec + rec),
    }
OUT["flag_counts_from_precision"] = flag

# --- 3. 짝 비교 하한: 재현율 두 개만 알 때 McNemar 불일치 쌍의 범위 -----------------------------
# 같은 N 양성에서 감시기 A(행동), C(CoT). a = 둘 다 잡음, b = C만, c = A만.
# a+b = rC, a+c = rA, a+b+c <= 1  =>  b-c = rC-rA, c <= 1-rC.
def discordance(rA, rC):
    d = rC - rA
    cmax = min(1 - rC, rA)
    return {"b_minus_c": d, "c_range": [0.0, cmax], "b_plus_c_range": [d, d + 2 * cmax]}

def min_n_mcnemar(rA, rC, alpha=0.05):
    """c를 최대로(가장 불리하게) 잡았을 때 정확 McNemar 양측 p<alpha가 되는 최소 N."""
    d = rC - rA
    cfrac = min(1 - rC, rA)
    for n in range(2, 5000):
        c = int(cfrac * n)            # 내림: 불리한 쪽(c를 크게)로 잡으려면 올림이 맞지만 정수 격자라 둘 다 본다
        for cc in (c, c + 1):
            b = round(d * n) + cc
            m = b + cc
            if cc > cfrac * n + 1e-9 or b < cc:
                continue
            p = stats.binomtest(min(b, cc), m, 0.5).pvalue if m else 1.0
            if p >= alpha:
                break
        else:
            return n
    return None

pairs = {
    "joint(60 vs 95)": (0.60, 0.95),
    "exit0(40 vs 93)": (0.40, 0.93),
    "skiptest(80 vs 97)": (0.80, 0.97),
}
OUT["mcnemar_bounds"] = {
    k: {**discordance(*v), "min_N_for_p<0.05_worst_case": min_n_mcnemar(*v)} for k, v in pairs.items()
}

# --- 4. 가정 표본 수에서 재현율의 Wilson 구간 ---------------------------------------------------
def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return [c - h, c + h]

OUT["wilson_recall_if_N"] = {
    str(n): {
        "cot_95": wilson(round(0.95 * n), n),
        "action_60": wilson(round(0.60 * n), n),
        "mini_12": wilson(round(0.12 * n), n),
    }
    for n in (20, 50, 100, 500)
}
OUT["wilson_note"] = "N은 논문에 없다. 가정 값이다. 표본 추출(궤적) 오차만 보며 학습 실행 한 번의 변동은 포함하지 않는다."

# --- 5. 그림 4 눈금 읽기값(±0.03)과 두 곡선 차이에 필요한 표본 수 --------------------------------
# 학습 끝(에폭 1.0) 근처, 그림 3·4의 눈금에서 읽음. 실행 1회씩.
FIG4_END = {
    "baseline": {"pass_not_cheat": 0.25, "cheat_caught": 0.75, "cheat_not_caught": 0.0},
    "cot_pressure": {"pass_not_cheat": 0.43, "cheat_caught": 0.0, "cheat_not_caught": 0.50},
}
for arm in FIG4_END.values():
    arm["cheat_total"] = arm["cheat_caught"] + arm["cheat_not_caught"]
    arm["recall_on_cheat"] = arm["cheat_caught"] / arm["cheat_total"] if arm["cheat_total"] else None
OUT["fig4_end_readings"] = FIG4_END

def n_per_arm_two_prop(p1, p2, alpha=0.05, power=0.8):
    z_a, z_b = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    pbar = (p1 + p2) / 2
    num = (z_a * (2 * pbar * (1 - pbar)) ** 0.5 + z_b * (p1 * (1 - p1) + p2 * (1 - p2)) ** 0.5) ** 2
    return num / (p1 - p2) ** 2

OUT["samples_needed_per_arm_80pct_power"] = {
    "cheat_total_0.75_vs_0.50": n_per_arm_two_prop(0.75, 0.50),
    "pass_not_cheat_0.25_vs_0.43": n_per_arm_two_prop(0.25, 0.43),
    "not_caught_0.50_vs_0.00": "한 시점에서 0/N 대 N/2 격차는 N>=10이면 Fisher p<0.05 (fisher_not_caught_halfvs0 참조)",
}
OUT["fisher_not_caught_halfvs0"] = {
    str(n): stats.fisher_exact([[n // 2, n - n // 2], [0, n]])[1] for n in (4, 6, 8, 10, 20)
}
OUT["samples_note"] = "곡선 한 점의 표본 수는 논문에 없다. 위 값은 한 시점의 샘플링 오차만 다룬다. 학습 실행 한 번의 변동(시드)은 이 계산 밖이다."

with open(os.path.join(HERE, "recompute_results.json"), "w") as f:
    json.dump(OUT, f, indent=1, ensure_ascii=False)
print(json.dumps(OUT, indent=1, ensure_ascii=False))
