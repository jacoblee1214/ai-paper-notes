"""ReImageNet 논문 표 재계산. numpy/scipy만 씀. 모델 호출, 토이 시뮬레이션 없음.
실행: 논문 폴더에서 python3 -I analysis/recompute.py  (data/repo_files/ 필요, README 재실행 절 참고)
"""
import csv, json, math, os, itertools, collections
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RF = os.path.join(ROOT, "data", "repo_files")
OUT = {}

def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 2), round(100 * (c + h), 2)]

# ---------- 1. 논문 Fig.4 개수와 오류율 정의별 Wilson ----------
N_ALL = 50000
Sp, Sm, Mp, Mm = 28685, 2763, 15279, 1387
S, M = Sp + Sm, Mp + Mm
Nn = N_ALL - S - M
assert (S, M, Nn) == (31448, 16666, 1886)
cnt = {
 "S+ (단일, 원 라벨 포함)": Sp, "S- (단일, 원 라벨 틀림)": Sm, "M+ (다중, 원 라벨 포함)": Mp,
 "M- (다중, 원 라벨 미포함)": Mm, "N (유효 클래스 없음)": Nn, "M 전체(다중 라벨)": M,
}
res = {}
for k, v in cnt.items():
    res[k] = {"n": v, "pct_of_50000": round(100 * v / N_ALL, 2), "wilson95": wilson(v, N_ALL)}
wrong = Sm + Mm + Nn
res["오답 정의 A: N+S-+M- (논문의 ~12%)"] = {"n": wrong, "pct": round(100 * wrong / N_ALL, 2), "wilson95": wilson(wrong, N_ALL)}
res["오답 정의 B: S-+M- (N 제외, 분모 48114)"] = {"n": Sm + Mm, "pct": round(100 * (Sm + Mm) / 48114, 2), "wilson95": wilson(Sm + Mm, 48114)}
res["오답 정의 C: S- 만 (단일 라벨 이미지에서 틀림, 분모 S)"] = {"n": Sm, "pct": round(100 * Sm / S, 2), "wilson95": wilson(Sm, S)}
res["불완전: 원 라벨은 맞지만 다른 유효 라벨 존재 (M+)"] = {"n": Mp, "pct": round(100 * Mp / N_ALL, 2), "wilson95": wilson(Mp, N_ALL)}
res["어느 쪽이든 원 라벨이 단독 정답이 아님 (N+S-+M-+M+)"] = {"n": wrong + Mp, "pct": round(100 * (wrong + Mp) / N_ALL, 2), "wilson95": wilson(wrong + Mp, N_ALL)}
OUT["fig4_counts"] = res

# 논문 표 8의 선행 재주석 다중 라벨 비율 (분모 = 해당 데이터 전체)
prior_multi = {"ReaL": (7443, 50000, 14.9), "Shankar": (3657, 20000, 18.3), "Tsipras": (2156, 10000, 21.6), "LabelErrors": (597, 5440, 11.0), "ReGT": (M, 50000, 33.3)}
OUT["multilabel_rates"] = {k: {"calc_pct": round(100 * a / b, 2), "paper_pct": c, "wilson95": wilson(a, b)} for k, (a, b, c) in prior_multi.items()}

# ---------- 2. 표 1: 가중 평균 일치, ImGT 대비 이득, 쌍 비교 한계 ----------
T1 = {  # model: (ImGT, ReGT A\N, delta, S, S+, S-, M, M+, M-)
 "GPT-5.4": (72.54, 77.64, 5.10, 77.86, 80.92, 46.11, 77.22, 80.59, 40.16),
 "Qwen3-VL": (70.95, 77.04, 6.09, 75.97, 78.88, 45.71, 79.08, 82.26, 44.05),
 "Gemma 4": (69.48, 74.87, 5.39, 74.48, 77.23, 45.93, 75.60, 78.63, 42.25),
 "SigLIP": (84.87, 87.86, 2.99, 88.54, 92.86, 43.68, 86.60, 91.09, 37.06),
 "SigLIP2": (85.82, 88.43, 2.61, 89.11, 93.55, 42.96, 87.16, 91.75, 36.63),
 "SigLIP2-g": (86.74, 88.99, 2.25, 89.69, 94.23, 42.60, 87.66, 92.42, 35.26),
 "DINOv3": (86.49, 87.69, 1.20, 88.97, 94.08, 35.87, 85.28, 90.29, 30.06),
 "EffNetV2": (87.07, 88.23, 1.16, 88.78, 93.79, 36.74, 87.18, 92.49, 28.70),
 "EffNet-L2": (89.82, 90.52, 0.70, 90.76, 96.00, 36.30, 90.08, 95.37, 31.87),
 "EVA-02": (91.33, 91.38, 0.05, 91.52, 96.91, 35.58, 91.11, 96.68, 29.78),
}
A = 48114
rows, chk = {}, {}
for m, (im, re, d, s, sp, sm, mm, mp, mmm) in T1.items():
    re_w = (Sp * sp + Sm * sm + Mp * mp + Mm * mmm) / A
    s_w = (Sp * sp + Sm * sm) / S
    m_w = (Mp * mp + Mm * mmm) / M
    plus_correct = (Sp * sp + Mp * mp) / 100          # S+ 와 M+ 이미지에서 ReGT 정답 수
    # ImGT 정답 수 = (+ 집합에서 pred==gt) + (- 집합에서 pred==gt)=: c
    # + 집합에서 pred==gt <= + 집합 ReGT 정답 수  =>  c >= ImGT*A - plus_correct
    c_lb = max(0.0, im / 100 * A - plus_correct)
    # ReGT 정답 수 - ImGT 정답 수 = b - c  (b: 새로 맞음, c: 새로 틀림)
    diff_n = (re - im) / 100 * A
    b_lb = c_lb + diff_n
    bc_lb = b_lb + c_lb
    se_lb = math.sqrt(max(bc_lb - diff_n ** 2 / A, 1)) / A * 100
    rows[m] = {
        "ReGT_weighted": round(re_w, 2), "ReGT_reported": re, "S_weighted": round(s_w, 2), "S_reported": s,
        "M_weighted": round(m_w, 2), "M_reported": mm if False else mm, "delta_calc": round(re - im, 2), "delta_reported": d,
        "c_lower_bound_images": round(c_lb), "c_lb_pct_of_minus_sets": round(100 * c_lb / (Sm + Mm), 1),
        "b_plus_c_lower_bound": round(bc_lb), "paired_SE_lower_bound_pp": round(se_lb, 3),
        "z_upper_bound_of_gain": round((re - im) / se_lb, 1),
    }
OUT["table1"] = rows
# 0.01%p 반올림에 따른 허용 오차
OUT["table1_note"] = "행 가중평균과 인쇄값 차이는 반올림(0.005%p)과 등가 클래스 처리 때문. c_lb 는 ImGT 정확도가 등가 클래스를 쓰지 않는 엄격 일치라는 가정."

# ---------- 3. 순위 상관 ----------
ms = list(T1)
im = np.array([T1[m][0] for m in ms]); re = np.array([T1[m][1] for m in ms])
tau, p_tau = stats.kendalltau(im, re); rho, p_rho = stats.spearmanr(im, re)
rk = lambda v: {m: int(r) for m, r in zip(ms, stats.rankdata(-v, method="min"))}
OUT["rank"] = {"ImGT_rank": rk(im), "ReGT_rank": rk(re), "kendall_tau": round(tau, 3), "kendall_p": round(p_tau, 5),
               "spearman_rho": round(rho, 3), "spearman_p": round(p_rho, 5)}
# 모델 부트스트랩(모델 10개 중 복원 추출). 이미지 단위 부트스트랩은 문항별 예측이 없어 불가.
rng = np.random.default_rng(0)
bt = []
for _ in range(5000):
    idx = rng.integers(0, 10, 10)
    if len(set(idx)) < 3: continue
    t, _ = stats.kendalltau(im[idx], re[idx])
    if not np.isnan(t): bt.append(t)
OUT["rank"]["kendall_model_bootstrap_95"] = [round(float(np.percentile(bt, 2.5)), 3), round(float(np.percentile(bt, 97.5)), 3), len(bt)]
pairs_disc = []
for i, j in itertools.combinations(range(10), 2):
    if (im[i] - im[j]) * (re[i] - re[j]) < 0:
        pairs_disc.append((ms[i], ms[j], round(im[i] - im[j], 2), round(re[i] - re[j], 2)))
OUT["rank"]["discordant_pairs(a,b,ImGT a-b, ReGT a-b)"] = pairs_disc
OUT["rank"]["n_pairs"] = 45

# 이웃 순위별 간격과 z 구간 (표본 수 A=48114)
def gap_z(pa, pb, n=A):
    d = abs(pa - pb) / 100
    pa, pb = pa / 100, pb / 100
    se_ind = math.sqrt(pa * (1 - pa) / n + pb * (1 - pb) / n)         # 독립 가정 = 짝 비교의 보수적 상한
    se_min = math.sqrt(max(d - d * d, 1e-12) / n)                       # 불일치 이미지가 최소(=|차이|)일 때
    return round(100 * d, 2), round(d / se_ind, 2), round(d / se_min, 1)
nb = {}
for name, v in (("ImGT", im), ("ReGT", re)):
    order = np.argsort(-v)
    nb[name] = [(ms[order[k]], ms[order[k + 1]], *gap_z(v[order[k]], v[order[k + 1]])) for k in range(9)]
OUT["neighbor_gaps(top,next,gap_pp,z_if_independent,z_if_min_discordance)"] = nb

# ---------- 4. 표 8: N 이미지에서 ImGT 와 일치하는 비율(하한 추정) ----------
T8 = {"GPT-5.4": 71.32, "Gemma 4": 68.33, "Qwen3-VL": 69.77, "EVA-02": 90.73}
nrows = {}
for m, a50 in T8.items():
    tot = a50 / 100 * N_ALL; onA = T1[m][0] / 100 * A
    k = tot - onA
    nrows[m] = {"ImGT_correct_on_N_images": round(k), "of": Nn, "pct": round(100 * k / Nn, 1), "wilson95": wilson(int(round(k)), Nn), "rounding_slack_images": 5}
OUT["table8_ImGT_match_on_N_images"] = nrows

# 표 3 Image 열 vs 표 1 ReGT
T3img = {"Gemma 4": 75.41, "SigLIP": 87.99, "SigLIP2": 88.54, "SigLIP2-g": 89.00, "DINOv3": 87.75, "EffNetV2": 88.31, "EffNet-L2": 90.53, "EVA-02": 91.43}
OUT["table3_image_vs_table1"] = {m: {"T3": v, "T1_ReGT": T1[m][1], "diff": round(v - T1[m][1], 2)} for m, v in T3img.items()}
T3 = {"Gemma 4": (75.41, 69.76, 81.69, 59.68, 65.78), "SigLIP": (87.99, 81.26, 91.87, 69.13, 77.34), "SigLIP2": (88.54, 81.45, 92.19, 69.24, 77.95),
      "SigLIP2-g": (89.00, 82.21, 92.96, 71.41, 78.87), "DINOv3": (87.75, 78.46, 89.75, 55.44, 74.41), "EffNetV2": (88.31, 79.57, 90.90, 63.74, 76.67),
      "EffNet-L2": (90.53, 79.49, 90.74, 59.12, 77.28), "EVA-02": (91.43, 80.64, 92.16, 57.95, 77.81)}
rep = {"Gemma 4": (-5.6, 6.3, -15.7, -9.6), "SigLIP": (-6.7, 3.9, -18.9, -10.7), "SigLIP2": (-7.1, 3.7, -19.3, -10.6), "SigLIP2-g": (-6.8, 4.0, -17.6, -10.1),
       "DINOv3": (-9.3, 2.0, -32.3, -13.3), "EffNetV2": (-8.7, 2.6, -24.6, -11.6), "EffNet-L2": (-11.0, 0.2, -31.4, -13.3), "EVA-02": (-10.8, 0.7, -33.5, -13.6)}
mism = {}
for m, t in T3.items():
    calc = tuple(round(x - t[0], 1) for x in t[1:])
    mism[m] = {"calc": calc, "reported": rep[m], "max_abs_diff": round(max(abs(a - b) for a, b in zip(calc, rep[m])), 2)}
OUT["table3_deltas"] = mism

# ---------- 5. 표 4 ----------
T4 = {"INV2": (4.74, 11.15, 6801, 436), "IN-A": (2.57, 14.80, 3541, 433), "IN-R": (2.97, 4.99, 22622, 456),
      "IN-S": (4.74, 13.38, 33120, 2861), "ObjN": (5.30, 8.96, 11916, 436), "CoAn": (1.95, 4.76, 10444, 293)}
o4 = {}
for k, (e0, e1, n, rep_n) in T4.items():
    calc = (e1 - e0) / 100 * n
    o4[k] = {"ratio": round(e1 / e0, 2), "Nerr_calc": round(calc, 1), "Nerr_reported": rep_n,
             "binomial_SE_of_eps_bench_pp": round(100 * math.sqrt(e1 / 100 * (1 - e1 / 100) / n), 2)}
OUT["table4"] = o4

# ---------- 6. 선행 재주석 개수(공개 저장소 CSV) ----------
def load(f): return list(csv.DictReader(open(os.path.join(RF, f))))
def lab(s): return [int(x) for x in s.split(",")] if s and s.strip() else []
prior = {}
for f in ("real.csv", "multilabel.csv", "finegrained.csv", "label_errors_og_met.csv"):
    r = load(f)
    n = len(r); cat = collections.Counter(x["category"] for x in r)
    notin = sum(1 for x in r if x["category"] != "X" and int(x["original_label"]) not in lab(x["proposed_labels"]))
    z = cat.get("Z", 0)
    prior[f] = {"n": n, "categories": dict(cat), "multi_pct": round(100 * cat.get("M", 0) / n, 2),
                "original_not_in_proposed(non-X)": notin, "of_which_empty(Z)": z,
                "wrong_pct_incl_empty": round(100 * notin / n, 2), "wilson95": wilson(notin, n)}
OUT["prior_art_from_repo_csv"] = prior
# 표 8 ReaL: S, M, N 개수와 대조
r = load("real.csv")
cat = collections.Counter(x["category"] for x in r)
m_minus = sum(1 for x in r if x["category"] == "M" and int(x["original_label"]) not in lab(x["proposed_labels"]))
OUT["real_vs_table8"] = {"A": cat["A"], "B": cat["B"], "M": cat["M"], "Z": cat["Z"], "S=A+B": cat["A"] + cat["B"], "M_minus_strict": m_minus,
    "paper_table8": {"S": 39394, "S+": 35811, "S-": 3583, "M": 7443, "M-": 948, "N": 3163},
    "note": "논문 S+ 가 95장 많은 것은 등가 클래스 확장으로 B 의 일부가 A 로 옮겨간 것으로 보임(추정)."}
# 클래스 군집: ReaL 기준 오답(원 라벨 not in proposed, Z 포함) 의 클래스 간 변동
by = collections.defaultdict(list)
for x in r:
    by[int(x["original_label"])].append(int(int(x["original_label"]) not in lab(x["proposed_labels"])))
p_c = np.array([np.mean(v) for v in by.values()]); n_c = np.array([len(v) for v in by.values()])
p_all = sum(sum(v) for v in by.values()) / len(r)
se_srs = math.sqrt(p_all * (1 - p_all) / len(r))
se_cl = float(np.std(p_c, ddof=1) / math.sqrt(len(p_c)))
OUT["real_class_cluster"] = {"classes": len(by), "p_wrong": round(100 * p_all, 2), "se_srs_pp": round(100 * se_srs, 3), "se_cluster_pp": round(100 * se_cl, 3),
    "deff": round((se_cl / se_srs) ** 2, 2), "cluster95_pct": [round(100 * (p_all - 1.96 * se_cl), 2), round(100 * (p_all + 1.96 * se_cl), 2)],
    "min_class_rate_pct": round(100 * float(p_c.min()), 1), "max_class_rate_pct": round(100 * float(p_c.max()), 1)}
# 같은 이미지에서 선행 라벨 간 일치: ReaL 과 Shankar(20000), Tsipras(10000)
def ids(f): return {x["id"]: x for x in load(f)}
real = ids("real.csv")
agree = {}
for f in ("multilabel.csv", "finegrained.csv", "label_errors_og_met.csv"):
    d = ids(f); both = [k for k in d if k in real]
    same_set = sum(1 for k in both if d[k]["category"] != "X" and set(lab(d[k]["proposed_labels"])) == set(lab(real[k]["proposed_labels"])))
    n_ok = sum(1 for k in both if d[k]["category"] != "X")
    wrong_a = sum(1 for k in both if d[k]["category"] != "X" and int(d[k]["original_label"]) not in lab(d[k]["proposed_labels"]))
    wrong_b = sum(1 for k in both if d[k]["category"] != "X" and int(real[k]["original_label"]) not in lab(real[k]["proposed_labels"]))
    both_wrong = sum(1 for k in both if d[k]["category"] != "X" and int(d[k]["original_label"]) not in lab(d[k]["proposed_labels"]) and int(real[k]["original_label"]) not in lab(real[k]["proposed_labels"]))
    agree[f] = {"overlap_images": len(both), "comparable(non-X)": n_ok, "identical_label_set_with_ReaL": same_set,
                "pct_identical": round(100 * same_set / max(n_ok, 1), 1), "wrong_in_prior": wrong_a, "wrong_in_ReaL": wrong_b, "wrong_in_both": both_wrong}
OUT["prior_art_agreement_with_ReaL"] = agree

json.dump(OUT, open(os.path.join(HERE, "recompute_results.json"), "w"), indent=1, ensure_ascii=False, default=str)
print(json.dumps(OUT, indent=1, ensure_ascii=False, default=str))
