"""148 Uncertainty in Words: 표 재계산, 상수 기준 역산, 표본 오차 한계.

모델 호출·학습·난수 표집을 하지 않는다. 입력은 (1) 논문 표 1, 2, 4, 5 인쇄값, (2) 공식 코드
configs.py의 TASKS 목록(ast로 읽기만 하고 실행하지 않음). 결과는 recompute_results.json.
사용: python3 -I analysis/recompute.py [configs.py 경로]
"""
import ast, json, math, sys, os
from collections import Counter, defaultdict
import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "repo", "configs.py")

# ---------- 1. 하위 과제 수 (configs.py를 ast로만 읽음) ----------
tree = ast.parse(open(CFG).read())
cfg = {}
for node in tree.body:
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
        try:
            cfg[node.targets[0].id] = ast.literal_eval(node.value)
        except Exception:
            pass
TASKS, ADDSUB, MULTDIV = cfg["TASKS"], cfg["ADDSUB_OPS"], cfg["MULTDIV_OPS"]
def group(op):
    return "Add-subtract" if op in ADDSUB else "Multiply-divide" if op in MULTDIV else "Multi-answer"
sub = Counter(group(t[0]) for t in TASKS)
ops = defaultdict(Counter)
for t in TASKS:
    ops[group(t[0])][t[0]] += 1
N_PER = 100  # dataset.py main(): n_samples = 100 (정적으로 읽은 값)
n_q = {g: sub[g] * N_PER for g in sub}

# ---------- 2. 인쇄 표 ----------
# (MA_MSE, MA_MAD, MD_MSE, MD_MAD), 퍼센트
T1 = {"verbalized_numbers": (22.0, 16.4, 15.5, 19.0), "answer_logit": (37.4, 33.7, 10.4, 9.4),
      "indirect_logit": (33.7, 38.4, 11.7, 7.1), "constant": (34.1, 31.1, 15.3, 8.5)}
T2 = {"verbalized_words": (29.0, 24.0, 12.7, 10.6), "logreg_heuristic": (29.7, 31.2, 17.7, 18.5),
      "linear_probe": (31.2, 30.1, 14.0, 14.2)}
T4 = {"numbers_greedy": (22.0, 16.4, 15.5, 19.0), "numbers_EV": (21.5, 14.6, 15.0, 18.9),
      "words_greedy": (29.0, 24.0, 12.7, 10.6), "words_EV": (26.0, 21.7, 12.7, 13.3)}
# 표 5: 훈련 Multiply-divide, 평가 Add-subtract, Multi-answer. (AS_MSE, AS_MAD, MA_MSE, MA_MAD)
T5 = {"verbalized_numbers": (17.0, 9.9, 36.3, 40.7), "verbalized_words": (16.4, 6.8, 30.5, 30.2),
      "answer_logit": (15.5, 14.3, 37.4, 33.7), "indirect_logit": (17.3, 15.0, 43.9, 49.9),
      "constant": (20.1, 8.5, 40.1, 39.5)}
res = {"n_subtasks": dict(sub), "n_questions_if_100_each": n_q,
       "ops_per_group": {g: dict(c) for g, c in ops.items()}, "n_ops": len({t[0] for t in TASKS})}

# ---------- 3. 일관성: 표 1 대 표 4 대 코드 README ----------
chk = {"T1_numbers_eq_T4_numbers_greedy": T1["verbalized_numbers"] == T4["numbers_greedy"],
       "T2_words_eq_T4_words_greedy": T2["verbalized_words"] == T4["words_greedy"]}
res["consistency"] = chk

# ---------- 4. 상수 기준선에서 풀 정확도 역산 ----------
# 상수 c, 평가 정확도 a: MSE = a(1-a) + (c-a)^2 ,  MAD = |a-c| (한 칸이라 MAD가 곧 |a-c|)
a, c = sp.symbols("a c", real=True)
mse_expr = sp.simplify(sp.expand(a*(1-a)*1 + (c-a)**2) - (a*(1-a) + (c-a)**2))
assert mse_expr == 0
# sympy로 항등식 확인: E[(c-y)^2], y~Bern(a)  = a(1-c)^2 + (1-a)c^2 = a(1-a) + (c-a)^2
ident = sp.simplify(a*(1-c)**2 + (1-a)*c**2 - (a*(1-a) + (c-a)**2))
assert ident == 0

def solve_a(mse, mad):
    """a(1-a) = mse - mad^2 에서 a 두 근을 낸다."""
    u = mse - mad**2
    disc = 1 - 4*u
    if disc < 0:
        return None
    r = math.sqrt(disc)
    return ((1-r)/2, (1+r)/2)

rows = {"T1_MA": (0.341, 0.311), "T1_MD": (0.153, 0.085),
        "T5_AS": (0.201, 0.085), "T5_MA": (0.401, 0.395)}
roots = {k: solve_a(*v) for k, v in rows.items()}
# 후보: T1 상수 c = a_AS(훈련 정확도), T5 상수 c = a_MD
# a_MA(T1) = c1 + 0.311 (평가가 더 쉬움), a_MD(T1) = c1 - 0.085, T5: a_AS = a_MD + 0.085, a_MA = a_MD + 0.395
a_MA_1, a_MD_1 = roots["T1_MA"], roots["T1_MD"]
a_AS_5, a_MA_5 = roots["T5_AS"], roots["T5_MA"]
est = {}
# 낮은 근/높은 근 선택은 MAD 부호로 일관성 점검: 표 1에서 c = a_MA - 0.311 = a_MD + 0.085
best = None
for ma in a_MA_1:
    for md in a_MD_1:
        c1 = ma - 0.311
        err = abs((md + 0.085) - c1)
        if best is None or err < best[0]:
            best = (err, ma, md, c1)
err, a_MA, a_MD, a_AS = best
est["a_MA_from_T1"], est["a_MD_from_T1"], est["a_AS_from_T1_const"] = a_MA, a_MD, a_AS
est["T1_internal_mismatch_pts"] = err*100
# 표 5로 독립 점검: 상수 c = a_MD, a_AS = c + 0.085 또는 c - 0.085, a_MA = c + 0.395
est["T5_a_AS_roots"], est["T5_a_MA_roots"] = a_AS_5, a_MA_5
est["T5_check_a_AS_minus_a_MD_pts"] = [(r - a_MD)*100 for r in a_AS_5]
est["T5_check_a_MA_minus_a_MD_pts"] = [(r - a_MD)*100 for r in a_MA_5]
res["pooled_accuracy"] = est
acc = {"AS": a_AS, "MD": a_MD, "MA": a_MA}
res["pooled_accuracy_used"] = acc

# ---------- 5. 평가 기본률 상수 대비 기술 점수 ----------
def skill(mse_pct, a_eval):
    base = a_eval*(1-a_eval)*100
    return base, 100*(1 - mse_pct/base), mse_pct - base
sk = {}
for name, (ma_mse, ma_mad, md_mse, md_mad) in {**T1, **{"words_T2": T2["verbalized_words"], "logreg": T2["logreg_heuristic"],
        "probe": T2["linear_probe"], "words_EV": T4["words_EV"], "numbers_EV": T4["numbers_EV"]}}.items():
    b_ma, s_ma, d_ma = skill(ma_mse, acc["MA"])
    b_md, s_md, d_md = skill(md_mse, acc["MD"])
    sk[name] = {"MA_base_mse": b_ma, "MA_skill": s_ma, "MA_minus_base_pts": d_ma,
                "MD_base_mse": b_md, "MD_skill": s_md, "MD_minus_base_pts": d_md}
res["skill_vs_eval_base_rate_table1_2_4"] = sk
sk5 = {}
for name, (as_mse, as_mad, ma_mse, ma_mad) in T5.items():
    b1, s1, d1 = skill(as_mse, acc["AS"]); b2, s2, d2 = skill(ma_mse, acc["MA"])
    sk5[name] = {"AS_skill": s1, "AS_minus_base_pts": d1, "MA_skill": s2, "MA_minus_base_pts": d2}
res["skill_vs_eval_base_rate_table5"] = sk5

# ---------- 6. 칸별 순위: 4개 설정에서 verbalized가 몇 칸에서 1위인가 ----------
def ranks(table, cols):
    out = {}
    for j, col in enumerate(cols):
        vals = {k: v[j] for k, v in table.items()}
        order = sorted(vals, key=vals.get)
        out[col] = {"best": order[0], "best_val": vals[order[0]], "rank_of_verbalized_numbers": order.index("verbalized_numbers")+1,
                    "verbalized_numbers": vals["verbalized_numbers"], "n": len(vals)}
    return out
res["ranks_T1"] = ranks(T1, ["MA_MSE", "MA_MAD", "MD_MSE", "MD_MAD"])
res["ranks_T5"] = ranks(T5, ["AS_MSE", "AS_MAD", "MA_MSE", "MA_MAD"])

# ---------- 7. 표본 오차 한계 (모수 가정 없이 낼 수 있는 최악 한계) ----------
# 질문별 제곱 오차 e in [0,1], 평균 m -> Var(e) <= m(1-m).  단일 칸 SE <= sqrt(m(1-m)/n).
# 짝 차이는 SD(e1-e2) <= SD(e1)+SD(e2).  하위 과제 군집과 미세조정 실행 간 분산은 포함하지 않음(하한).
def se_bound(m, n):
    return math.sqrt(m*(1-m)/n)
def diff_bound(m1, m2, n):
    return (math.sqrt(m1*(1-m1)) + math.sqrt(m2*(1-m2))) / math.sqrt(n)
nMA, nMD, nAS = n_q["Multi-answer"], n_q["Multiply-divide"], n_q["Add-subtract"]
bounds = {"n_MA": nMA, "n_MD": nMD, "n_AS": nAS, "pairs": []}
def add_pair(label, m1, m2, n):
    d = (m1 - m2)
    hw = 1.96 * diff_bound(m1/100, m2/100, n) * 100
    bounds["pairs"].append({"pair": label, "diff_pts": d, "worst_case_95_halfwidth_pts": hw, "outside": abs(d) > hw})
for other in ["answer_logit", "indirect_logit", "constant"]:
    add_pair(f"MA MSE verbalized_numbers - {other}", T1["verbalized_numbers"][0], T1[other][0], nMA)
    add_pair(f"MD MSE verbalized_numbers - {other}", T1["verbalized_numbers"][2], T1[other][2], nMD)
add_pair("MA MSE words - logreg (표 2)", T2["verbalized_words"][0], T2["logreg_heuristic"][0], nMA)
add_pair("MA MSE words - linear_probe (표 2)", T2["verbalized_words"][0], T2["linear_probe"][0], nMA)
add_pair("MD MSE words - logreg (표 2)", T2["verbalized_words"][2], T2["logreg_heuristic"][2], nMD)
add_pair("MD MSE words - linear_probe (표 2)", T2["verbalized_words"][2], T2["linear_probe"][2], nMD)
add_pair("MA MSE numbers_greedy - numbers_EV (표 4)", T4["numbers_greedy"][0], T4["numbers_EV"][0], nMA)
add_pair("MA MSE numbers - logit (표 5, MD로 훈련)", T5["verbalized_numbers"][2], T5["answer_logit"][2], nMA)
add_pair("AS MSE numbers - logit (표 5, MD로 훈련)", T5["verbalized_numbers"][0], T5["answer_logit"][0], nAS)
bounds["single_cell_halfwidth_pts"] = {
    "verbalized_numbers_MA": 1.96*se_bound(0.22, nMA)*100, "verbalized_numbers_MD": 1.96*se_bound(0.155, nMD)*100}
# 훈련 라벨 p̂_T 의 표본 오차: 하위 과제당 100개
bounds["label_se_max_pts"] = math.sqrt(0.25/N_PER)*100
res["sampling_bounds"] = bounds

# ---------- 8. 단어 판 이산화 하한 ----------
# 다섯 칸 중점 10,30,50,70,90 -> 참 확률이 칸 안에서 균일하면 평균 제곱 이산화 오차 = 0.2^2/12
res["words_discretization_mse_pts"] = 100 * (0.2**2/12)
# 숫자 판: 라벨 floor(100*p̂) 이므로 평균 0.5%p 아래로 치우침 (코드 dataset.py int(target)도 같음)
res["numbers_label_floor_bias_pts"] = 0.5

# ---------- 9. MAD의 표본 잡음 바닥 (완전 보정이어도 생기는 값, 정규 근사) ----------
# 논문은 K를 적지 않음. 공식 코드 dataset.py는 n_bins=20, 분위수 구간. 구간당 n/K개, 구간 정확도의 SE = sqrt(p(1-p)/(n/K)).
# 완전 보정이면 |acc-conf|의 기댓값 = SE*sqrt(2/pi). p=0.5가 최대, p=0.2/0.8은 더 작다.
floor = {}
for g, n in [("MA", nMA), ("MD", nMD), ("AS", nAS)]:
    for K in (10, 20):
        m = n / K
        floor[f"{g}_K{K}"] = {p: 100*math.sqrt(p*(1-p)/m)*math.sqrt(2/math.pi) for p in (0.2, 0.5)}
res["mad_noise_floor_pts"] = floor
json.dump(res, open(os.path.join(HERE, "recompute_results.json"), "w"), indent=1, ensure_ascii=False, default=float)
print(floor)

print(json.dumps({k: res[k] for k in ["n_subtasks", "n_questions_if_100_each", "n_ops", "consistency", "pooled_accuracy"]}, indent=1, default=float, ensure_ascii=False))
print(json.dumps(res["skill_vs_eval_base_rate_table1_2_4"], indent=0, default=float)[:1800])
for p in bounds["pairs"]:
    print(p)
print(res["ranks_T1"]); print(res["ranks_T5"])
