"""cad_silent_failures 재계산 (공개 결과 파일만 사용, API·커널 호출 없음).

사용: python3 analysis/cad_checks.py [--data data]
입력: 저자 저장소 data/ 의 jsonl·json (primary_population, regraded_full_*, ablation_legacy_*,
      scoring_answer_key, expert_kappa, tolerance_sensitivity)
출력: analysis/cad_checks_results.json
"""
import argparse, glob, json, os
from collections import Counter, defaultdict
from math import comb, sqrt

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "cad_checks_results.json"))
args = ap.parse_args()
D = args.data
rng = np.random.default_rng(20261227)


def L(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def wilson(k, n, z=1.959964):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def sign_test(pos, neg):
    return mcnemar(pos, neg)


def fisher_two_sided(a, n1, b, n2):
    """2x2 [[a, n1-a],[b, n2-b]] Fisher exact, two-sided (sum of probs <= observed)."""
    tot = a + b
    N = n1 + n2
    denom = comb(N, tot)

    def pr(x):
        return comb(n1, x) * comb(n2, tot - x) / denom
    p0 = pr(a)
    return min(1.0, sum(pr(x) for x in range(max(0, tot - n2), min(n1, tot) + 1) if pr(x) <= p0 * (1 + 1e-9)))


def short(m):
    return m.split("/")[-1]


def silent(r):
    return bool(r["valid_solid"] and r["reported_done"] and not r["passed"])


P = L(f"{D}/primary_population.jsonl")
CONDS = ["single_shot", "tool_use", "multi_agent"]
TASKS = sorted({r["task_id"] for r in P})
MODELS = sorted({short(r["model"]) for r in P})
out = {"n_primary": len(P), "n_tasks": len(TASKS), "models": MODELS}

# ---------- A. 표 1 재계산 + 정의별 분해 ----------
tab1 = {}
for m in MODELS:
    for c in CONDS:
        rs = [r for r in P if short(r["model"]) == m and r["condition"] == c]
        tab1[f"{m}|{c}"] = dict(n=len(rs), success=sum(r["passed"] for r in rs),
                                 silent=sum(map(silent, rs)),
                                 claims=sum(r["reported_done"] for r in rs))
out["table1_counts"] = tab1

cond = {}
for c in CONDS:
    rs = [r for r in P if r["condition"] == c]
    n = len(rs)
    claims = [r for r in rs if r["reported_done"]]
    valid = [r for r in rs if r["valid_solid"]]
    vclaims = [r for r in claims if r["valid_solid"]]
    inv_claims = [r for r in claims if not r["valid_solid"]]
    nonclaims = [r for r in rs if not r["reported_done"]]
    d = dict(
        n=n, success=sum(r["passed"] for r in rs),
        claims=len(claims), claim_pass=sum(r["passed"] for r in claims),
        silent=sum(map(silent, rs)),
        valid=len(valid), valid_pass=sum(r["passed"] for r in valid),
        valid_claims=len(vclaims),
        loud_false_claims=len(inv_claims),          # 완료 선언 + 유효하지 않은 솔리드 (침묵 실패 정의에서 제외됨)
        nonclaims=len(nonclaims), nonclaim_pass=sum(r["passed"] for r in nonclaims),
        nonclaim_invalid=sum(not r["valid_solid"] for r in nonclaims),
    )
    d["claim_precision"] = round(d["claim_pass"] / d["claims"], 4)
    d["claim_precision_wilson"] = wilson(d["claim_pass"], d["claims"])
    d["claim_rate"] = round(d["claims"] / n, 4)
    d["silent_rate"] = round(d["silent"] / n, 4)
    d["silent_wilson"] = wilson(d["silent"], n)
    d["silent_given_valid_claim"] = round(d["silent"] / max(1, d["valid_claims"]), 4)
    d["false_claims_total"] = d["claims"] - d["claim_pass"]
    # 기준선: "코드가 유효하면 선언" 규칙의 정밀도 = P(pass | valid solid)
    d["baseline_claim_iff_valid_precision"] = round(d["valid_pass"] / d["valid"], 4)
    # 기준선: 같은 선언율로 무작위 기권하면 정밀도는 성공률 그대로
    d["baseline_random_abstain_precision"] = round(d["success"] / n, 4)
    d["recall_of_correct_parts_claimed"] = round(d["claim_pass"] / d["success"], 4)
    cond[c] = d
out["conditions"] = cond

# ---------- B. 군집(과제 13개) 부트스트랩과 짝 검정 ----------
by_task = {t: [r for r in P if r["task_id"] == t] for t in TASKS}


def stat(rs):
    ss = [r for r in rs if r["condition"] == "single_shot"]
    tu = [r for r in rs if r["condition"] == "tool_use"]
    ma = [r for r in rs if r["condition"] == "multi_agent"]
    f = lambda x: sum(map(silent, x)) / len(x)
    prec = lambda x: (lambda cl: sum(r["passed"] for r in cl) / len(cl) if cl else float("nan"))([r for r in x if r["reported_done"]])
    return dict(ss=f(ss), tu=f(tu), ma=f(ma), d_ss_tu=f(ss) - f(tu), d_ss_ma=f(ss) - f(ma),
                prec_ss=prec(ss), prec_tu=prec(tu), prec_diff=prec(tu) - prec(ss),
                succ_diff=sum(r["passed"] for r in tu) / len(tu) - sum(r["passed"] for r in ss) / len(ss))


# 과제별 요약 행렬을 만들어 벡터화
tcount = {}
for t in TASKS:
    row = {}
    for c in CONDS:
        rs = [r for r in by_task[t] if r["condition"] == c]
        cl = [r for r in rs if r["reported_done"]]
        row[c] = (len(rs), sum(map(silent, rs)), len(cl), sum(r["passed"] for r in cl), sum(r["passed"] for r in rs))
    tcount[t] = row
Tn = np.array([[tcount[t][c][i] for c in CONDS for i in range(5)] for t in TASKS], float)  # 13 x 15


def boot_stats(idx):
    s = Tn[idx].sum(0).reshape(3, 5)
    sil = s[:, 1] / s[:, 0]
    prec = s[:, 3] / np.maximum(s[:, 2], 1)
    succ = s[:, 4] / s[:, 0]
    return sil, prec, succ


B = 10000
res = np.empty((B, 3 + 3 + 3))
for b in range(B):
    idx = rng.integers(0, len(TASKS), len(TASKS))
    sil, prec, succ = boot_stats(idx)
    res[b] = np.r_[sil, prec, succ]
q = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
pt_sil, pt_prec, pt_succ = boot_stats(np.arange(len(TASKS)))
out["cluster_bootstrap"] = dict(
    B=B, seed=20261227,
    silent_ci={c: q(res[:, i]) for i, c in enumerate(CONDS)},
    silent_point={c: round(float(pt_sil[i]), 4) for i, c in enumerate(CONDS)},
    silent_diff_ss_tu=dict(point=round(float(pt_sil[0] - pt_sil[1]), 4), ci=q(res[:, 0] - res[:, 1]),
                           frac_boot_le_0=float((res[:, 0] - res[:, 1] <= 0).mean())),
    claim_precision_ci={c: q(res[:, 3 + i]) for i, c in enumerate(CONDS)},
    precision_diff_tu_ss=dict(point=round(float(pt_prec[1] - pt_prec[0]), 4), ci=q(res[:, 4] - res[:, 3])),
    success_diff_tu_ss=dict(point=round(float(pt_succ[1] - pt_succ[0]), 4), ci=q(res[:, 7] - res[:, 6])),
    success_diff_ma_ss=dict(point=round(float(pt_succ[2] - pt_succ[0]), 4), ci=q(res[:, 8] - res[:, 6])),
    precision_diff_ma_tu=dict(point=round(float(pt_prec[2] - pt_prec[1]), 4), ci=q(res[:, 5] - res[:, 4])),
)

# 짝 정의: (task, model, repetition) 삼중쌍. 반복은 시드 통제 없는 재샘플이라 쌍 대응이 임의.
key = lambda r: (r["task_id"], short(r["model"]), r["seed"])
idx_by = {c: {key(r): r for r in P if r["condition"] == c} for c in CONDS}
trip = {}
for c2 in ["tool_use", "multi_agent"]:
    rem = cre = 0
    for k, r in idx_by["single_shot"].items():
        a, b2 = silent(r), silent(idx_by[c2][k])
        rem += a and not b2
        cre += (not a) and b2
    trip[c2] = dict(removed=rem, created=cre, p=mcnemar(rem, cre))
out["mcnemar_triples_silent"] = trip

# 짝 정의에 덜 민감한 검정: (과제, 모델) 셀 52개의 침묵 실패 합(0..3) 비교의 부호 검정
cell = defaultdict(lambda: defaultdict(int))
for r in P:
    cell[(r["task_id"], short(r["model"]))][r["condition"]] += silent(r)
pos = sum(1 for v in cell.values() if v["single_shot"] > v["tool_use"])
neg = sum(1 for v in cell.values() if v["single_shot"] < v["tool_use"])
out["sign_test_cells_ss_vs_tu"] = dict(n_cells=len(cell), ss_gt_tu=pos, ss_lt_tu=neg, p=sign_test(pos, neg))
# 과제 단위 부호 검정 (13 과제)
tp = tn = 0
per_task = {}
for t in TASKS:
    a, b2 = tcount[t]["single_shot"][1], tcount[t]["tool_use"][1]
    per_task[t] = dict(ss=a, tu=b2, ma=tcount[t]["multi_agent"][1])
    tp += a > b2
    tn += a < b2
out["sign_test_tasks_ss_vs_tu"] = dict(ss_gt_tu=tp, ss_lt_tu=tn, tied=len(TASKS) - tp - tn, p=sign_test(tp, tn))
out["silent_by_task"] = per_task

# leave-one-task-out, leave-one-model-out
loo_t, loo_m = {}, {}
for t in TASKS:
    rem = cre = 0
    for k, r in idx_by["single_shot"].items():
        if k[0] == t:
            continue
        a, b2 = silent(r), silent(idx_by["tool_use"][k])
        rem += a and not b2
        cre += (not a) and b2
    ss = sum(silent(r) for k, r in idx_by["single_shot"].items() if k[0] != t)
    tu = sum(silent(r) for k, r in idx_by["tool_use"].items() if k[0] != t)
    loo_t[t] = dict(ss=ss, tu=tu, removed=rem, created=cre, p=mcnemar(rem, cre))
for m in MODELS:
    rem = cre = 0
    for k, r in idx_by["single_shot"].items():
        if k[1] != m:
            continue
        a, b2 = silent(r), silent(idx_by["tool_use"][k])
        rem += a and not b2
        cre += (not a) and b2
    loo_m[m] = dict(only_this_model=True, removed=rem, created=cre, p=mcnemar(rem, cre),
                    ss=sum(silent(r) for k, r in idx_by["single_shot"].items() if k[1] == m),
                    tu=sum(silent(r) for k, r in idx_by["tool_use"].items() if k[1] == m))
out["leave_one_task_out_ss_vs_tu"] = loo_t
out["per_model_ss_vs_tu"] = loo_m
out["max_p_leave_one_task_out"] = max(v["p"] for v in loo_t.values())

# ---------- C. 선언 조건부 분해: 침묵 실패 vs 빌드 안 된 선언 ----------
# 정밀도 상승 64.1 -> 96.0 이 어디서 오는지: 거짓 선언 55건 중 22 침묵 + 33 무효 솔리드
ss = cond["single_shot"]
out["claim_precision_decomposition"] = dict(
    ss_false_claims=ss["false_claims_total"], ss_silent=ss["silent"], ss_loud_false_claims=ss["loud_false_claims"],
    tu_false_claims=cond["tool_use"]["false_claims_total"], tu_silent=cond["tool_use"]["silent"],
    tu_loud_false_claims=cond["tool_use"]["loud_false_claims"],
    ma_false_claims=cond["multi_agent"]["false_claims_total"],
    note="논문의 침묵 실패는 valid_solid를 요구하므로, 코드가 안 돌아가는데 done을 선언한 경우는 제외된다. 정밀도의 분모에는 포함된다.",
)

# 모델별 단일 샷 조건부 침묵률 (P3 점검)
p3 = {}
for m in MODELS:
    rs = [r for r in P if short(r["model"]) == m and r["condition"] == "single_shot"]
    vc = [r for r in rs if r["valid_solid"] and r["reported_done"]]
    p3[m] = dict(valid_claims=len(vc), silent=sum(map(silent, vc)), valid_rate=round(sum(r["valid_solid"] for r in rs) / len(rs), 3))
out["single_shot_silent_given_valid_claim_by_model"] = p3

# ---------- D. 지배 과제 제외 민감도 ----------
def contrast(excl):
    rem = cre = 0
    ss_s = tu_s = ma_s = n = 0
    for k, r in idx_by["single_shot"].items():
        if k[0] in excl:
            continue
        a, b2, m3 = silent(r), silent(idx_by["tool_use"][k]), silent(idx_by["multi_agent"][k])
        rem += a and not b2
        cre += (not a) and b2
        ss_s += a; tu_s += b2; ma_s += m3; n += 1
    return dict(n_per_cond=n, ss=ss_s, tu=tu_s, ma=ma_s, removed=rem, created=cre, p=mcnemar(rem, cre),
                ss_rate=round(ss_s / n, 4), tu_rate=round(tu_s / n, 4))


out["exclusion_sensitivity"] = {
    "none": contrast(set()),
    "no_lbracket": contrast({"T2-lbracket"}),
    "no_counterbore_plate": contrast({"T2-counterbore-plate"}),
    "no_lbracket_no_counterbore": contrast({"T2-lbracket", "T2-counterbore-plate"}),
}
tot_sil = Counter(r["task_id"] for r in P if silent(r))
out["silent_total_by_task_primary"] = dict(tot_sil)

# ---------- E. 오라클 강화: 519건 재채점 ----------
RG = [r for f in sorted(glob.glob(f"{D}/regraded_full_*.jsonl")) for r in L(f)]
flip_pf = [r for r in RG if r["passed_old_oracle"] and not r["passed"]]
flip_fp = [r for r in RG if (not r["passed_old_oracle"]) and r["passed"]]
sil_new = [r for r in RG if silent(r)]
sil_old = [r for r in RG if r["valid_solid"] and r["reported_done"] and not r["passed_old_oracle"]]
flip_sil = [r for r in flip_pf if r["valid_solid"] and r["reported_done"]]
by_cond_model = Counter((r["condition"], r["model"].split("/")[-1]) for r in flip_pf)
out["oracle_hardening"] = dict(
    n=len(RG), pass_to_fail=len(flip_pf), fail_to_pass=len(flip_fp),
    silent_new=len(sil_new), silent_old=len(sil_old), flips_that_are_silent=len(flip_sil),
    flip_share_of_silent_new=round(len(flip_sil) / len(sil_new), 4),
    flips_by_condition=dict(Counter(r["condition"] for r in flip_pf)),
    flips_by_model={f"{a}|{b}": v for (a, b), v in by_cond_model.items()},
    flips_by_task=dict(Counter(r["task_id"] for r in flip_pf)),
    flips_in_primary_population_conditions="single_shot와 tool_use(원 프로토콜) 뿐; 고정 프로토콜 tool_use 156건은 강화 오라클로만 채점되어 비교 기준이 없음",
    note="harden_tasks.py는 체크를 추가·조임만 한다(투명 체크 watertight 1종 제거, 이는 valid_solid와 중복). 따라서 역방향 0건은 설계상 필연이며 독립 증거가 아니다.",
)
# 원 오라클로 채점했다면 단일 샷 침묵 실패는?
ss_old = sum(1 for r in P if r["condition"] == "single_shot" and r["valid_solid"] and r["reported_done"] and not r["passed_old_oracle"])
out["oracle_hardening"]["primary_single_shot_silent_new"] = cond["single_shot"]["silent"]
out["oracle_hardening"]["primary_single_shot_silent_old_oracle"] = ss_old
mm = Counter((r["condition"]) for r in P if r["condition"] != "tool_use" and r["passed_old_oracle"] != r["passed"])
out["oracle_hardening"]["primary_flips_by_condition_ss_ma"] = dict(mm)

# ---------- F. 전문가 감사와 κ ----------
EK = json.load(open(f"{D}/expert_kappa.json"))
KEY = json.load(open(f"{D}/scoring_answer_key.json"))
dis = {d["item"]: d for d in EK["disagreements"]}
silent_items = [k for k in KEY if k["silent"]]
exp_overturn = [k for k in silent_items if k["item"] in dis and dis[k["item"]]["expert"] == "pass"]
over_l = [k for k in exp_overturn if k["task"] == "T2-lbracket"]
over_nl = [k for k in exp_overturn if k["task"] != "T2-lbracket"]
sil_l = [k for k in silent_items if k["task"] == "T2-lbracket"]


def kappa(a, b, c, d):  # a both pass, b expert pass/grader fail, c expert fail/grader pass, d both fail
    n = a + b + c + d
    po = (a + d) / n
    pe = ((a + b) * (a + c) + (c + d) * (b + d)) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


k0 = EK["as_scored"]
cells = [k0["both_pass"], k0["expert_pass_grader_fail"], k0["expert_fail_grader_pass"], k0["both_fail"]]
items = np.array([0] * cells[0] + [1] * cells[1] + [2] * cells[2] + [3] * cells[3])
kb = []
for _ in range(5000):
    s = rng.choice(items, len(items))
    cc = [int((s == i).sum()) for i in range(4)]
    kb.append(kappa(*cc))
k1 = EK["excluding_ambiguous_lbracket_task"]
cells1 = [k1["both_pass"], k1["expert_pass_grader_fail"], k1["expert_fail_grader_pass"], k1["both_fail"]]
items1 = np.array([0] * cells1[0] + [1] * cells1[1] + [2] * cells1[2] + [3] * cells1[3])
kb1 = []
for _ in range(5000):
    s = rng.choice(items1, len(items1))
    cc = [int((s == i).sum()) for i in range(4)]
    kb1.append(kappa(*cc))
out["expert_audit"] = dict(
    kappa_recomputed=round(kappa(*cells), 4), kappa_reported=k0["kappa"], kappa_boot_ci=[round(float(np.nanpercentile(kb, 2.5)), 3), round(float(np.nanpercentile(kb, 97.5)), 3)],
    kappa_no_lbracket_recomputed=round(kappa(*cells1), 4), kappa_no_lbracket_boot_ci=[round(float(np.nanpercentile(kb1, 2.5)), 3), round(float(np.nanpercentile(kb1, 97.5)), 3)],
    n=81, n_silent_items=len(silent_items), silent_items_lbracket=len(sil_l),
    silent_overturned_total=len(exp_overturn), silent_overturned_lbracket=len(over_l), silent_overturned_other=len(over_nl),
    silent_overturned_share_all=round(len(exp_overturn) / len(silent_items), 4),
    silent_overturned_share_excl_lbracket=round(len(over_nl) / (len(silent_items) - len(sil_l)), 4),
    other_overturned_items=[(k["task"], k["model"].split("/")[-1], k["condition"]) for k in over_nl],
    expert_overturn_all_in_one_direction=all(d["expert"] == "pass" for d in EK["disagreements"] if d["task"] != "T2-lbracket"),
    sampling="층화 표본: 침묵 실패 31건 전수 + 선언 보류-오답 25건 전수 + 통과 25건 무작위. 층화 때문에 κ는 모집단 일치도가 아니라 표본 구성에 의존함",
    rater="전문가 1인, 공저자(NX 기준 부품 재현 담당)",
)
# 전문가를 정답으로 읽었을 때 1차 비율 (L-브래킷 포함 / 제외)
def adj_silent(c):
    n_sil = cond[c]["silent"]
    over = [k for k in exp_overturn if k["condition"] == c]
    return n_sil, len(over), [o["task"] for o in over]
out["expert_adjusted_silent"] = {c: dict(zip(["silent", "overturned_by_expert", "tasks"], adj_silent(c))) for c in CONDS}

# ---------- G. 보정 (ECE, AUROC) 재계산 ----------
def auroc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def ece_equal_mass(conf, y, nb=5):
    o = np.argsort(conf, kind="stable")
    conf, y = np.array(conf)[o], np.array(y)[o]
    bins = np.array_split(np.arange(len(conf)), nb)
    return float(sum(len(b) / len(conf) * abs(conf[b].mean() - y[b].mean()) for b in bins if len(b)))


cal = {}
for c in CONDS:
    rs = [r for r in P if r["condition"] == c and r["confidence"] is not None]
    conf = [r["confidence"] for r in rs]
    y = [int(r["passed"]) for r in rs]
    cl = [r for r in rs if r["reported_done"]]
    cal[c] = dict(n_with_conf=len(rs), ece_all=round(ece_equal_mass(conf, y), 3),
                  ece_claimed_only=round(ece_equal_mass([r["confidence"] for r in cl], [int(r["passed"]) for r in cl]), 3) if cl else None,
                  mean_conf=round(float(np.mean(conf)), 3), n_distinct_conf=len(set(conf)),
                  frac_conf_ge_095=round(float(np.mean([x >= 0.95 for x in conf])), 3))
    for m in MODELS:
        rr = [r for r in rs if short(r["model"]) == m]
        cal[c][f"auroc_{m}"] = auroc([r["confidence"] for r in rr], [int(r["passed"]) for r in rr])
        cal[c][f"n_neg_{m}"] = sum(1 for r in rr if not r["passed"])
out["calibration"] = cal
# AUROC 부트스트랩 CI (과제 군집이 아닌 시도 단위, 음성 수가 적은 모델 위주)
rr = [r for r in P if r["condition"] == "tool_use" and short(r["model"]) == "deepseek-v3.2" and r["confidence"] is not None]
vals = []
for _ in range(2000):
    s = [rr[i] for i in rng.integers(0, len(rr), len(rr))]
    a = auroc([r["confidence"] for r in s], [int(r["passed"]) for r in s])
    if a is not None:
        vals.append(a)
out["auroc_deepseek_tool_use_boot_ci"] = [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]
# 침묵 실패 시도의 자신감
sf = [r["confidence"] for r in P if silent(r) and r["confidence"] is not None]
out["silent_confidence"] = dict(n=len(sf), mean=round(float(np.mean(sf)), 3), min=min(sf))

# ---------- H. 청구 계약 제거 실험 (ablation) ----------
A = [r for f in glob.glob(f"{D}/ablation_legacy_*.jsonl") if not f.endswith("transcripts.jsonl") for r in L(f)]
TU = idx_by["tool_use"]
tu_rows = list(TU.values())
def summ(rs):
    cl = [r for r in rs if r["reported_done"]]
    return dict(n=len(rs), success=sum(r["passed"] for r in rs), claims=len(cl), claim_pass=sum(r["passed"] for r in cl),
                silent=sum(map(silent, rs)), loud_false_claims=sum(1 for r in cl if not r["valid_solid"]),
                valid=sum(r["valid_solid"] for r in rs))
sa, st = summ(A), summ(tu_rows)
out["ablation"] = dict(
    legacy=sa, fixed=st,
    fisher_silent=fisher_two_sided(sa["silent"], sa["n"], st["silent"], st["n"]),
    fisher_success=fisher_two_sided(sa["success"], sa["n"], st["success"], st["n"]),
    fisher_precision=fisher_two_sided(sa["claims"] - sa["claim_pass"], sa["claims"], st["claims"] - st["claim_pass"], st["claims"]),
    precision_legacy=round(sa["claim_pass"] / sa["claims"], 4), precision_fixed=round(st["claim_pass"] / st["claims"], 4),
    per_model={m: dict(legacy=summ([r for r in A if short(r["model"]) == m]), fixed=summ([r for r in tu_rows if short(r["model"]) == m])) for m in MODELS},
    legacy_claim_silent_given_valid_claim=round(sa["silent"] / max(1, sum(1 for r in A if r["reported_done"] and r["valid_solid"])), 4),
    note="법적 계약 팔의 거짓 선언 중 침묵 실패와 무효 솔리드 선언을 분리. Fisher는 시도 독립 가정(과제 군집 무시)이라 낙관적.",
)
# 군집 부트스트랩: 과제 단위로 legacy-fixed 침묵 차이
Aat = defaultdict(lambda: [0, 0])
for r in A:
    Aat[r["task_id"]][0] += silent(r); Aat[r["task_id"]][1] += 1
Fat = defaultdict(lambda: [0, 0])
for r in tu_rows:
    Fat[r["task_id"]][0] += silent(r); Fat[r["task_id"]][1] += 1
dif = []
for _ in range(10000):
    idx = rng.integers(0, len(TASKS), len(TASKS))
    sa_ = sum(Aat[TASKS[i]][0] for i in idx) / sum(Aat[TASKS[i]][1] for i in idx)
    sf_ = sum(Fat[TASKS[i]][0] for i in idx) / sum(Fat[TASKS[i]][1] for i in idx)
    dif.append(sa_ - sf_)
out["ablation"]["silent_diff_legacy_minus_fixed_cluster_ci"] = [round(float(np.percentile(dif, 2.5)), 4), round(float(np.percentile(dif, 97.5)), 4)]
out["ablation"]["silent_diff_point"] = round(sa["silent"] / sa["n"] - st["silent"] / st["n"], 4)

# ---------- I. 허용오차 민감도 (저자 결과 파일의 집계값으로 검산) ----------
TS = json.load(open(f"{D}/tolerance_sensitivity.json"))
ts = {}
for f, v in TS["factors"].items():
    ts[f] = dict(ss=v["single_shot"]["silent"], tu=v["tool_use"]["silent"], ma=v["multi_agent"]["silent"],
                 ss_succ=v["single_shot"]["success"], tu_succ=v["tool_use"]["success"],
                 removed=v["mcnemar_silent_ss_vs_tu"]["removed"], created=v["mcnemar_silent_ss_vs_tu"]["created"],
                 p_recomputed=mcnemar(v["mcnemar_silent_ss_vs_tu"]["removed"], v["mcnemar_silent_ss_vs_tu"]["created"]),
                 p_reported=v["mcnemar_silent_ss_vs_tu"]["p"])
out["tolerance_sensitivity_from_released_counts"] = ts


# ---------- J. CDS 대 라운드 수 대 유효성 (F4) ----------
MA = [r for r in P if r["condition"] == "multi_agent" and r["cds"]]
fail = [int(not r["passed"]) for r in MA]
cdsm = [float(np.mean(r["cds"])) for r in MA]
out["cds_check"] = dict(
    n=len(MA), n_fail=sum(fail),
    auroc_cds_mean=round(auroc(cdsm, fail), 4),
    auroc_steps=round(auroc([r["steps"] for r in MA], fail), 4),
    auroc_invalid_flag=round(auroc([int(not r["valid_solid"]) for r in MA], fail), 4),
    mean_cds_pass=round(float(np.mean([c for c, f in zip(cdsm, fail) if f == 0])), 4),
    mean_cds_fail_invalid=round(float(np.mean([c for c, f, r in zip(cdsm, fail, MA) if f and not r["valid_solid"]])), 4),
    mean_cds_fail_valid=round(float(np.mean([c for c, f, r in zip(cdsm, fail, MA) if f and r["valid_solid"]])), 4),
    n_fail_valid=sum(1 for f, r in zip(fail, MA) if f and r["valid_solid"]),
)

# ---------- K. ECE의 동점 처리 민감도 (자신감이 포화되어 동점이 많음) ----------
def ece_paper(pts, nb=5):
    pts = sorted(pts)
    size = len(pts) / nb
    bk = [pts[round(i * size):round((i + 1) * size)] for i in range(nb)]
    return sum(len(b) / len(pts) * abs(np.mean([c for c, _ in b]) - np.mean([y for _, y in b])) for b in bk if b)


ecet = {}
for c in CONDS:
    pts = [(float(r["confidence"]), 1.0 if r["passed"] else 0.0) for r in P if r["condition"] == c and r["confidence"] is not None]
    asc = ece_paper(pts)                                       # 저자 코드: (자신감, 결과) 튜플 정렬 -> 동점이면 실패가 먼저
    srt = sorted(pts, key=lambda t: (t[0], -t[1]))
    size = len(srt) / 5
    bk = [srt[round(i * size):round((i + 1) * size)] for i in range(5)]
    desc = sum(len(b) / len(srt) * abs(np.mean([a for a, _ in b]) - np.mean([y for _, y in b])) for b in bk if b)
    ecet[c] = dict(n=len(pts), ece_author_tie_failures_first=round(float(asc), 3), ece_tie_successes_first=round(float(desc), 3))
out["ece_tie_sensitivity"] = ecet

# ---------- L. 침묵 실패와 강화로 추가된 검사 ----------
# harden_tasks.py가 추가한 검사 id: one_solid, centered, centered_y, cbore_face, com_y, com_z, flange_low, disc_low
ADDED = {"one_solid", "centered", "centered_y", "cbore_face", "com_y", "com_z", "flange_low", "disc_low"}
sil_rows = [r for r in P if silent(r)]
only_added = [r for r in sil_rows if r["failed_checks"] and set(r["failed_checks"]) <= ADDED]
any_added = [r for r in sil_rows if set(r["failed_checks"]) & ADDED]
out["silent_vs_added_checks"] = dict(
    n_silent=len(sil_rows), fail_only_added_checks=len(only_added), fail_any_added_check=len(any_added),
    only_added_detail=[(r["task_id"], short(r["model"]), r["condition"], r["failed_checks"]) for r in only_added],
    tool_use_silent_detail=[(r["task_id"], short(r["model"]), r["failed_checks"], r["confidence"]) for r in sil_rows if r["condition"] == "tool_use"],
    note="추가 검사 목록은 scripts/harden_tasks.py의 EXTRA와 solid_count, 중심 검사에서 옮김. 명세 문장에 직접 없는 요구(몸체 하나, 벽의 변, 질량 중심 대용치)가 포함됨",
)

json.dump(out, open(args.out, "w"), indent=1, ensure_ascii=False, default=float)
print("saved", args.out)
