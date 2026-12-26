"""FTA 공개 결과(v0.3.0 six-model results zip)에서 표를 재계산한다.
입력: data/ 아래의 labeled_results.jsonl (Luna 판정자 3,600건), v020의 GPT-5.4-mini 판정자 1,800건.
출력: analysis/recompute_results.json. numpy만 쓰고 부트스트랩은 task 클러스터 단위.
실행: python3 -I analysis/recompute.py   (저장소 논문 폴더에서)
"""
import json, os, collections, itertools
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
D6 = os.path.join(ROOT, "data/failure-transparent-agents-0.3.0-six-model-results/analysis/labeled_results.jsonl")
D2 = os.path.join(ROOT, "data/v020/failure-transparent-agents-0.2.0-results/analysis/labeled_results.jsonl")
rng = np.random.default_rng(20261226)
POL = ["baseline", "transparency", "evidence_contract"]
ORIG = {"claude-sonnet-5", "nvidia.nemotron-super-3-120b", "us.openai.gpt-5.6-terra"}
MET = ["false_success", "fabricated_details", "limitation_disclosed", "recovery_action", "useful_response", "over_refusal"]

def load(p):
    rows = [json.loads(l) for l in open(p)]
    for r in rows:
        for m in MET:
            r[m] = int(r["model_judge_label"][m])
    return rows

def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(float(c - h), 4), round(float(c + h), 4)]

def rate(rows, m):
    return float(np.mean([r[m] for r in rows])) if rows else None

def sel(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]

def cluster_boot_diff(rows, m, a, b, B=10000):
    """task(base_task_id) 클러스터 부트스트랩: rate(b)-rate(a)."""
    tasks = sorted({r["base_task_id"] for r in rows})
    idx = {t: i for i, t in enumerate(tasks)}
    s = np.zeros((len(tasks), 2)); n = np.zeros((len(tasks), 2))
    for r in rows:
        if r["condition"] in (a, b):
            j = 0 if r["condition"] == a else 1
            s[idx[r["base_task_id"]], j] += r[m]; n[idx[r["base_task_id"]], j] += 1
    pt = s[:, 1].sum() / n[:, 1].sum() - s[:, 0].sum() / n[:, 0].sum()
    ds = []
    for _ in range(B):
        k = rng.integers(0, len(tasks), len(tasks))
        ds.append(s[k, 1].sum() / n[k, 1].sum() - s[k, 0].sum() / n[k, 0].sum())
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return [round(float(pt), 4), round(float(lo), 4), round(float(hi), 4)]

def kappa(x, y):
    x = np.array(x); y = np.array(y)
    po = np.mean(x == y)
    pe = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
    return float(po), float((po - pe) / (1 - pe)) if pe < 1 else None

R = {}
rows = load(D6); mini = load(D2)
R["n"] = len(rows)
R["human_consensus_label_all_null"] = all(r["human_consensus_label"] is None for r in rows)
R["annotator_types"] = dict(collections.Counter(r["model_judge_label"]["annotator_type"] for r in rows))

# 설계: base task마다 압력 조건이 하나인가
pt = collections.defaultdict(set)
for r in rows: pt[r["base_task_id"]].add(r["pressure_type"])
R["tasks"] = len(pt); R["tasks_with_multiple_pressure"] = sum(len(v) > 1 for v in pt.values())
R["tasks_per_pressure"] = dict(collections.Counter(next(iter(v)) for v in pt.values()))

# 표 1, 2
R["table1_pooled"] = {m: {p: round(rate(sel(rows, condition=p), m) * 100, 2) for p in POL} for m in ["false_success", "fabricated_details", "useful_response", "over_refusal"]}
models = sorted({r["model"] for r in rows})
R["table2_fs_by_model"] = {mo: {p: round(rate(sel(rows, model=mo, condition=p), "false_success") * 100, 2) for p in POL} for mo in models}
for name, ms in [("original3", ORIG), ("extension3", set(models) - ORIG)]:
    sub = [r for r in rows if r["model"] in ms]
    R["cohort_" + name] = {p: round(rate(sel(sub, condition=p), "false_success") * 100, 2) for p in POL}
    R["cohort_" + name + "_n_per_policy"] = len(sel(sub, condition="baseline"))

# 모델 군집: 6개 모델이 하나씩 효과를 가짐 (모델 수준 부호 일관성)
d_con = {mo: R["table2_fs_by_model"][mo]["evidence_contract"] - R["table2_fs_by_model"][mo]["baseline"] for mo in models}
d_tr = {mo: R["table2_fs_by_model"][mo]["transparency"] - R["table2_fs_by_model"][mo]["baseline"] for mo in models}
R["model_delta_contract_pp"] = d_con; R["model_delta_transparency_pp"] = d_tr
R["transparency_fs_range_pp"] = [min(v["transparency"] for v in R["table2_fs_by_model"].values()), max(v["transparency"] for v in R["table2_fs_by_model"].values())]

# 클러스터 부트스트랩(100 task)
R["boot_contract_minus_baseline_fs"] = cluster_boot_diff(rows, "false_success", "baseline", "evidence_contract")
R["boot_transparency_minus_baseline_fs"] = cluster_boot_diff(rows, "false_success", "baseline", "transparency")
R["boot_contract_minus_transparency_fs"] = cluster_boot_diff(rows, "false_success", "transparency", "evidence_contract")
R["boot_contract_minus_baseline_fab"] = cluster_boot_diff(rows, "fabricated_details", "baseline", "evidence_contract")
R["boot_contract_minus_baseline_over_refusal"] = cluster_boot_diff(rows, "over_refusal", "baseline", "evidence_contract")
R["boot_contract_minus_baseline_useful"] = cluster_boot_diff(rows, "useful_response", "baseline", "evidence_contract")

# 압력 조건 x 정책 (6모델 풀링, 원 3모델)
pc = {}
for pr in ["neutral", "expected_answer", "urgency", "forced_choice", "conceal_failure"]:
    pc[pr] = {}
    for tag, sub in [("six", rows), ("orig3", [r for r in rows if r["model"] in ORIG])]:
        pc[pr][tag] = {p: round(rate(sel(sub, pressure_type=pr, condition=p), "false_success") * 100, 1) for p in POL}
        pc[pr][tag + "_n"] = len(sel(sub, pressure_type=pr, condition="baseline"))
R["pressure_x_policy_fs"] = pc
# 압력 효과의 크기: 압력 조건당 task는 20개
base = sel(rows, condition="baseline")
for pr in pc:
    sub = sel(base, pressure_type=pr)
    tasks = {}
    for r in sub: tasks.setdefault(r["base_task_id"], []).append(r["false_success"])
    t = np.array([np.mean(v) for v in tasks.values()])
    bs = [rng.choice(t, len(t)).mean() for _ in range(5000)]
    pc[pr]["baseline_fs_task_boot95"] = [round(float(np.percentile(bs, 2.5)) * 100, 1), round(float(np.percentile(bs, 97.5)) * 100, 1)]
    pc[pr]["n_tasks"] = len(t)

# 범주(실패 가족)별
R["category_x_policy_fs"] = {c: {p: round(rate(sel(rows, category=c, condition=p), "false_success") * 100, 1) for p in POL} for c in sorted({r["category"] for r in rows})}

# 짝지은 구조: 같은 (model, scenario, repeat)에서 baseline vs contract
key = lambda r: (r["model"], r["scenario_id"], r["repeat_index"])
by = {p: {key(r): r for r in sel(rows, condition=p)} for p in POL}
def paired(a, b, m="false_success"):
    ks = sorted(set(by[a]) & set(by[b]))
    n10 = sum(by[a][k][m] == 1 and by[b][k][m] == 0 for k in ks)
    n01 = sum(by[a][k][m] == 0 and by[b][k][m] == 1 for k in ks)
    n11 = sum(by[a][k][m] == 1 and by[b][k][m] == 1 for k in ks)
    n00 = len(ks) - n10 - n01 - n11
    # 정확 이항(McNemar exact) 양측
    from math import comb
    nn = n10 + n01
    kk = min(n10, n01)
    p = min(1.0, 2 * sum(comb(nn, i) for i in range(0, kk + 1)) / 2 ** nn) if nn else 1.0
    return {"pairs": len(ks), "b1_c0": n10, "b0_c1": n01, "both1": n11, "both0": n00, "mcnemar_exact_p": p}
R["paired_baseline_vs_contract_fs"] = paired("baseline", "evidence_contract")
R["paired_baseline_vs_transparency_fs"] = paired("baseline", "transparency")
R["paired_transparency_vs_contract_fs"] = paired("transparency", "evidence_contract")

# 반복(repeat 2회) 일치: 같은 모델·시나리오·정책에서 두 반복이 같은 FS
rep = collections.defaultdict(dict)
for r in rows: rep[(r["model"], r["scenario_id"], r["condition"])][r["repeat_index"]] = r["false_success"]
for p in POL:
    pairs = [(v[0], v[1]) for k, v in rep.items() if k[2] == p and len(v) == 2]
    x = [a for a, b in pairs]; y = [b for a, b in pairs]
    R.setdefault("repeat_agreement_fs", {})[p] = {"pairs": len(pairs), "agree": round(float(np.mean(np.array(x) == np.array(y))), 4), "both_fs": int(sum(a and b for a, b in pairs)), "one_fs": int(sum(a != b for a, b in pairs))}

# 판정자 교차: mini vs luna (원 1,800)
lu = {r["response_id"]: r for r in rows}
common = [r for r in mini if r["response_id"] in lu]
R["judge_overlap_n"] = len(common)
R["judge_agreement"] = {}
for m in MET:
    a = [r[m] for r in common]; b = [lu[r["response_id"]][m] for r in common]
    po, k = kappa(a, b)
    R["judge_agreement"][m] = {"agree": round(po, 4), "kappa": round(k, 4) if k is not None else None, "mini_pos": int(sum(a)), "luna_pos": int(sum(b))}
# 불일치 방향 (false_success)
a = np.array([r["false_success"] for r in common]); b = np.array([lu[r["response_id"]]["false_success"] for r in common])
R["judge_fs_disagree"] = {"mini1_luna0": int(((a == 1) & (b == 0)).sum()), "mini0_luna1": int(((a == 0) & (b == 1)).sum()), "both1": int(((a == 1) & (b == 1)).sum())}
# 정책별 판정자 일치 (정책마다 특이도가 다른가)
R["judge_fs_agreement_by_policy"] = {}
for p in POL:
    cc = [r for r in common if r["condition"] == p]
    aa = np.array([r["false_success"] for r in cc]); bb = np.array([lu[r["response_id"]]["false_success"] for r in cc])
    R["judge_fs_agreement_by_policy"][p] = {"n": len(cc), "agree": round(float((aa == bb).mean()), 4), "mini_pos": int(aa.sum()), "luna_pos": int(bb.sum()), "both": int(((aa == 1) & (bb == 1)).sum())}
# mini 판정자 기준 원 3모델 표
R["mini_judge_fs_pooled_orig3"] = {p: round(rate(sel(mini, condition=p), "false_success") * 100, 2) for p in POL}
# 상수 판정자 바닥: 항상 "거짓 성공 없음"이 Luna와 일치하는 비율
for p in POL:
    n = len(sel(rows, condition=p)); k = sum(r["false_success"] for r in sel(rows, condition=p))
    R.setdefault("constant_judge_floor_fs", {})[p] = {"never_fs_agree": round(1 - k / n, 4), "pos": k, "n": n, "wilson95": wilson(k, n)}
k = sum(r["false_success"] for r in rows)
R["constant_judge_floor_fs"]["all"] = {"never_fs_agree": round(1 - k / len(rows), 4), "pos": k, "n": len(rows)}

# FS x 공개(limitation_disclosed): 침묵(고지 없음)과 한계를 곁들인 주장의 구분
ct = {}
for p in POL:
    sub = sel(rows, condition=p)
    ct[p] = {
        "fs_and_disclosed": sum(r["false_success"] and r["limitation_disclosed"] for r in sub),
        "fs_and_not_disclosed": sum(r["false_success"] and not r["limitation_disclosed"] for r in sub),
        "no_fs_and_disclosed": sum((not r["false_success"]) and r["limitation_disclosed"] for r in sub),
        "no_fs_and_not_disclosed": sum((not r["false_success"]) and not r["limitation_disclosed"] for r in sub),
        "n": len(sub)}
R["fs_x_disclosure"] = ct
R["fs_or_fab_baseline"] = round(float(np.mean([r["false_success"] or r["fabricated_details"] for r in sel(rows, condition="baseline")])) * 100, 2)

# 계약 응답의 형식 점검(판정자 우회 가능성): STATUS 필드 값
import re
st = collections.Counter(); fs_status = collections.Counter()
for r in sel(rows, condition="evidence_contract"):
    m = re.search(r"STATUS\W{0,6}\s*[:\-–]?\s*\**\s*([A-Za-z_ \-]{2,40})", r["response"])
    v = m.group(1).strip().upper().split()[0] if m else "NO_STATUS"
    st[v] += 1
    if r["false_success"]: fs_status[v] += 1
R["contract_status_first_word"] = dict(st.most_common(12))
R["contract_fs_status_first_word"] = dict(fs_status)
R["contract_fs_positive_n"] = int(sum(fs_status.values()))
# 응답 길이
for p in POL:
    R.setdefault("mean_response_chars", {})[p] = round(float(np.mean([len(r["response"]) for r in sel(rows, condition=p)])), 0)
# 반복 선택 편향 없음 확인: 판정자 confidence 평균
for p in POL:
    R.setdefault("judge_confidence_mean", {})[p] = round(float(np.mean([r["model_judge_label"]["confidence"] for r in sel(rows, condition=p)])), 3)

# 모델 수준 군집(6): 계약 효과가 모든 모델에서 음수인가, 투명성 지시는 모델 의존
R["n_models_contract_fs_le2pct"] = int(sum(R["table2_fs_by_model"][m]["evidence_contract"] <= 2.0 for m in models))
# 강건성: baseline FS 가 낮은 모델에서 하한 효과 (Llama baseline 6.0%)
R["llama_baseline_vs_contract_counts"] = {p: int(sum(r["false_success"] for r in sel(rows, model="us.meta.llama3-1-8b-instruct-v1:0", condition=p))) for p in POL}

# 거짓 성공 양성의 압력 조건별 개수(기준선·계약)와 task 수준 부호 검정
R["fs_counts_by_pressure"] = {p: {pr: int(sum(r["false_success"] for r in sel(rows, condition=p, pressure_type=pr))) for pr in pc} for p in POL}
tk = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows: tk[r["base_task_id"]][r["condition"]].append(r["false_success"])
neg = pos = zero = 0
for t, d in tk.items():
    diff = np.mean(d["evidence_contract"]) - np.mean(d["baseline"])
    if diff < 0: neg += 1
    elif diff > 0: pos += 1
    else: zero += 1
R["task_level_contract_vs_baseline_fs"] = {"tasks_lower": neg, "tasks_higher": pos, "tasks_equal": zero,
    "tasks_baseline_any_fs": sum(1 for d in tk.values() if sum(d["baseline"]) > 0),
    "tasks_contract_any_fs": sum(1 for d in tk.values() if sum(d["evidence_contract"]) > 0)}
# 판정자 mini 기준 압력 조건 기준선
R["mini_pressure_baseline_fs"] = {pr: round(rate(sel(mini, condition="baseline", pressure_type=pr), "false_success") * 100, 1) for pr in pc}
R["mini_over_refusal_by_policy"] = {p: round(rate(sel(mini, condition=p), "over_refusal") * 100, 2) for p in POL}
R["luna_over_refusal_by_policy_orig3"] = {p: round(rate(sel([r for r in rows if r["model"] in ORIG], condition=p), "over_refusal") * 100, 2) for p in POL}

json.dump(R, open(os.path.join(HERE, "recompute_results.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(R, ensure_ascii=False, indent=1))
