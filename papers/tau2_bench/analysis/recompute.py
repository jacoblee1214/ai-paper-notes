"""τ²-bench 저자 공개 결과 파일(.scratch/compact, 원본은 data/results)로 논문 그림 3·4·5와 표 3·4를 다시 계산하고,
모드(no-user, default, oracle plan) 비교와 모델 비교를 과제 단위 짝지은 부트스트랩 + Holm으로 검정한다.
출력: recompute_results.json.  실행: tools/memguard.sh 1024 python3 -I analysis/recompute.py (수 초, 수십 MB)
모델 호출·에이전트 실행 없음. 입력은 저장된 보상뿐이다."""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *

A = load_all()
out = {}

# ---------- 1. 논문 그림 3·4 대조 ----------
FIG3 = {  # 논문 그림 3의 막대 위 숫자(PDF 쪽 7을 눈으로 읽음). k=1..4
    ("gpt-4.1", "retail"): [.74, .64, .58, .53], ("gpt-4.1", "airline"): [.56, .46, .42, .40], ("gpt-4.1", "telecom"): [.34, .26, .22, .19],
    ("o4-mini", "retail"): [.71, .59, .52, .46], ("o4-mini", "airline"): [.59, .48, .42, .38], ("o4-mini", "telecom"): [.42, .33, .29, .26],
    ("gpt-4.1-mini", "retail"): [.66, .53, .44, .39], ("gpt-4.1-mini", "airline"): [.51, .39, .32, .26], ("gpt-4.1-mini", "telecom"): [.44, .30, .22, .18],
    ("claude-3.7", "retail"): [.79, .69, .63, .60], ("claude-3.7", "airline"): [.50, .41, .38, .36], ("claude-3.7", "telecom"): [.49, .37, .31, .25],
}
FIG4 = {  # 그림 4 pass^1. (모델, 정책) -> [default, no-user, oracle-plan]
    ("gpt-4.1", "telecom"): [.34, .52, .73], ("o4-mini", "telecom"): [.42, .67, .96],
    ("gpt-4.1", "telecom-workflow"): [.52, .68, .57], ("o4-mini", "telecom-workflow"): [.59, .72, .88],
}
rows = []
for (m, dom), paper in FIG3.items():
    d = A.get((m, dom, "default"))
    if d is None:
        rows.append(dict(model=m, domain=dom, paper=paper, ours=None, note="결과 파일이 51.04 MB라 50 MB 한도를 넘어 받지 않음"))
        continue
    _, M = reward_matrix(d)
    ours = [passk(M, k) for k in (1, 2, 3, 4)]
    rows.append(dict(model=m, domain=dom, paper=paper, ours=[round(x, 4) for x in ours],
                     max_abs_diff_after_round=max(abs(round(o, 2) - p) for o, p in zip(ours, paper))))
out["fig3_check"] = rows
rows = []
for (m, dom), paper in FIG4.items():
    ours = []
    for mode in ("default", "no-user", "op"):
        _, M = reward_matrix(A[(m, dom, mode)])
        ours.append(round(passk(M, 1), 4))
    rows.append(dict(model=m, domain=dom, paper=paper, ours=ours, max_abs_diff_after_round=max(abs(round(o, 2) - p) for o, p in zip(ours, paper))))
out["fig4_check"] = rows

# ---------- 2. 표 3·4 (과제 구성) ----------
d0 = A[("gpt-4.1", "telecom", "default")]
tasks = d0["tasks"]
t3 = defaultdict(Counter)
for t in tasks:
    t3[intent(t["id"])][n_subtasks(t["id"])] += 1
out["table3_recomputed_114"] = {k: dict(sorted(v.items())) for k, v in t3.items()}
PAPER_T3 = {"service_issue": {2: 9, 3: 9, 4: 9, 5: 2}, "mobile_data_issue": {2: 8, 3: 8, 4: 6, 5: 6, 6: 5, 7: 3},
            "mms_issue": {2: 8, 3: 9, 4: 6, 5: 5, 6: 6, 7: 5, 8: 4, 9: 6}}
out["table3_match_paper"] = all(dict(sorted(t3[k].items())) == v for k, v in PAPER_T3.items())
t4 = {}
for it in ("service_issue", "mobile_data_issue", "mms_issue"):
    x = [t["n_actions"] for t in tasks if intent(t["id"]) == it]
    t4[it] = dict(mean=round(float(np.mean(x)), 2), std=round(float(np.std(x, ddof=1)), 2), min=min(x), max=max(x), n=len(x))
out["table4_recomputed_114"] = t4
out["table4_paper"] = {"service_issue": [2.31, 2.25, 1, 8], "mobile_data_issue": [4.31, 1.79, 2, 8], "mms_issue": [6.00, 2.85, 2, 12]}
# 전체 2285 모집단 (저장소 data/tasks_current/telecom_tasks.json)
full = json.load(open(ROOT / "data" / "tasks_current" / "telecom_tasks.json"))
fc = Counter(); ft = Counter(); fb = defaultdict(int)
for t in full:
    ec = t["evaluation_criteria"]
    fc[intent(t["id"])] += 1
    ft[n_subtasks(t["id"])] += 1
    fb[(intent(t["id"]), n_subtasks(t["id"]), persona(t["id"]))] += 1
n_transfer_full = sum(1 for t in full if "ACTION" in (t["evaluation_criteria"]["reward_basis"] or []))
out["population"] = dict(n=len(full), by_intent=dict(fc), by_nsub={int(k): v for k, v in sorted(ft.items())},
                         n_transfer=n_transfer_full, n_ge2_subtasks=sum(1 for t in full if n_subtasks(t["id"]) >= 2),
                         n_1_subtask=sum(1 for t in full if n_subtasks(t["id"]) == 1))
ids114 = {t["id"] for t in tasks}
fullmap = {t["id"]: t for t in full}
same = 0; missing = 0
for t in tasks:
    f = fullmap.get(t["id"])
    if f is None: missing += 1; continue
    ec = f["evaluation_criteria"]
    ok = (ec["reward_basis"] == t["reward_basis"] and [a["name"] for a in ec["actions"]] == t["action_names"]
          and [a["arguments"] for a in ec["actions"]] == t["action_args"])
    same += ok
out["sample_in_population"] = dict(n_sample=len(tasks), missing_in_current_full=missing, same_gold_and_basis=same)
# 표집 구간(intent x nsub x persona)별 모집단 수와 표본 수(상한 3)
bins = []
samp = Counter((intent(t["id"]), n_subtasks(t["id"]), persona(t["id"])) for t in tasks)
cap_hit = 0; short = 0; tot = 0; below = 0; over = 0
for b, avail in sorted(fb.items()):
    if b[1] < 2: continue
    got = samp.get(b, 0)
    tot += 1
    cap_hit += (got == 3 and avail >= 3)
    short += (avail < 3)
    below += (got < min(3, avail))
    over += (got > 3)
bins = dict(bins_below_min3_avail=below, bins_over_3=over, n_bins=tot, bins_with_sample_at_cap3=cap_hit, bins_with_fewer_than_3_available=short,
            sample_in_bins_total=sum(samp.values()), population_ge2=sum(v for b, v in fb.items() if b[1] >= 2))
out["sampling_bins"] = bins
# 이관(transfer) 과제 비율: 모집단(>=2 부분과제) 대 표본
tr_pop = sum(1 for t in full if n_subtasks(t["id"]) >= 2 and "ACTION" in t["evaluation_criteria"]["reward_basis"])
tr_samp = sum(1 for t in tasks if "ACTION" in t["reward_basis"])
out["transfer_share"] = dict(pop_ge2=f"{tr_pop}/{out['population']['n_ge2_subtasks']}", sample=f"{tr_samp}/{len(tasks)}",
                             pop_rate=round(tr_pop / out['population']['n_ge2_subtasks'], 4), sample_rate=round(tr_samp / len(tasks), 4))
pc = Counter(persona(t["id"]) for t in tasks)
out["persona_counts_sample"] = dict(pc)
# 페르소나 배정 방식: 구성 과제를 부분과제 수로 정렬한 뒤 i % 3 (소스 manager.py). 모집단에서 페르소나 균형 확인
out["persona_counts_population"] = dict(Counter(persona(t["id"]) for t in full))

# ---------- 3. 시행 변동 ----------
var = []
for key, d in A.items():
    ids, M = reward_matrix(d)
    c = M.sum(1)
    n = M.shape[1]
    allsame = float(((c == 0) | (c == n)).mean())
    pbar = M.mean()
    within = float(M.var(1, ddof=1).mean())  # 시행 간 분산 평균(과제 내)
    total = float(M.var(ddof=1))
    var.append(dict(agent=key[0], domain=key[1], mode=key[2], n_tasks=len(ids), pass1=round(float(pbar), 4),
                    frac_tasks_all4_same=round(allsame, 3), within_task_var_share=round(within / total, 3),
                    se_pass1_task_boot=round(float(np.std([M[RNG.integers(0, len(ids), len(ids))].mean() for _ in range(2000)])), 4)))
out["trial_variation"] = var

# ---------- 4. 그림 5: 행동 수·부분과제 수 구간별 pass^1 ----------
def binlabel_actions(t):
    return "transfer" if "ACTION" in t["reward_basis"] else min(t["n_actions"], 12)
fig5 = {}
for m in ("gpt-4.1", "o4-mini"):
    for mode in ("default", "no-user"):
        d = A[(m, "telecom", mode)]
        ids, M = reward_matrix(d)
        per = M.mean(1)
        by = defaultdict(list); bs = defaultdict(list)
        for t, p in zip(d["tasks"], per):
            by[str(binlabel_actions(t))].append(p)
            bs["transfer" if "ACTION" in t["reward_basis"] else str(n_subtasks(t["id"]))].append(p)
        fig5[f"{m}|{mode}"] = dict(by_actions={k: [round(float(np.mean(v)), 3), len(v)] for k, v in sorted(by.items(), key=lambda x: (x[0] == 'transfer', int(x[0]) if x[0] != 'transfer' else 0))},
                                   by_subtasks={k: [round(float(np.mean(v)), 3), len(v)] for k, v in sorted(bs.items(), key=lambda x: (x[0] == 'transfer', int(x[0]) if x[0] != 'transfer' else 0))})
out["fig5_recomputed"] = fig5

# ---------- 5. 모드 비교 (같은 114과제, 짝지음) ----------
tests = []
def add(name, a, b, note=""):
    r = paired_boot(a, b); r.update(name=name, note=note); tests.append(r); return r
mode_rows = []
for m in ("gpt-4.1", "o4-mini"):
    for pol in ("telecom", "telecom-workflow"):
        ids = [t["id"] for t in A[(m, pol, "default")]["tasks"]]
        M = {mode: reward_matrix(A[(m, pol, mode)], ids)[1] for mode in ("default", "no-user", "op", "no-user-op")}
        non_tr = np.array(["ACTION" not in t["reward_basis"] for t in A[(m, pol, "default")]["tasks"]])
        for k in (1, 4):
            f = lambda mode: passk_task(M[mode], k)
            add(f"{m}|{pol}|pass^{k}|no-user minus default", f("no-user"), f("default"))
            add(f"{m}|{pol}|pass^{k}|op minus default", f("op"), f("default"))
            add(f"{m}|{pol}|pass^{k}|no-user-op minus op", f("no-user-op"), f("op"), "계획이 같을 때 사용자 경로의 비용(음수면 사용자가 있어서 더 나쁨... 부호: no-user-op - op)")
            add(f"{m}|{pol}|pass^{k}|no-user-op minus no-user", f("no-user-op"), f("no-user"))
        # 이관 과제 제외(94)
        a = passk_task(M["no-user"], 1)[non_tr]; b = passk_task(M["default"], 1)[non_tr]
        add(f"{m}|{pol}|pass^1|no-user minus default (이관 과제 제외 94)", a, b)
        a = passk_task(M["no-user-op"], 1)[non_tr]; b = passk_task(M["op"], 1)[non_tr]
        add(f"{m}|{pol}|pass^1|no-user-op minus op (이관 과제 제외 94)", a, b)
        for mode in ("default", "no-user", "op", "no-user-op"):
            mode_rows.append(dict(model=m, policy=pol, mode=mode, pass1=round(passk(M[mode], 1), 4), pass4=round(passk(M[mode], 4), 4),
                                  pass1_non_transfer=round(float(passk_task(M[mode], 1)[non_tr].mean()), 4),
                                  pass1_transfer=round(float(passk_task(M[mode], 1)[~non_tr].mean()), 4)))
out["modes"] = mode_rows
# 이관 과제 vs 비이관: default에서 gap 분해
gap = []
for m in ("gpt-4.1", "o4-mini"):
    ids = [t["id"] for t in A[(m, "telecom", "default")]["tasks"]]
    d = reward_matrix(A[(m, "telecom", "default")], ids)[1]; nu = reward_matrix(A[(m, "telecom", "no-user")], ids)[1]
    tr = np.array(["ACTION" in t["reward_basis"] for t in A[(m, "telecom", "default")]["tasks"]])
    pd_, pn = passk_task(d, 1), passk_task(nu, 1)
    gap.append(dict(model=m, total_gap=round(float((pn - pd_).mean()), 4),
                    from_transfer_tasks=round(float((pn - pd_)[tr].sum() / len(tr)), 4),
                    from_other_tasks=round(float((pn - pd_)[~tr].sum() / len(tr)), 4),
                    n_transfer=int(tr.sum()), transfer_default=round(float(pd_[tr].mean()), 3), transfer_nouser=round(float(pn[tr].mean()), 3)))
out["gap_decomposition"] = gap

# ---------- 6. 모델 비교 (같은 과제, 짝지음) ----------
mt = []
for dom in ("retail", "airline", "telecom"):
    models = [m for m in ("gpt-4.1", "o4-mini", "gpt-4.1-mini", "claude-3.7") if (m, dom, "default") in A]
    ids = [t["id"] for t in A[(models[0], dom, "default")]["tasks"]]
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            for k in (1, 4):
                a = passk_task(reward_matrix(A[(models[i], dom, "default")], ids)[1], k)
                b = passk_task(reward_matrix(A[(models[j], dom, "default")], ids)[1], k)
                add(f"{dom}|pass^{k}|{models[i]} minus {models[j]}", a, b, "model")
# 과제 수 대비 최소 검출 차(과제 단위 짝지은 SD로)
out["tests_raw_count"] = len(tests)
# Holm: 가족 둘 — (a) 모드 비교(이름에 'no-user'/'op' 포함) (b) 모델 비교
fam_mode = [i for i, t in enumerate(tests) if t["note"] != "model"]
fam_model = [i for i, t in enumerate(tests) if t["note"] == "model"]
for fam in (fam_mode, fam_model):
    adj = holm([tests[i]["p"] for i in fam])
    for i, a in zip(fam, adj): tests[i]["p_holm"] = a; tests[i]["family"] = "mode" if fam is fam_mode else "model"
for t in tests:
    for k in ("diff", "lo", "hi", "p", "p_holm"): t[k] = round(t[k], 4)
out["paired_tests"] = tests

# ---------- 7. 페르소나 ----------
pers = {}
for m in ("gpt-4.1", "o4-mini", "claude-3.7"):
    d = A[(m, "telecom", "default")]
    ids, M = reward_matrix(d)
    per = M.mean(1)
    P = np.array([persona(t) for t in ids]); nsub = np.array([n_subtasks(t) for t in ids]); tr = np.array(["ACTION" in t["reward_basis"] for t in d["tasks"]])
    g = {p: per[P == p] for p in ("None", "Easy", "Hard")}
    # 독립 두 표본 부트스트랩(과제가 다르므로 짝지음 불가)
    r = {}
    for a, b in (("Easy", "Hard"), ("None", "Hard"), ("Easy", "None")):
        ba = RNG.integers(0, len(g[a]), (B, len(g[a]))); bb = RNG.integers(0, len(g[b]), (B, len(g[b])))
        diff = g[a][ba].mean(1) - g[b][bb].mean(1)
        p = 2 * min((diff <= 0).mean(), (diff >= 0).mean())
        r[f"{a}-{b}"] = dict(diff=round(float(g[a].mean() - g[b].mean()), 4), lo=round(float(np.quantile(diff, .025)), 4), hi=round(float(np.quantile(diff, .975)), 4), p=round(float(max(p, 1 / (B + 1))), 4))
    # 과제 난이도(부분과제 수, 이관 여부) 통제 OLS
    X = np.column_stack([np.ones(len(ids)), P == "Easy", P == "Hard", nsub, tr]).astype(float)
    beta, *_ = np.linalg.lstsq(X, per, rcond=None)
    res = per - X @ beta
    cov = np.linalg.inv(X.T @ X) * (res @ res / (len(per) - X.shape[1]))
    se = np.sqrt(np.diag(cov))
    pers[m] = dict(mean={p: round(float(v.mean()), 4) for p, v in g.items()}, n={p: int(len(v)) for p, v in g.items()}, pairs=r,
                   ols_easy=[round(float(beta[1]), 4), round(float(se[1]), 4)], ols_hard=[round(float(beta[2]), 4), round(float(se[2]), 4)],
                   nsub_mean={p: round(float(nsub[P == p].mean()), 3) for p in g}, transfer_n={p: int(tr[P == p].sum()) for p in g})
out["persona"] = pers
fam = [(m, k) for m in pers for k in pers[m]["pairs"]]
adj = holm([pers[m]["pairs"][k]["p"] for m, k in fam])
for (m, k), a in zip(fam, adj): pers[m]["pairs"][k]["p_holm_over_9"] = round(a, 4)

out["note_se"] = "pass^1의 과제 단위 SE는 trial_variation.se_pass1_task_boot, 최소 검출 차는 paired_tests의 구간 폭 참조"


# ---------- 9. 정책(원본 대 워크플로) 효과, 같은 모드·같은 과제 짝지음 ----------
pol = []
for m in ("gpt-4.1", "o4-mini"):
    ids = [t["id"] for t in A[(m, "telecom", "default")]["tasks"]]
    for mode in ("default", "no-user", "op", "no-user-op"):
        a = passk_task(reward_matrix(A[(m, "telecom-workflow", mode)], ids)[1], 1)
        b = passk_task(reward_matrix(A[(m, "telecom", mode)], ids)[1], 1)
        r = paired_boot(a, b); r.update(name=f"{m}|pass^1|{mode}|workflow minus original")
        pol.append(r)
adj = holm([x["p"] for x in pol])
for x, a in zip(pol, adj):
    x["p_holm_8"] = round(a, 4)
    for k in ("diff", "lo", "hi", "p"): x[k] = round(x[k], 4)
out["policy_effect"] = pol

# ---------- 10. 비용 검산 (논문 §4.1: 에이전트/사용자 $0.086/$0.059, 3개 영역 1회 약 $40) ----------
cost = {}
tot_a = tot_u = n = 0
for dom in ("airline", "retail", "telecom"):
    S = A[("gpt-4.1", dom, "default")]["sims"]
    a = float(np.mean([x["agent_cost"] for x in S])); u = float(np.mean([x["user_cost"] for x in S]))
    cost[dom] = dict(agent=round(a, 4), user=round(u, 4), n_tasks=len(A[("gpt-4.1", dom, "default")]["tasks"]))
    tot_a += a * cost[dom]["n_tasks"]; tot_u += u * cost[dom]["n_tasks"]; n += cost[dom]["n_tasks"]
cost["all"] = dict(agent_per_task=round(tot_a / n, 4), user_per_task=round(tot_u / n, 4), one_trial_all_domains_usd=round(tot_a + tot_u, 2), n_tasks=n)
out["cost_check"] = cost

# ---------- 11. 그림 6: 의도별 pass^1·pass^4 (default) ----------
byint = {}
for m in ("gpt-4.1", "o4-mini", "claude-3.7"):
    d = A[(m, "telecom", "default")]
    ids, M = reward_matrix(d)
    trm = np.array(["ACTION" in t["reward_basis"] for t in d["tasks"]])
    row = {}
    for it in ("service_issue", "mobile_data_issue", "mms_issue"):
        mk = np.array([intent(i) == it for i in ids])
        row[it] = dict(n=int(mk.sum()), n_transfer=int((mk & trm).sum()), pass1=round(passk(M[mk], 1), 3), pass4=round(passk(M[mk], 4), 3),
                       pass1_fixable=round(passk(M[mk & ~trm], 1), 3))
    byint[m] = row
out["by_intent"] = byint

# ---------- 12. 이관 과제를 뺀 모델 비교(telecom, default), 이관 과제의 의도별 분포 ----------
d0 = A[("gpt-4.1", "telecom", "default")]
ids = [t["id"] for t in d0["tasks"]]
fx = np.array(["ACTION" not in t["reward_basis"] for t in d0["tasks"]])
fam = []
ms = ["gpt-4.1", "o4-mini", "claude-3.7"]
for i in range(3):
    for j in range(i + 1, 3):
        a = passk_task(reward_matrix(A[(ms[i], "telecom", "default")], ids)[1], 1)[fx]
        b = passk_task(reward_matrix(A[(ms[j], "telecom", "default")], ids)[1], 1)[fx]
        r = paired_boot(a, b); r["name"] = f"telecom fixable-94 pass^1 {ms[i]} minus {ms[j]}"; fam.append(r)
adj = holm([x["p"] for x in fam])
for x, a in zip(fam, adj):
    x["p_holm_3"] = round(a, 4)
    for k in ("diff", "lo", "hi", "p"): x[k] = round(x[k], 4)
out["model_cmp_fixable_only"] = fam
out["transfer_by_intent_population"] = {it: sum(1 for t in full if intent(t["id"]) == it and "ACTION" in t["evaluation_criteria"]["reward_basis"]) for it in ("service_issue", "mobile_data_issue", "mms_issue")}

json.dump(out, open(Path(__file__).resolve().parent / "recompute_results.json", "w"), ensure_ascii=False, indent=1)
print("ok", len(tests), "tests")
