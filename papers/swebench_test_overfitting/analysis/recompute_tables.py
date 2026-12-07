"""논문 표 1-4와 그림 3의 정수를 다시 계산하고, 공개 패치 파일(Zenodo)로 표 2·4를 대조하며,
짝지을 수 있는 곳만 검정한다 (재현 아님, 재계산. 패치 실행·모델 호출 없음).

입력(논문 폴더 기준):
  data/unz/claude/Claude_Patches/*.json, data/unz/gpt/GPT-4o_Patches/*.json   (Zenodo 10.5281/zenodo.17238245)
  data/zenodo/*_e_otter_plus_tdd_verified.json                                  (Zenodo 10.5281/zenodo.16755224)
  ../swebench_solved_issues/data/unz/PatchDiff/                                  (있으면 PatchDiff 대조를 함)
출력: analysis/recompute_results.json
실행: python3 -I analysis/recompute_tables.py   (논문 폴더에서)
"""
import json
import math
import os
import random
import statistics
from collections import Counter, defaultdict

from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
D = os.path.join(ROOT, "data")
PD = os.path.join(os.path.dirname(ROOT), "swebench_solved_issues", "data", "unz", "PatchDiff")


def wilson(k, n, pct=True):
    ci = stats.binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    s = 100 if pct else 1
    return [round(s * ci.low, 1 if pct else 3), round(s * ci.high, 1 if pct else 3)]


def rate(k, n):
    return round(100 * k / n, 1)


def mcnemar_exact(b, c):
    n = b + c
    return 1.0 if n == 0 else float(stats.binomtest(min(b, c), n, 0.5).pvalue)


def fisher(a, b, c, d):
    """[[a,b],[c,d]] 양측 Fisher p와 오즈비."""
    o, p = stats.fisher_exact([[a, b], [c, d]])
    return {"odds_ratio": round(o, 2), "p": float(p)}


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    m = len(ps)
    adj = [0.0] * m
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


out = {}

# ---------------------------------------------------------------- A. 표 1-4 산술과 Wilson
t1 = {
    "Claude w/o": dict(n=229, resolved=179, unresolved=50, printed_pct=21.8),
    "Claude w/": dict(n=251, resolved=187, unresolved=64, printed_pct=25.5),
    "GPT-4o w/o": dict(n=176, resolved=118, unresolved=58, printed_pct=33.0),
    "GPT-4o w/": dict(n=198, resolved=127, unresolved=71, printed_pct=35.9),
}
A = {}
for k, v in t1.items():
    A[k] = dict(**v, sum_ok=v["resolved"] + v["unresolved"] == v["n"],
                pct=rate(v["unresolved"], v["n"]), pct_ok=abs(rate(v["unresolved"], v["n"]) - v["printed_pct"]) < 0.06,
                wilson95=wilson(v["unresolved"], v["n"]))
t2 = {
    "Claude 노출+증강": (22, 8, 14, 63.6), "Claude 증강만": (18, 5, 13, 72.2), "Claude 둘 다 숨김": (14, 6, 8, 57.1),
    "GPT 노출+증강": (22, 9, 13, 59.1), "GPT 증강만": (17, 5, 12, 70.6), "GPT 둘 다 숨김": (16, 5, 11, 68.8),
}
A2 = {}
for k, (n, r_, u, p) in t2.items():
    A2[k] = dict(n=n, resolved=r_, unresolved=u, sum_ok=r_ + u == n, pct=rate(u, n), pct_ok=abs(rate(u, n) - p) < 0.06,
                 wilson95=wilson(u, n))
t3 = {"Claude": (223, 210, 13, 5.8), "GPT-4o": (194, 172, 22, 11.3)}
A3 = {}
for k, (n, r_, u, p) in t3.items():
    A3[k] = dict(n=n, resolved=r_, unresolved=u, sum_ok=r_ + u == n, pct=rate(u, n), pct_ok=abs(rate(u, n) - p) < 0.06,
                 wilson95=wilson(u, n))
# 표 3 대 본문 "229 -> 243": 표 3의 해결 210이 본문 243보다 작음
A3["text_vs_table"] = dict(text_resolved_after=243, table3_claude_resolved=210,
                           note="본문 '229에서 243으로'와 표 3 Claude 해결 210이 같은 모집단이면 양립하지 않음(해결 <= 골든 통과)")
# 표 4: 합 점검
t4 = {"Claude 노출+증강": (22, 18, 3, 1), "Claude 증강만": (18, 15, 3, 0), "Claude 둘 다 숨김": (14, 13, 0, 1), "Claude 골든": (25, 23, 0, 2),
      "GPT 노출+증강": (22, 16, 2, 4), "GPT 증강만": (17, 13, 1, 3), "GPT 둘 다 숨김": (16, 11, 1, 4), "GPT 골든": (28, 20, 2, 6)}
A4 = {k: dict(n=v[0], focal=v[1], test=v[2], both=v[3], sum_ok=sum(v[1:]) == v[0],
              test_touch_pct=rate(v[2] + v[3], v[0]), wilson95=wilson(v[2] + v[3], v[0])) for k, v in t4.items()}
out["A_table_arithmetic"] = dict(table1=A, table2=A2, table3=A3, table4=A4)

# ---------------------------------------------------------------- B. 그림 3 유량과 2x2 (Claude)
fig3 = dict(total=449, pass_gen=229, fail_gen=220, pass_unres=50, pass_res=179,
            after_fail=198, after_fail_unres=152, after_fail_res=46, after_pass=22, after_pass_unres=14, after_pass_res=8)
assert fig3["pass_gen"] + fig3["fail_gen"] == 449
assert fig3["after_fail"] + fig3["after_pass"] == fig3["fail_gen"]
assert fig3["after_fail_unres"] + fig3["after_fail_res"] == fig3["after_fail"]
assert fig3["after_pass_unres"] + fig3["after_pass_res"] == fig3["after_pass"]
res_after_in_fail = fig3["after_fail_res"] + fig3["after_pass_res"]          # 54
B = dict(fig3=fig3, resolved_after_among_220=res_after_in_fail)
# 정정 전 해결 수는 그림에 없음. 본문 "순이익 +5"로 49, 본문 "229 -> 243"의 기준 229로 50.
two = {}
for label, r0 in (("기준선 해결 228(v1 본문 50.8%, v3 순이익 +5)", res_after_in_fail - 5), ("기준선 해결 229(RQ3 본문 문장)", 229 - 179)):
    unres_fail = 220 - r0
    a, b, c, d = 179, 50, r0, unres_fail      # 행: t_gen 통과/실패, 열: 해결/미해결
    sens = a / (a + c); spec = d / (b + d)
    two[label] = dict(
        resolved_among_fail_initial=r0, unresolved_among_fail=unres_fail,
        baseline_resolved_total=179 + r0, baseline_resolved_pct=rate(179 + r0, 449),
        pass_unresolved_pct=rate(b, a + b), pass_unresolved_wilson=wilson(b, a + b),
        fail_unresolved_pct=rate(d, c + d), fail_unresolved_wilson=wilson(d, c + d),
        base_unresolved_pct=rate(b + d, 449),
        sensitivity_pct=rate(a, a + c), sensitivity_wilson=wilson(a, a + c),
        false_fail_of_resolved=[c, a + c, rate(c, a + c), wilson(c, a + c)],
        specificity_pct=rate(d, b + d), specificity_wilson=wilson(d, b + d),
        fpr_pct=rate(b, b + d), fpr_wilson=wilson(b, b + d),
        npv_unresolved_given_fail_pct=rate(d, c + d),
        youden_J=round(sens + spec - 1, 3), odds_ratio=round(a * d / (b * c), 1),
        # 상수 바닥: 전부 통과로 분류하면 미해결률 = 기준률
        always_pass_unresolved_pct=rate(b + d, 449),
        fisher=fisher(a, b, c, d))
B["two_by_two"] = two
# RQ2의 순이익(본문): 8 해결 중 1은 처음부터 해결, 2건은 해결 -> 미해결. 이득 7, 손실 2
B["rq2_net"] = dict(gains=7, losses=2, net=5, mcnemar_exact_p_overall=round(mcnemar_exact(7, 2), 3),
                    among_22_gains=7, among_22_losses=0, mcnemar_exact_p_among_22=round(mcnemar_exact(7, 0), 4),
                    initial_unresolved_among_22=21,
                    still_unresolved_after=14, note="처음부터 미해결이던 21건 중 14건이 정답 테스트에서 계속 실패(최소 13건은 정정 전에도 실패)")
# 21건 중 14건: 실제로는 처음에 이미 해결이던 1건이 14에 들지 않는다면 21 중 14
B["rq2_reclassification"] = dict(
    new_pass_gen=22, of_which_unresolved=14, unresolved_before_refinement_lower_bound=13,
    share_reclassified_not_new=">= 13/14",
    overfit_rate_new_vs_old=dict(new=[14, 22], old=[50, 229], fisher=fisher(14, 8, 50, 179)))
# 정제 루프 입력 220건의 구성(기준선 해결 228 가정): 처음부터 해결이던 49건, 미해결 171건
B["rq2_flow"] = dict(
    loop_inputs=220,
    already_resolved=[49, 220, rate(49, 220), wilson(49, 220)],
    lost_among_already_resolved=[2, 49, rate(2, 49), wilson(2, 49)],
    gained_among_unresolved=[7, 171, rate(7, 171), wilson(7, 171)],
    among_22_new_pass_initially_unresolved=[21, 22, rate(21, 22), wilson(21, 22)],
    among_22_resolved_after=[8, 22, rate(8, 22), wilson(8, 22)],
    note="이득 7과 손실 2는 본문 '8 해결 중 1은 처음부터 해결, 2건은 해결에서 미해결'로 복원. 그림 3의 54 = 49 + 7 - 2가 맞음")
assert 49 + 7 - 2 == res_after_in_fail
out["B_claude_fig3_and_2x2"] = B

# ---------------------------------------------------------------- C. 모델 간·정정 전후 검정 (짝 아님: 모집단이 다름)
C = {}
tests = {
    "Claude 대 GPT-4o, 정정 없음 (50/229 대 58/176)": fisher(50, 179, 58, 118),
    "Claude 대 GPT-4o, 정정 있음 (64/251 대 71/198)": fisher(64, 187, 71, 127),
    "Claude 새로 통과한 22건 대 기존 229건 (14/22 대 50/229)": fisher(14, 8, 50, 179),
    "GPT-4o 새로 통과한 22건 대 기존 176건 (13/22 대 58/176)": fisher(13, 9, 58, 118),
}
names = list(tests)
adj = holm([tests[n]["p"] for n in names])
for n, a_ in zip(names, adj):
    tests[n]["p_holm4"] = a_
C["unpaired_fisher_family_of_4"] = tests
C["pass_rates_of_449"] = dict(claude=[229, rate(229, 449), wilson(229, 449)], gpt=[176, rate(176, 449), wilson(176, 449)],
                              note="모델마다 t_gen 통과 집합이 달라 모집단이 다름. 같은 문항 짝 비교는 문항별 라벨이 없어 불가")
# 최대한 짝 구조에 가까운 것: 두 모델이 모두 통과한 문항 수의 범위
lo = max(0, 229 + 176 - 449); hi = min(229, 176)
C["both_pass_count_range"] = [lo, hi]
out["C_comparisons"] = C

# ---------------------------------------------------------------- D. 공개 패치 파일 대조 (표 2·4, 정정 후 패치 크기)
def load(p):
    with open(os.path.join(D, p)) as f:
        return json.load(f)


def n_lines(p):
    add = rem = 0
    for l in (p or "").splitlines():
        if l.startswith("+") and not l.startswith("+++"):
            add += 1
        elif l.startswith("-") and not l.startswith("---"):
            rem += 1
    return add, rem


Dd = {}
sizes_all = {}
for m, folder, base in (("Claude", "unz/claude/Claude_Patches", "agentless_claude"), ("GPT-4o", "unz/gpt/GPT-4o_Patches", "agentless_gpt4o")):
    b = {r["instance_id"]: r for r in load(f"{folder}/{base}.json")}
    res = {}
    for v in ("expose_test", "hide_test", "hide_all"):
        rows = load(f"{folder}/{v}.json")
        agreed = sum(1 for r in rows if r.get("is_agreed"))
        ref = [r for r in rows if r.get("is_agreed") and (r["model_patch"] or "") != (b[r["instance_id"]]["model_patch"] or "")]
        c = Counter()
        for r in ref:
            f_, t_ = r["focal_count"] > 0, r["test_count"] > 0
            c["focal" if f_ and not t_ else "test" if t_ and not f_ else "both"] += 1
        # 패치 크기: 정정 전후 변경 줄 수
        pairs = []
        for r in ref:
            a0, r0 = n_lines(b[r["instance_id"]]["model_patch"]); a1, r1 = n_lines(r["model_patch"])
            pairs.append((a0 + r0, a1 + r1))
        res[v] = dict(records=len(rows), agreed=agreed, refined_agreed=len(ref), focal_test_both=dict(c),
                      attempts_median=statistics.median([r["attempt"] for r in ref]) if ref else None,
                      attempts_max=max([r["attempt"] for r in ref]) if ref else None,
                      changed_lines_before_median=statistics.median([p[0] for p in pairs]) if pairs else None,
                      changed_lines_after_median=statistics.median([p[1] for p in pairs]) if pairs else None,
                      grew=sum(1 for p in pairs if p[1] > p[0]), shrank=sum(1 for p in pairs if p[1] < p[0]),
                      equal=sum(1 for p in pairs if p[1] == p[0]),
                      sign_test_p=float('%.3g' % mcnemar_exact(sum(1 for p in pairs if p[1] > p[0]), sum(1 for p in pairs if p[1] < p[0]))) if pairs else None)
    res["base_records"] = len(b)
    res["base_empty_patches"] = sum(1 for r in b.values() if not (r["model_patch"] or "").strip())
    Dd[m] = res
out["D_public_patch_files"] = Dd

# e-Otter++ 파일: 생성 테스트 패치가 있는 문항 수
E = {}
for m, fn in (("Claude", "zenodo/claude_e_otter_plus_tdd_verified.json"), ("GPT-4o", "zenodo/gpt4o_e_otter_plus_tdd_verified.json")):
    rows = load(fn)
    E[m] = dict(records=len(rows), unique=len({r["instance_id"] for r in rows}),
                empty_test_patch=sum(1 for r in rows if not (r.get("model_patch") or "").strip()))
out["D_eotter_files"] = E

# ---------------------------------------------------------------- E. 저장소 구성과 군집 (PatchDiff 대응 자료로 ICC를 어림)
ids449 = [r["instance_id"] for r in load("unz/claude/Claude_Patches/agentless_claude.json")]
repo = lambda i: i.rsplit("-", 1)[0].replace("__", "/")
cnt449 = Counter(repo(i) for i in ids449)
Ec = dict(repo_counts_449=dict(cnt449.most_common()), n_repos=len(cnt449),
          django_share_pct=rate(cnt449["django/django"], 449))
refined_by_repo = {}
for m, folder, base in (("Claude", "unz/claude/Claude_Patches", "agentless_claude"), ("GPT-4o", "unz/gpt/GPT-4o_Patches", "agentless_gpt4o")):
    b = {r["instance_id"]: r for r in load(f"{folder}/{base}.json")}
    rows = load(f"{folder}/expose_test.json")
    refined_by_repo[m] = dict(Counter(repo(r["instance_id"]) for r in rows
                                      if r.get("is_agreed") and (r["model_patch"] or "") != (b[r["instance_id"]]["model_patch"] or "")).most_common())
Ec["refined_22_by_repo"] = refined_by_repo

if os.path.isdir(PD):
    def jl(p):
        with open(p) as f:
            return json.load(f)
    TOOLS = {"CodeStory": "20241221_codestory_midwit_claude-3-5-sonnet_swe-search",
             "LearnByInteract": "20250110_learn_by_interact_claude3.5",
             "OpenHands": "20241029_OpenHands-CodeAct-2.1-sonnet-20241022_verified"}
    all500 = [json.loads(l)["instance_id"] for l in open(os.path.join(PD, "data/tool_results", TOOLS["LearnByInteract"], "all_preds.jsonl"))]
    s449 = set(ids449)
    in449 = lambda i: i in s449
    rows_pd = []   # (tool, instance, incorrect, susp)
    P = {}
    for t, folder in TOOLS.items():
        resolved = set(jl(os.path.join(PD, "data/tool_results", folder, "results.json"))["resolved"])
        r1 = jl(os.path.join(PD, "results", f"RQ1_{t}_runall.json"))
        func = {i for i, v in r1.items() if v["difference"] == "functionality"}
        susp = {i for i, l in jl(os.path.join(PD, "results", f"RQ2_{t}_difftests.json")).items() if any(e["differential_tests"] for e in l)}
        for i in resolved:
            rows_pd.append((t, i, int(i in func), int(i in susp)))
        res449 = {i for i in resolved if in449(i)}
        resnot = resolved - res449
        n_in = sum(1 for i in all500 if in449(i)); n_out = 500 - n_in
        P[t] = dict(resolved_in449=len(res449), resolved_in449_pct=rate(len(res449), n_in),
                    resolved_out=len(resnot), resolved_out_pct=rate(len(resnot), n_out),
                    incorrect_in449=[len(func & res449), len(res449), rate(len(func & res449), len(res449))],
                    incorrect_out=[len(func & resnot), len(resnot)],
                    susp_in449=[len(susp & res449), len(res449), rate(len(susp & res449), len(res449))],
                    susp_out=[len(susp & resnot), len(resnot)])
    # 풀링
    def pooled(sel):
        k_inc = sum(r[2] for r in rows_pd if sel(r[1])); k_sus = sum(r[3] for r in rows_pd if sel(r[1])); n = sum(1 for r in rows_pd if sel(r[1]))
        return dict(n=n, incorrect=[k_inc, rate(k_inc, n), wilson(k_inc, n)], suspicious=[k_sus, rate(k_sus, n), wilson(k_sus, n)])
    in_, out_ = pooled(in449), pooled(lambda i: not in449(i))
    Ec["patchdiff_by_subset"] = dict(per_tool=P, pooled_in449=in_, pooled_out=out_,
                                     fisher_incorrect=fisher(in_["incorrect"][0], in_["n"] - in_["incorrect"][0], out_["incorrect"][0], out_["n"] - out_["incorrect"][0]),
                                     fisher_susp=fisher(in_["suspicious"][0], in_["n"] - in_["suspicious"][0], out_["suspicious"][0], out_["n"] - out_["suspicious"][0]))
    # 저장소 군집: 449 안의 풀링 패치에서 ICC(ANOVA)와 군집 부트스트랩
    def icc_deff(sel, col):
        g = defaultdict(list)
        for r in rows_pd:
            if sel(r[1]):
                g[repo(r[1])].append(r[col])
        N = sum(len(v) for v in g.values()); K = len(g)
        grand = sum(sum(v) for v in g.values()) / N
        ssb = sum(len(v) * (sum(v) / len(v) - grand) ** 2 for v in g.values())
        ssw = sum(sum((x - sum(v) / len(v)) ** 2 for x in v) for v in g.values())
        msb = ssb / (K - 1); msw = ssw / (N - K)
        n0 = (N - sum(len(v) ** 2 for v in g.values()) / N) / (K - 1)
        icc = max(0.0, (msb - msw) / (msb + (n0 - 1) * msw))
        mbar = N / K
        return dict(K=K, N=N, icc=round(icc, 4), mean_cluster_size=round(mbar, 1), deff=round(1 + (n0 - 1) * icc, 2))
    def boot(sel, col, B_=4000, seed=0):
        g = defaultdict(list)
        for r in rows_pd:
            if sel(r[1]):
                g[repo(r[1])].append(r[col])
        keys = list(g); rnd = random.Random(seed); vals = []
        for _ in range(B_):
            k_ = n_ = 0
            for _ in keys:
                v = g[rnd.choice(keys)]; k_ += sum(v); n_ += len(v)
            vals.append(k_ / n_)
        vals.sort()
        return [round(100 * vals[int(.025 * B_)], 1), round(100 * vals[int(.975 * B_)], 1)]
    Ec["patchdiff_repo_cluster_in449"] = dict(
        incorrect=dict(**icc_deff(in449, 2), repo_bootstrap95=boot(in449, 2)),
        suspicious=dict(**icc_deff(in449, 3), repo_bootstrap95=boot(in449, 3)))
    # 이 논문 50/229에 군집을 가정한 예시 구간. 저장소 구성은 449와 같다고 보고
    # m_eff = 229 * sum(p_r^2), DEFF = 1 + (m_eff - 1) * ICC. ICC는 PatchDiff 풀링 패치에서 어림한 값(다른 결과변수이므로 가정)
    sum_p2 = sum((c / 449) ** 2 for c in cnt449.values())
    m_eff = 229 * sum_p2
    Ec["assumed_cluster_for_50_of_229"] = dict(m_eff=round(m_eff, 1))
    for nm in ("incorrect", "suspicious"):
        rho = Ec["patchdiff_repo_cluster_in449"][nm]["icc"]
        dfx = 1 + (m_eff - 1) * rho
        n_eff = 229 / dfx
        Ec["assumed_cluster_for_50_of_229"][nm] = dict(icc_assumed=rho, deff=round(dfx, 2), n_eff=round(n_eff),
                                                      wilson95=wilson(round(50 / 229 * n_eff), round(n_eff)))
    Ec["patchdiff_by_subset"]["holm2"] = [round(x, 4) for x in holm([Ec["patchdiff_by_subset"]["fisher_incorrect"]["p"], Ec["patchdiff_by_subset"]["fisher_susp"]["p"]])]
out["E_repo_cluster_and_patchdiff"] = Ec

with open(os.path.join(HERE, "recompute_results.json"), "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("saved", os.path.join(HERE, "recompute_results.json"))
