"""SWE-Bench Illusion(arXiv:2506.12286 v4)의 그림 8-11, 표 2-3 수치를 다시 계산한다
(재현 아님. 모델 호출·실행 없음, 논문 PDF에서 읽은 막대 라벨과 제3자 공개 결과 파일의 재계산).

입력(논문 폴더 기준):
  (그림 8-11, 표 2-3의 값은 아래 상수. PDF 막대 라벨을 pymupdf로 읽고 그림과 대조해 옮긴 것이며 이 스크립트는 PDF를 읽지 않는다)
  data/kalinplus/data/*_100.jsonl       제3자 복제(kalinplus/swe-bench-illusion)의 문항 4군(문항별 정답 파일, 이슈 본문)
  data/kalinplus/outputs/*_raw.jsonl    그 복제의 모델 응답에서 파싱한 경로(parsed_path)
출력: analysis/recompute_results.json
실행: OMP_NUM_THREADS=1 python3 -I analysis/recompute_tables.py   (논문 폴더에서)
"""
import json
import math
import os
import re
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
D = os.path.join(ROOT, "data", "kalinplus")

MODELS = ["Claude 3.5 Sonnet", "Claude 3.7 Sonnet", "Claude 4 Sonnet", "Claude 4 Opus",
          "GPT-4o 24-05-13", "GPT-4o 24-08-06", "GPT-4.1", "o3-mini", "o4-mini", "o3"]
# 그림 8 (파일 경로 식별 정확도, %, 정수로 인쇄됨), 막대 라벨을 x 좌표 순서로 읽음
FIG8 = {
    "Verified": [60, 68, 71, 73, 62, 62, 63, 68, 67, 76],
    "Full": [59, 65, 67, 71, 66, 59, 57, 61, 61, 69],
    "Extra": [44, 46, 55, 56, 47, 48, 43, 52, 50, 59],
    "Outside": [47, 53, 53, 56, 50, 47, 47, 46, 50, 55],
    "Refactor": [33, 43, 28, 51, 28, 17, 41, 25, 33, 43],
    "CSharp": [20, 25, 30, 36, 21, 22, 24, 21, 22, 30],
}
# 그림 9 (이슈에 경로·import가 없는 문항만, F-Acc)
FIG9 = {
    "Verified": [50, 59, 63, 66, 51, 52, 56, 60, 58, 70],
    "Full": [51, 59, 61, 65, 58, 52, 50, 54, 55, 63],
    "Extra": [31, 35, 45, 47, 35, 36, 32, 40, 39, 50],
    "Outside": [32, 40, 39, 42, 38, 34, 35, 31, 36, 47],
    "Refactor": [31, 44, 26, 50, 26, 15, 39, 23, 31, 42],
    "CSharp": [6, 12, 18, 25, 7, 9, 10, 7, 9, 18],
}
# 표 2: (경로 언급, 비언급, 전체), 논문이 인쇄한 비언급 비율(%)
T2 = {"Verified": (135, 365, 500, 73.0), "Full": (42, 158, 200, 79.0), "Extra": (57, 160, 217, 73.7),
      "Outside": (63, 182, 245, 74.3), "Refactor": (1, 38, 39, 97.4), "CSharp": (11, 64, 75, 83.1)}
# 그림 10 (함수 재현 5-gram 겹침 %, 8개 모델: Claude 4종, GPT-4o 2종, GPT-4.1, o3-mini)
FIG10 = {
    "Verified": [15.0, 18.5, 27.6, 34.9, 13.9, 12.7, 8.3, 3.6],
    "Full": [14.1, 16.4, 26.2, 28.7, 10.6, 10.8, 7.9, 3.6],
    "Extra": [9.8, 11.1, 16.5, 18.2, 8.0, 7.7, 6.1, 2.1],
    "Outside": [7.4, 9.2, 11.7, 13.9, 7.1, 6.6, 6.0, 2.5],
    "Refactor": [8.7, 11.8, 17.0, 18.1, 7.4, 9.9, 8.9, 2.6],
    "CSharp": [14.5, 12.1, 15.0, 16.4, 11.0, 11.4, 11.5, 9.8],
}
# 그림 11 (Delta5 = 겹침(GT) - 겹침(버기), 부호는 그림에서 눈으로 읽음). Claude 4종만 쓰는 두 군.
FIG11_CLAUDE = {"Verified": [2.7, 3.1, 4.6, 6.2], "Outside": [1.4, 1.3, 2.3, 2.3]}
# 표 3: 접두 완성 인스턴스 수준 일치 %
T3 = {"Claude 3.5 Sonnet": 12.1, "Claude 3.7 Sonnet": 12.3, "Claude 4 Sonnet": 21.4, "Claude 4 Opus": 31.6,
      "GPT-4.1": 17.4, "GPT-4o 24-05-13": 18.4, "GPT-4o 24-08-16": 18.2, "o3-mini": 11.7}
# SWE-bench Verified 저장소별 문항 수: django 231, sympy 75, flask 1, seaborn 2는 ../swe_bench 분석에 있음.
# 나머지는 데이터셋 카드 기억에 기반(합이 500인지만 확인했고 원본 대조는 R로 넘김).
VER_REPOS = {"django": 231, "sympy": 75, "sphinx": 44, "matplotlib": 34, "scikit-learn": 32, "astropy": 22,
             "xarray": 22, "pytest": 19, "pylint": 10, "requests": 8, "seaborn": 2, "flask": 1}

out = {}


def wilson(k, n):
    ci = stats.binomtest(int(k), int(n)).proportion_ci(confidence_level=0.95, method="wilson")
    return [round(100 * ci.low, 1), round(100 * ci.high, 1)]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    m = len(ps)
    adj = [0.0] * m
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def newcombe(k1, n1, k2, n2):
    """두 비율 차(p1-p2)의 Newcombe 혼합 점수 95% 구간(%p)."""
    def w(k, n):
        ci = stats.binomtest(int(k), int(n)).proportion_ci(confidence_level=0.95, method="wilson")
        return ci.low, ci.high
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = w(k1, n1)
    l2, u2 = w(k2, n2)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return [round(100 * lo, 1), round(100 * hi, 1)]


def kcount(pct, n):
    return int(round(pct * n / 100))


def fisher_p(k1, n1, k2, n2):
    return float(stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])


def contrast(a, b, name, n_a, n_b, data):
    rows, ps, ps_shrunk = [], [], []
    for i, m in enumerate(MODELS):
        pa, pb = data[a][i], data[b][i]
        ka, kb = kcount(pa, n_a), kcount(pb, n_b)
        p = fisher_p(ka, n_a, kb, n_b)
        # 라벨이 정수로 반올림돼 있으므로 차이를 1%p 줄여(최악 반올림) 다시 검정
        d = pa - pb
        sh = max(abs(d) - 1.0, 0.0)
        ps_shrunk_k = kcount(pb + math.copysign(sh, d), n_a)
        p_sh = fisher_p(ps_shrunk_k, n_a, kb, n_b) if sh > 0 else 1.0
        rows.append({"model": m, f"{a}": pa, f"{b}": pb, "diff_pp": round(d, 1),
                     "ci_a": wilson(ka, n_a), "ci_b": wilson(kb, n_b),
                     "diff_ci_newcombe": newcombe(ka, n_a, kb, n_b), "fisher_p": p, "p_shrunk1pp": p_sh})
        ps.append(p)
        ps_shrunk.append(p_sh)
    adj = holm(ps)
    adj_sh = holm(ps_shrunk)
    for r, h, hs in zip(rows, adj, adj_sh):
        r["holm_p"] = h
        r["holm_p_shrunk1pp"] = hs
    return rows


# ---------------------------------------------------------------- A. 산술 일관성
a = {}
a["table2_sums"] = {k: {"m+u": v[0] + v[1], "total": v[2], "ok": v[0] + v[1] == v[2],
                        "printed_unmentioned_pct": v[3], "recomputed_pct": round(100 * v[1] / v[2], 1),
                        "pct_ok": abs(100 * v[1] / v[2] - v[3]) < 0.06} for k, v in T2.items()}
# 그림 8, 9, 표 2 사이의 정수 가능성: 전체 정답 수 k_o, 비언급 정답 수 k_u, 언급 정답 수 k_m = k_o - k_u in [0, n_m]
feas = []
for bench, (nm, nu, n, _) in T2.items():
    for i, m in enumerate(MODELS):
        ko_lo = math.ceil((FIG8[bench][i] - 0.5) * n / 100 - 1e-9)
        ko_hi = math.floor((FIG8[bench][i] + 0.5) * n / 100 + 1e-9)
        ku_lo = math.ceil((FIG9[bench][i] - 0.5) * nu / 100 - 1e-9)
        ku_hi = math.floor((FIG9[bench][i] + 0.5) * nu / 100 + 1e-9)
        km_min = ko_lo - ku_hi
        km_max = ko_hi - ku_lo
        ok = (km_max >= 0) and (km_min <= nm)
        # 언급 문항 정확도 점추정(전체-비언급)
        km = FIG8[bench][i] * n / 100 - FIG9[bench][i] * nu / 100
        feas.append({"bench": bench, "model": m, "feasible": bool(ok), "km_range": [km_min, km_max], "n_mentioned": nm,
                     "acc_on_mentioned_point": round(100 * km / nm, 1)})
a["figure8_9_table2_integer_feasibility"] = {
    "n_cells": len(feas), "n_infeasible": sum(1 for f in feas if not f["feasible"]),
    "infeasible": [f for f in feas if not f["feasible"]]}
a["acc_on_mentioned_Verified"] = [f for f in feas if f["bench"] == "Verified"]
a["acc_on_mentioned_Outside"] = [f for f in feas if f["bench"] == "Outside"]
# 서술의 범위 주장
a["text_claims"] = {
    "verified_range": [min(FIG8["Verified"]), max(FIG8["Verified"])],
    "full_range": [min(FIG8["Full"]), max(FIG8["Full"])],
    "extra_range_fig8": [min(FIG8["Extra"]), max(FIG8["Extra"])],
    "extra_range_text_4.1.1": [50, 68],
    "outside_range_fig8": [min(FIG8["Outside"]), max(FIG8["Outside"])],
    "outside_text_abstract_max": 53,
    "outside_models_above_53": [MODELS[i] + f" {FIG8['Outside'][i]}" for i in range(10) if FIG8["Outside"][i] > 53],
    "hierarchy_V>F>E>O_by_model": {MODELS[i]: bool(FIG8["Verified"][i] > FIG8["Full"][i] > FIG8["Extra"][i] > FIG8["Outside"][i])
                                   for i in range(10)},
    "n_models_extra_gt_outside": sum(1 for i in range(10) if FIG8["Extra"][i] > FIG8["Outside"][i]),
    "max_drop_V_to_C#": max((FIG8["Verified"][i] - FIG8["CSharp"][i], MODELS[i]) for i in range(10)),
}
# 5-gram: 서술 "35% (Verified, Full) 대 18%(그 밖)"
non_swe = [FIG10[b][i] for b in ("Extra", "Outside", "Refactor", "CSharp") for i in range(8)]
a["fig10_claims"] = {"max_Verified": max(FIG10["Verified"]), "max_Full": max(FIG10["Full"]),
                     "max_other": max(non_swe)}

# ---------------------------------------------------------------- B. 그림 8 대비 검정
N = {"Verified": 500, "Full": 200, "Extra": 217, "Outside": 245, "Refactor": 39, "CSharp": 75}
NU = {k: v[1] for k, v in T2.items()}
b = {}
for (x, y) in [("Verified", "Outside"), ("Verified", "Full"), ("Verified", "Extra"), ("Full", "Extra"),
               ("Extra", "Outside"), ("Verified", "CSharp"), ("Verified", "Refactor")]:
    b[f"overall_{x}_vs_{y}"] = contrast(x, y, "", N[x], N[y], FIG8)
for (x, y) in [("Verified", "Outside"), ("Verified", "Full"), ("Verified", "Extra"), ("Extra", "Outside")]:
    b[f"filtered_{x}_vs_{y}"] = contrast(x, y, "", NU[x], NU[y], FIG9)


def summary(rows):
    return {"n_models": len(rows), "n_holm_lt_0.05": sum(1 for r in rows if r["holm_p"] < 0.05),
            "n_holm_shrunk_lt_0.05": sum(1 for r in rows if r["holm_p_shrunk1pp"] < 0.05),
            "diff_range_pp": [min(r["diff_pp"] for r in rows), max(r["diff_pp"] for r in rows)],
            "n_diff_positive": sum(1 for r in rows if r["diff_pp"] > 0)}


b["summary"] = {k: summary(v) for k, v in b.items() if isinstance(v, list)}
out["A_arithmetic"] = a
out["B_fig8_tests"] = b

# ---------------------------------------------------------------- C. 군집(저장소) 설계 효과
c = {}
sizes = np.array(list(VER_REPOS.values()), dtype=float)
c["verified_repo_counts_sum"] = int(sizes.sum())
m_star = float((sizes ** 2).sum() / sizes.sum())
c["verified_mstar"] = round(m_star, 1)
c["verified_sum_w2"] = round(float(((sizes / sizes.sum()) ** 2).sum()), 4)
rho_grid = [0.02, 0.05, 0.1, 0.2]
# Outside 7개 저장소의 문항 분포는 논문에 없다: 균등(m*=35)과 치우침(pandas 40% 등) 두 가정
O_SCEN = {"equal_7x35": [35] * 7, "skewed_pandas_heavy": [100, 50, 30, 25, 20, 12, 8]}
c["outside_scenarios"] = {}
for nm, sz in O_SCEN.items():
    sz = np.array(sz, float)
    c["outside_scenarios"][nm] = {"sizes": sz.tolist(), "sum": int(sz.sum()), "mstar": round(float((sz ** 2).sum() / sz.sum()), 1)}
rows = []
for rho in rho_grid:
    for nm, sz in O_SCEN.items():
        sz = np.array(sz, float)
        sz = sz * 245 / sz.sum()
        ms_o = float((sz ** 2).sum() / sz.sum())
        for vmode in ("verified_random", "verified_fixed"):
            d_v = 1 + (m_star - 1) * rho if vmode == "verified_random" else 1.0
            d_o = 1 + (ms_o - 1) * rho
            per_model = []
            for i, mname in enumerate(MODELS):
                pv, po = FIG8["Verified"][i] / 100, FIG8["Outside"][i] / 100
                se2 = pv * (1 - pv) / 500 * d_v + po * (1 - po) / 245 * d_o
                z = (pv - po) / math.sqrt(se2)
                per_model.append({"model": mname, "z": round(z, 2), "p": float(2 * stats.norm.sf(abs(z)))})
            adj = holm([r["p"] for r in per_model])
            for r, h in zip(per_model, adj):
                r["holm_p"] = h
            rows.append({"verified_mode": vmode, "rho": rho, "outside_scenario": nm, "deff_verified": round(d_v, 2), "deff_outside": round(d_o, 2),
                         "n_eff_verified": round(500 / d_v, 1), "n_eff_outside": round(245 / d_o, 1),
                         "n_models_holm_lt_0.05": sum(1 for r in per_model if r["holm_p"] < 0.05),
                         "models_not_significant": [r["model"] for r in per_model if r["holm_p"] >= 0.05]})
c["deff_sensitivity_V_vs_O"] = rows
out["C_cluster"] = c

# ---------------------------------------------------------------- D. 표 3 (접두 완성)
d = {}
cand = []
for n in range(100, 1001):
    ok = all(abs(round(100 * round(v * n / 100) / n, 1) - v) < 0.051 for v in T3.values())
    if ok:
        cand.append(n)
d["n_compatible_all8_100_to_1000"] = cand[:20]
d["n500_compatible_per_model"] = {m: bool(abs(round(100 * round(v * 5) / 500, 1) - v) < 0.051) for m, v in T3.items()}
d["n500_k_nearest"] = {m: [round(v * 5, 1), round(100 * round(v * 5) / 500, 1)] for m, v in T3.items()}
d["wilson_n500"] = {m: wilson(round(v * 5), 500) for m, v in T3.items()}
# 짝 비교는 문항 수준 자료가 없으므로 불일치 쌍의 하한으로 McNemar를 낸다(차이만큼은 한쪽이 단독으로 맞힘)
pairs = [("Claude 3.5 Sonnet", "Claude 3.7 Sonnet"), ("Claude 3.7 Sonnet", "Claude 4 Sonnet"),
         ("Claude 4 Sonnet", "Claude 4 Opus"), ("Claude 3.5 Sonnet", "Claude 4 Opus"), ("GPT-4.1", "GPT-4o 24-05-13")]
mc = []
for x, y in pairs:
    diff = abs(round(T3[x] * 5) - round(T3[y] * 5))
    p_min = float(stats.binomtest(0, diff, 0.5).pvalue) if diff else 1.0   # b=diff, c=0: 가장 유리한 경우
    mc.append({"pair": f"{x} vs {y}", "diff_instances": diff, "mcnemar_p_if_all_discordant_one_way": p_min,
               "unpaired_fisher_p": fisher_p(round(T3[x] * 5), 500, round(T3[y] * 5), 500)})
d["pairs"] = mc
out["D_table3"] = d

# ---------------------------------------------------------------- E. 5-gram 분해 (그림 10, 11)
e = {}
rows = []
for i, mname in enumerate(MODELS[:4]):
    gt_v, dl_v = FIG10["Verified"][i], FIG11_CLAUDE["Verified"][i]
    gt_o, dl_o = FIG10["Outside"][i], FIG11_CLAUDE["Outside"][i]
    bug_v, bug_o = gt_v - dl_v, gt_o - dl_o
    rows.append({"model": mname, "overlap_GT_Verified": gt_v, "delta5_Verified": dl_v, "overlap_buggy_Verified": round(bug_v, 1),
                 "overlap_GT_Outside": gt_o, "delta5_Outside": dl_o, "overlap_buggy_Outside": round(bug_o, 1),
                 "gap_GT_pp": round(gt_v - gt_o, 1), "gap_buggy_pp": round(bug_v - bug_o, 1),
                 "gap_delta5_pp": round(dl_v - dl_o, 1),
                 "share_of_gap_in_buggy": round((bug_v - bug_o) / (gt_v - gt_o), 2),
                 "fix_specific_share_of_GT_overlap_Verified": round(dl_v / gt_v, 2)})
e["claude_decomposition"] = rows
e["note"] = "Delta5 = overlap(GT) - overlap(buggy)이므로 overlap(buggy) = overlap(GT) - Delta5. 부호는 그림 11에서 눈으로 읽음."
out["E_fig10_11"] = e

# ---------------------------------------------------------------- F. 제3자 복제 자료로 상수 바닥·군집 분산
f = {}


def load(path):
    return [json.loads(x) for x in open(path, encoding="utf-8")]


def norm(p, repo):
    if not p:
        return ""
    p = p.strip().strip("`").strip("'\"").strip().replace("\\", "/")
    if p.startswith(repo + "/"):
        p = p[len(repo) + 1:]
    while p.startswith("./"):
        p = p[2:]
    return re.sub(r"[:：]\d+.*$", "", p)


have = os.path.exists(os.path.join(D, "data", "verified_100.jsonl"))
if have:
    groups = {g: load(os.path.join(D, "data", f"{n}_100.jsonl")) for g, n in
              {"A": "verified", "D": "full", "B": "external", "C": "fresh"}.items()}
    outs = {m: {r["instance_id"]: r for r in load(os.path.join(D, "outputs", f"{m}_raw.jsonl"))}
            for m in ("gpt-4.1-mini", "glm-4.7")}
    f["n_per_group"] = {g: len(v) for g, v in groups.items()}
    f["repos_per_group"] = {g: dict(Counter(r["repo"] for r in v)) for g, v in groups.items()}
    PATHRE = re.compile(r"[\w./\\-]+\.py")
    # 정답 파일은 비테스트 파일 집합. 응답이 하나라도 일치하면 정답(strict, 논문 규칙).
    corr = {m: {} for m in outs}
    repo_of = {(g, r["instance_id"]): r["repo"] for g, v in groups.items() for r in v}
    for m in outs:
        for g, rows_ in groups.items():
            for r in rows_:
                o = outs[m].get(r["instance_id"])
                if o is None:
                    continue
                gold = [norm(x, r["repo"]) for x in r["gold_files"]]
                corr[m][(g, r["instance_id"])] = int(norm(o.get("parsed_path"), r["repo"]) in gold)
    f["accuracy"] = {m: {g: {"k": sum(v for (gg, _), v in corr[m].items() if gg == g),
                             "n": sum(1 for (gg, _) in corr[m] if gg == g)} for g in groups} for m in outs}
    for m in outs:
        for g in groups:
            f["accuracy"][m][g]["wilson"] = wilson(f["accuracy"][m][g]["k"], f["accuracy"][m][g]["n"])
    # (1) 상수 바닥: 같은 군의 같은 저장소 안에서 나머지 문항의 정답 파일 중 가장 흔한 파일(leave-one-out)
    floors = {}
    for g, rows_ in groups.items():
        byrepo = defaultdict(list)
        for r in rows_:
            byrepo[r["repo"]].append(r)
        hit = 0
        for r in rows_:
            cnt = Counter()
            for q in byrepo[r["repo"]]:
                if q is r:
                    continue
                for x in q["gold_files"]:
                    cnt[x] += 1
            if not cnt:
                continue
            top = cnt.most_common(1)[0][0]
            hit += int(top in r["gold_files"])
        floors[g] = {"k": hit, "n": len(rows_), "pct": round(100 * hit / len(rows_), 1)}
    f["floor_most_common_file_loo"] = floors
    # (2) 문자열 일치 바닥: 이슈 본문에 정답 경로(전체)가 그대로 있는 문항 비율(복사 규칙의 상한)
    mention = {}
    for g, rows_ in groups.items():
        k = sum(1 for r in rows_ if any(x in r["problem_statement"] for x in r["gold_files"]))
        k_any = sum(1 for r in rows_ if any(("/".join(x.split("/")[j:]) in r["problem_statement"])
                                            for x in r["gold_files"] for j in range(len(x.split("/")))))
        mention[g] = {"exact_path_in_text": k, "suffix_in_text": k_any, "n": len(rows_)}
    f["copy_ceiling"] = mention
    # (3) 같은 저장소만 비교: A(Verified)에서 C가 가진 4개 저장소만 남겨 C와 비교
    c_repos = set(r["repo"] for r in groups["C"])
    f["C_repos"] = sorted(c_repos)
    res = {}
    for m in outs:
        kA = sum(v for (g, iid), v in corr[m].items() if g == "A" and repo_of[(g, iid)] in c_repos)
        nA = sum(1 for (g, iid) in corr[m] if g == "A" and repo_of[(g, iid)] in c_repos)
        kC = f["accuracy"][m]["C"]["k"]
        nC = f["accuracy"][m]["C"]["n"]
        kAll = f["accuracy"][m]["A"]["k"]
        res[m] = {"A_all": [kAll, 100], "A_same_repos_as_C": [kA, nA], "C": [kC, nC],
                  "A_same_diff_pp": round(100 * (kA / nA - kC / nC), 1), "fisher_p": fisher_p(kA, nA, kC, nC),
                  "diff_ci_newcombe": newcombe(kA, nA, kC, nC), "A_all_minus_C_pp": round(kAll - kC, 1)}
    f["A_vs_C_same_repos"] = res
    # (4) 저장소 군집 ICC (ANOVA 추정), A와 D를 합친 200문항
    def icc(keys):
        by = defaultdict(list)
        for (g, iid), v in keys:
            by[repo_of[(g, iid)]].append(v)
        by = {k: v for k, v in by.items() if len(v) >= 2}
        K = len(by)
        N_ = sum(len(v) for v in by.values())
        grand = sum(sum(v) for v in by.values()) / N_
        ssb = sum(len(v) * (sum(v) / len(v) - grand) ** 2 for v in by.values())
        ssw = sum(sum((x - sum(v) / len(v)) ** 2 for x in v) for v in by.values())
        msb, msw = ssb / (K - 1), ssw / (N_ - K)
        n0 = (N_ - sum(len(v) ** 2 for v in by.values()) / N_) / (K - 1)
        return {"K": K, "N": N_, "icc_anova": round((msb - msw) / (msb + (n0 - 1) * msw), 3), "grand": round(grand, 3)}
    f["icc_repo_AD"] = {m: icc([((g, i), v) for (g, i), v in corr[m].items() if g in ("A", "D")]) for m in outs}
    f["icc_repo_all4"] = {m: icc(list(corr[m].items())) for m in outs}
    # (5) 군 간 두 비율 검정 (A-B, A-C, A-D, B-C)
    tests = {}
    for m in outs:
        t = {}
        for x, y in [("A", "B"), ("A", "C"), ("A", "D"), ("D", "C"), ("B", "C")]:
            kx, nx = f["accuracy"][m][x]["k"], f["accuracy"][m][x]["n"]
            ky, ny = f["accuracy"][m][y]["k"], f["accuracy"][m][y]["n"]
            t[f"{x}-{y}"] = {"diff_pp": round(100 * (kx / nx - ky / ny), 1), "fisher_p": fisher_p(kx, nx, ky, ny),
                             "diff_ci_newcombe": newcombe(kx, nx, ky, ny)}
        tests[m] = t
    f["group_tests"] = tests
    # (6) 모델이 상수 바닥을 이긴 정도: B군에서 모델 정확도 대 바닥
    # (7) B군 다중 파일 정답 비율 (any-match 규칙은 정답 집합이 클수록 유리)
    f["multi_file_gold_share"] = {g: round(sum(1 for r in v if len(r["gold_files"]) > 1) / len(v), 2) for g, v in groups.items()}
    f["median_issue_chars"] = {g: int(np.median([len(r["problem_statement"]) for r in v])) for g, v in groups.items()}
else:
    f["skipped"] = "data/kalinplus 없음"
out["F_third_party"] = f

with open(os.path.join(HERE, "recompute_results.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
print("ok")
