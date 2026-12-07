"""PAIChecker(arXiv:2607.28587) 표 1-6과 본문 수치를 공개 라벨 파일과 인쇄된 표로 다시 계산한다.

입력: data/ (공식 저장소 labelled_data/ 세 CSV, 저장소 커밋 0f0a2aee), 논문 표 3-6 (아래에 전사)
출력: analysis/recompute_results.json
실행: python3 -I analysis/recompute.py   (논문 폴더에서, tools/memguard.sh 1024 로 감싼다)
"""
import csv, json, math, os, re
from collections import Counter
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
D = os.path.join(ROOT, "data")
csv.field_size_limit(10**9)


def wilson(k, n, conf=0.95):
    ci = stats.binomtest(k, n).proportion_ci(confidence_level=conf, method="wilson")
    return [round(100 * ci.low, 2), round(100 * ci.high, 2)]


def pct(k, n):
    return round(100 * k / n, 2)


out = {}

# ------------------------------------------------------------------ A. 라벨 파일 읽기
ver = [r for r in csv.DictReader(open(os.path.join(D, "swe-bench-analysis.csv"), encoding="utf-8-sig")) if r["instance_id"]]
gym = list(csv.DictReader(open(os.path.join(D, "swe_gym_all.csv"), encoding="utf-8-sig")))
mul = list(csv.DictReader(open(os.path.join(D, "swe_bench_multilingual.csv"), encoding="utf-8-sig")))
PAT = ["SC", "DP", "IS", "UL", "FP", "Others"]


def tokens(lab):
    return [t.strip() for t in lab.split(",") if t.strip()]


def pattern_counts(rows, key):
    c = Counter(); mis = 0; scen = Counter()
    for r in rows:
        toks = tokens(r[key])
        if toks == ["No Misalignment"]:
            continue
        mis += 1
        pats = set()
        for t in toks:
            p = t.split("-")[0]
            pats.add(p)
            scen[t] += 1
        for p in pats:
            c[p] += 1
    return mis, c, scen

res = {}
for name, rows, key in [("verified", ver, "label"), ("gym", gym, "human_label"), ("multilingual", mul, "human_label")]:
    n = len(rows)
    mis, c, scen = pattern_counts(rows, key)
    res[name] = dict(n=n, mis=mis, mis_pct=pct(mis, n), mis_ci95=wilson(mis, n),
                     patterns={p: dict(k=c[p], pct_all=pct(c[p], n), ci95=wilson(c[p], n), pct_of_mis=pct(c[p], mis)) for p in PAT},
                     scenarios=dict(sorted(scen.items())),
                     n_unique_ids=len({r["instance_id"] for r in rows}),
                     n_multilabel=sum(1 for r in rows if len(tokens(r[key])) > 1))
out["prevalence"] = res

# Table 1 대조
t1_paper = {"SC-1": 12, "SC-2": 2, "SC-3": 2, "SC-4": 6, "DP-1": 14, "DP-2": 16, "IS-1": 12, "IS-2": 6, "FP-1": 2, "FP-2": 1, "UL-1": 1}
sc = res["verified"]["scenarios"]
out["table1_check"] = {k: dict(paper=v, ours=sc.get(k, 0), match=sc.get(k, 0) == v) for k, v in t1_paper.items()}
vp = res["verified"]["patterns"]
out["table1_pattern_share_of_misaligned"] = {p: vp[p]["pct_of_mis"] for p in PAT}
# 본문: DP 44.1, SC 32.4, IS 26.5
# Table 2 대조
t2_paper = {"gym": dict(total=2438, mis=1080, SC=428, DP=150, IS=341, UL=387, FP=109, Others=16),
            "multilingual": dict(total=300, mis=73, SC=33, DP=24, IS=13, UL=9, FP=2, Others=1)}
out["table2_check"] = {}
for k, t in t2_paper.items():
    r = res[k]
    out["table2_check"][k] = {x: dict(paper=v, ours=(r["n"] if x == "total" else r["mis"] if x == "mis" else r["patterns"][x]["k"]))
                              for x, v in t.items()}
# 본문 "SC+UL(33.5%)", "DP+FP(10.7%)": 전체 대비인지 오정렬 대비인지
g = res["gym"]
sc_ul = sum(1 for r in gym if {t.split("-")[0] for t in tokens(r["human_label"])} & {"SC", "UL"})
dp_fp = sum(1 for r in gym if {t.split("-")[0] for t in tokens(r["human_label"])} & {"DP", "FP"})
out["ablation_prevalence_claim"] = dict(
    paper_text="SC+UL (33.5% of misaligned instances), IS 14.0%, DP+FP 10.7%",
    sc_plus_ul_pct_all=pct(sc_ul, g["n"]), sc_plus_ul_pct_of_mis=pct(sc_ul, g["mis"]),
    dp_plus_fp_pct_all=pct(dp_fp, g["n"]), dp_plus_fp_pct_of_mis=pct(dp_fp, g["mis"]),
    sum_of_table2_pcts_sc_ul=round(17.6 + 15.9, 1), sum_dp_fp=round(6.2 + 4.5, 1))
# 유병률 차이 검정 (Verified 대 나머지)
def two_prop(k1, n1, k2, n2):
    odds, p = stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])
    diff = k2 / n2 - k1 / n1
    se = math.sqrt(k1 / n1 * (1 - k1 / n1) / n1 + k2 / n2 * (1 - k2 / n2) / n2)
    return dict(diff_pp=round(100 * diff, 2), diff_ci95=[round(100 * (diff - 1.96 * se), 2), round(100 * (diff + 1.96 * se), 2)], fisher_p=float(p))
v = res["verified"]; m = res["multilingual"]
out["prevalence_diff"] = dict(verified_vs_gym=two_prop(v["mis"], v["n"], g["mis"], g["n"]),
                              verified_vs_multilingual=two_prop(v["mis"], v["n"], m["mis"], m["n"]),
                              multilingual_vs_gym=two_prop(m["mis"], m["n"], g["mis"], g["n"]))

# 같은 저장소 군집: 오정렬이 저장소에 몰리는가 (Verified, 군집 설계 효과)
def repo_of(iid):
    return iid.rsplit("-", 1)[0]
for name, rows, key in [("verified", ver, "label"), ("gym", gym, "human_label"), ("multilingual", mul, "human_label")]:
    byrepo = {}
    for r in rows:
        rp = repo_of(r["instance_id"])
        a = byrepo.setdefault(rp, [0, 0])
        a[1] += 1
        if tokens(r[key]) != ["No Misalignment"]:
            a[0] += 1
    ks = [a[0] for a in byrepo.values()]; ns = [a[1] for a in byrepo.values()]
    N = sum(ns); K = sum(ks); p = K / N
    # ANOVA형 군집내상관 ICC 추정과 설계 효과 deff = 1 + (mbar-1) icc
    nb = len(ns); mbar = N / nb
    msb = sum(n * (k / n - p) ** 2 for k, n in zip(ks, ns)) / (nb - 1)
    msw = sum(k * (1 - k / n) for k, n in zip(ks, ns)) / (N - nb)
    n0 = (N - sum(n * n for n in ns) / N) / (nb - 1)
    icc = max(0.0, (msb - msw) / (msb + (n0 - 1) * msw))
    deff = 1 + (sum(n * n for n in ns) / N - 1) * icc
    chi = stats.chi2_contingency([[k, n - k] for k, n in zip(ks, ns) if n >= 5][:], correction=False)
    top = sorted(((rp, a[0], a[1]) for rp, a in byrepo.items()), key=lambda x: -x[2])[:6]
    out["prevalence"][name]["repo_cluster"] = dict(n_repos=nb, icc=round(icc, 4), deff=round(deff, 3), n_eff=round(N / deff, 1),
                                                  wilson_cluster_adj=None,
                                                  heterogeneity_chi2_p=float(chi[1]),
                                                  top_repos=[dict(repo=r_, mis=a_, n=b_) for r_, a_, b_ in top])
    se = math.sqrt(p * (1 - p) / (N / deff))
    out["prevalence"][name]["repo_cluster"]["ci95_cluster_normal"] = [round(100 * (p - 1.96 * se), 2), round(100 * (p + 1.96 * se), 2)]

# ------------------------------------------------------------------ B. 표 3 (이진 점검) 전사와 검산
T3 = {  # (LLM, method): (BA,BP,BR,BF1 Gym, BA,BP,BR,BF1 Mult)
 ("GPT","ZS"):(74.36,73.14,66.57,69.70,79.67,57.32,64.38,60.65),("GPT","FS"):(75.72,75.31,67.22,71.04,79.33,57.33,58.90,58.11),
 ("GPT","CoT"):(75.72,73.33,71.02,72.15,83.33,68.25,58.90,63.24),("GPT","MSA"):(72.48,83.04,47.59,60.51,88.00,84.91,61.64,71.43),
 ("GPT","OH"):(70.10,79.59,48.13,59.99,83.67,83.33,41.10,55.05),("GPT","CX"):(62.34,61.18,44.60,51.59,82.67,81.82,36.99,50.94),
 ("GPT","Ours"):(88.11,83.47,91.20,87.17,91.00,85.94,75.34,80.29),
 ("Claude","ZS"):(67.02,65.23,54.72,59.52,56.33,33.71,82.19,47.81),("Claude","FS"):(69.03,68.24,56.30,61.69,70.33,43.94,79.45,56.59),
 ("Claude","CoT"):(73.54,68.20,75.46,71.65,75.33,49.54,73.97,59.34),("Claude","MSA"):(82.36,81.13,78.43,79.76,86.00,70.13,73.97,72.00),
 ("Claude","OH"):(77.66,76.82,73.24,74.99,75.67,50.00,68.49,57.80),("Claude","CC"):(78.09,75.30,76.20,75.75,72.00,43.82,53.42,48.15),
 ("Claude","Ours"):(87.49,82.76,90.65,86.52,91.67,77.91,91.78,84.28),
 ("Gemini","ZS"):(74.36,67.93,79.81,73.39,63.67,37.32,72.60,49.30),("Gemini","FS"):(81.05,79.37,77.31,78.33,77.67,53.19,68.49,59.88),
 ("Gemini","CoT"):(81.09,80.49,75.65,78.00,83.33,64.94,68.49,66.67),("Gemini","MSA"):(83.59,83.60,78.33,80.88,59.33,26.67,38.36,31.46),
 ("Gemini","OH"):(79.65,82.02,69.26,75.10,86.67,78.95,61.64,69.23),("Gemini","Ours"):(92.12,91.19,91.02,91.10,91.33,88.52,73.97,80.60),
 ("Qwen","ZS"):(74.36,82.92,53.06,64.71,83.00,77.50,42.47,54.87),("Qwen","FS"):(73.75,80.73,53.52,64.37,82.33,76.32,39.73,52.25),
 ("Qwen","CoT"):(72.76,84.90,46.85,60.38,81.67,76.47,35.62,48.60),("Qwen","MSA"):(74.77,77.65,60.46,67.99,74.33,45.00,24.66,31.86),
 ("Qwen","OH"):(60.53,65.97,28.25,39.56,81.33,79.31,31.51,45.10),("Qwen","Ours"):(80.56,90.51,62.69,74.07,85.33,78.43,54.79,64.52),
}
DS = {"gym": dict(N=2438, pos=1080, off=0), "multilingual": dict(N=300, pos=73, off=4)}
rows3 = []
for (llm, meth), v in T3.items():
    for dsname, d in DS.items():
        ba, bp, br, bf = v[d["off"]:d["off"] + 4]
        N, pos = d["N"], d["pos"]; neg = N - pos
        tp = round(br / 100 * pos); fp = round(tp * (100 / bp - 1)) if bp else 0
        fn = pos - tp; tn = neg - fp
        acc = 100 * (tp + tn) / N; prec = 100 * tp / (tp + fp); rec = 100 * tp / pos; f1 = 200 * tp / (2 * tp + fp + fn)
        spec = tn / neg
        J = tp / pos + spec - 1
        mcc_den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = (tp * tn - fp * fn) / mcc_den
        po = (tp + tn) / N; pe = ((tp + fp) * pos + (fn + tn) * neg) / N ** 2
        kappa = (po - pe) / (1 - pe)
        rows3.append(dict(llm=llm, method=meth, ds=dsname, tp=tp, fp=fp, fn=fn, tn=tn,
                          acc_reported=ba, acc_re=round(acc, 2), prec_re=round(prec, 2), rec_re=round(rec, 2), f1_re=round(f1, 2),
                          f1_reported=bf, max_abs_diff=round(max(abs(acc - ba), abs(prec - bp), abs(rec - br), abs(f1 - bf)), 2),
                          youden_J=round(J, 3), mcc=round(mcc, 3), kappa=round(kappa, 3), spec=round(100 * spec, 2),
                          acc_ci95=wilson(tp + tn, N)))
out["table3_rows"] = rows3
out["table3_reconstruction_max_diff_pp"] = max(r["max_abs_diff"] for r in rows3)

# 상수 바닥
floors = {}
for dsname, d in DS.items():
    N, pos = d["N"], d["pos"]; p = pos / N
    floors[dsname] = dict(prev_pct=pct(pos, N), all_aligned=dict(acc=round(100 * (1 - p), 2), f1=0.0, youden_J=0.0),
                          all_misaligned=dict(acc=round(100 * p, 2), prec=round(100 * p, 2), rec=100.0, f1=round(200 * p / (1 + p), 2), youden_J=0.0))
    below_acc, below_f1 = [], []
    for r in rows3:
        if r["ds"] != dsname:
            continue
        if r["acc_reported"] < max(100 * p, 100 * (1 - p)):
            below_acc.append(f'{r["llm"]}-{r["method"]}:{r["acc_reported"]}')
        if r["f1_reported"] < 200 * p / (1 + p):
            below_f1.append(f'{r["llm"]}-{r["method"]}:{r["f1_reported"]}')
    floors[dsname]["rows_acc_below_best_constant"] = below_acc
    floors[dsname]["rows_f1_below_all_misaligned_f1"] = below_f1
    ours = [r for r in rows3 if r["ds"] == dsname and r["method"] == "Ours"]
    floors[dsname]["ours"] = {r["llm"]: dict(acc=r["acc_reported"], acc_ci95=r["acc_ci95"], J=r["youden_J"], kappa=r["kappa"], mcc=r["mcc"],
                                             acc_minus_const_pp=round(r["acc_reported"] - max(100 * p, 100 * (1 - p)), 2)) for r in ours}
out["floors"] = floors

# 최강 기준선 대비 격차, 최악 경우 McNemar, p<0.001 가능성
gaps = []
for dsname, d in DS.items():
    N = d["N"]
    for llm in ["GPT", "Claude", "Gemini", "Qwen"]:
        rs = [r for r in rows3 if r["ds"] == dsname and r["llm"] == llm]
        ours = next(r for r in rs if r["method"] == "Ours")
        for r in rs:
            if r["method"] == "Ours":
                continue
            net = round((ours["tp"] + ours["tn"]) - (r["tp"] + r["tn"]))  # b - c
            # 정확 McNemar 최소 p: 불일치 쌍이 모두 한 방향이면 p = 2*0.5^net
            pmin = min(1.0, 2 * 0.5 ** net) if net > 0 else 1.0
            z_worst = net / math.sqrt(N)  # b+c <= N 일 때 z >= net/sqrt(N)
            gaps.append(dict(ds=dsname, llm=llm, base=r["method"], gap_pp=round(ours["acc_reported"] - r["acc_reported"], 2), net_instances=net,
                             best_case_exact_p=pmin, worst_case_z=round(z_worst, 2),
                             worst_case_p=float(2 * (1 - stats.norm.cdf(z_worst)))))
out["acc_gaps_vs_baselines"] = gaps
best_gaps = {}
for dsname in DS:
    for llm in ["GPT", "Claude", "Gemini", "Qwen"]:
        gs = [x for x in gaps if x["ds"] == dsname and x["llm"] == llm]
        b = min(gs, key=lambda x: x["gap_pp"])
        best_gaps[f"{dsname}-{llm}"] = dict(best_baseline=b["base"], gap_pp=b["gap_pp"], net=b["net_instances"], best_case_p=b["best_case_exact_p"], worst_case_p=b["worst_case_p"])
out["best_baseline_gaps"] = best_gaps
out["p_lt_0001_impossible"] = [x for x in gaps if x["best_case_exact_p"] >= 0.001]
out["p_lt_0001_impossible_count"] = len(out["p_lt_0001_impossible"])
out["gaps_total"] = len(gaps)
out["guaranteed_p_lt_0001_count"] = sum(1 for x in gaps if x["worst_case_p"] < 0.001)
out["guaranteed_by_ds"] = {ds: [sum(1 for x in gaps if x["ds"] == ds and x["worst_case_p"] < 0.001), sum(1 for x in gaps if x["ds"] == ds)] for ds in DS}
out["gym_public_file_gap"] = dict(paper_total=2438, file_total=len(gym), missing=2438 - len(gym), paper_mis=1080, file_mis=res["gym"]["mis"],
                                  paper_prev=44.3, file_prev=res["gym"]["mis_pct"])
# 논문 본문의 Qwen/SWE-Gym 격차 5.09
q = [x for x in gaps if x["ds"] == "gym" and x["llm"] == "Qwen"]
out["qwen_gym_best_baseline_gap"] = min(x["gap_pp"] for x in q)

# 점검기 사람 라벨 일치(κ)와 라벨러 간 합의
def kappa_from_prev(k, prev):
    pe = prev ** 2 + (1 - prev) ** 2
    return k + (1 - k) * pe  # po
out["human_agreement_implied_po"] = {ds: round(100 * kappa_from_prev(0.91, d["pos"] / d["N"]), 2) for ds, d in DS.items()}

# 표 3 일관성: Ours 가 모든 칸에서 최고인가
best = {}
for dsname in DS:
    for llm in ["GPT", "Claude", "Gemini", "Qwen"]:
        rs = [r for r in rows3 if r["ds"] == dsname and r["llm"] == llm]
        ours = next(r for r in rs if r["method"] == "Ours"); oth = [r for r in rs if r["method"] != "Ours"]
        best[f"{dsname}-{llm}"] = dict(acc_best=all(ours["acc_reported"] > r["acc_reported"] for r in oth),
                                       f1_best=all(ours["f1_reported"] > r["f1_reported"] for r in oth),
                                       prec_best=all(ours["prec_re"] > r["prec_re"] for r in oth),
                                       rec_best=all(ours["rec_re"] > r["rec_re"] for r in oth))
out["ours_best_flags"] = best

# ------------------------------------------------------------------ C. 표 4 (EM) 대 표 3 (BA), 표 5, 표 6
EM = {  # (ds, llm): {method: EM}
 ("gym","GPT"):{"ZS":58.20,"FS":60.21,"CoT":60.34,"MSA":62.02,"OH":61.59,"CX":54.36,"Ours":79.78},
 ("gym","Claude"):{"ZS":53.16,"FS":55.58,"CoT":57.47,"MSA":65.26,"OH":65.88,"CC":64.30,"Ours":76.62},
 ("gym","Gemini"):{"ZS":56.15,"FS":66.28,"CoT":66.20,"MSA":69.40,"OH":67.50,"Ours":84.66},
 ("gym","Qwen"):{"ZS":62.02,"FS":61.81,"CoT":61.48,"MSA":61.57,"OH":54.37,"Ours":70.59},
 ("multilingual","GPT"):{"ZS":73.00,"FS":75.00,"CoT":79.67,"MSA":83.33,"OH":81.00,"CX":80.67,"Ours":88.00},
 ("multilingual","Claude"):{"ZS":45.33,"FS":60.33,"CoT":67.33,"MSA":80.67,"OH":70.67,"CC":68.67,"Ours":88.33},
 ("multilingual","Gemini"):{"ZS":55.33,"FS":71.00,"CoT":78.00,"MSA":57.00,"OH":82.67,"Ours":90.67},
 ("multilingual","Qwen"):{"ZS":79.33,"FS":79.33,"CoT":78.67,"MSA":73.00,"OH":79.67,"Ours":83.33},
}
em_rows, em_viol = [], []
for (ds, llm), d in EM.items():
    N = DS[ds]["N"]
    for meth, em in d.items():
        ba = T3[(llm, meth)][DS[ds]["off"]]
        em_rows.append(dict(ds=ds, llm=llm, method=meth, EM=em, BA=ba, EM_le_BA=em <= ba + 0.005, em_count=round(em / 100 * N), em_count_exact=abs(em / 100 * N - round(em / 100 * N)) < 0.006 * N / 100 + 0.02))
        if em > ba + 0.005:
            em_viol.append((ds, llm, meth, em, ba))
out["em_le_ba_violations"] = em_viol
gaps_em = {}
for (ds, llm), d in EM.items():
    base = max(v for k, v in d.items() if k != "Ours")
    gaps_em[f"{ds}-{llm}"] = round(d["Ours"] - base, 2)
out["em_gap_vs_best_baseline"] = gaps_em

# 표 5 산술
T5 = {"full": (92.12, 84.66), "wo_phase1": (67.83, 64.78, -24.29, -19.88), "wo_phase2": (87.41, 77.44, -4.71, -7.22), "wo_phase3": (88.97, 79.00, -3.15, -5.66),
      "wo_issue": (84.58, 72.64, -7.54, -12.02), "wo_scope": (73.26, 61.16, -18.86, -23.50), "wo_conn": (85.77, 74.82, -6.35, -9.84),
      "wo_issue_scope": (59.32, 53.52, -32.80, -31.14), "wo_issue_conn": (81.65, 71.25, -10.47, -13.41), "wo_scope_conn": (67.91, 59.40, -24.21, -25.26),
      "wo_coord_val": (85.60, 77.21, -6.52, -7.45)}
t5 = {}
for k, v in T5.items():
    if k == "full":
        continue
    t5[k] = dict(ba=v[0], d_ba=v[2], ba_check=round(v[0] - 92.12, 2), em=v[1], d_em=v[3], em_check=round(v[1] - 84.66, 2))
out["table5_arith"] = t5
out["table5_text_ratio"] = dict(em_over_ba_phase2=round(7.22 / 4.71, 2), em_over_ba_phase3=round(5.66 / 3.15, 2))
# 표 6 비율
T6 = {"GPT": ((11, 1), (100, 38)), "Claude": ((74, 43), (125, 16)), "Gemini": ((58, 19), (67, 21)), "Qwen": ((21, 12), (40, 15))}
t6 = {}
for k, (a, b) in T6.items():
    t6[k] = dict(p12=dict(ic=a[0], ci=a[1], total=sum(a), ic_pct=round(100 * a[0] / sum(a), 1), net=a[0] - a[1],
                          sign_p=float(stats.binomtest(a[0], sum(a), 0.5).pvalue)),
                 p23=dict(ic=b[0], ci=b[1], total=sum(b), ic_pct=round(100 * b[0] / sum(b), 1), net=b[0] - b[1],
                          sign_p=float(stats.binomtest(b[0], sum(b), 0.5).pvalue)))
out["table6"] = t6
# Gemini 단계별: 표 6의 net 레이블 변화(1,080 오정렬 라벨 합) 대비 EM 변화
out["table6_gemini_note"] = "Gemini Phase II->III net +46 label changes; 2438 instances; EM +5.66pp = 138 instances (ablation w/o Phase III)"

# ------------------------------------------------------------------ D. SPICE 비교, 실제 PR 보고
a, b_, c_ = 78, 281 - 78, 143 - 78
d_ = 644 - a - b_ - c_
po = (a + d_) / 644
pe = ((a + b_) * (a + c_) + (c_ + d_) * (b_ + d_)) / 644 ** 2
out["spice_overlap"] = dict(shared=644, spice_flags=143, pai_flags=281, both=78, only_pai=b_, only_spice=c_, neither=d_,
                            kappa=round((po - pe) / (1 - pe), 3), jaccard=round(a / (143 + 281 - a), 3),
                            frac_of_spice_flags_caught_by_pai=round(a / 143, 3), frac_of_pai_flags_in_spice=round(a / 281, 3),
                            agreement=round(po, 3), pai_flag_rate=pct(281, 644), spice_flag_rate=pct(143, 644))
out["real_world"] = dict(sampled=200, flagged=78, flag_rate_ci95=wilson(78, 200), responded=17, confirmed=16, confirmed_of_responded_ci95=wilson(16, 17),
                         confirmed_of_flagged_lower=pct(16, 78), confirmed_of_flagged_ci95=wilson(16, 78), response_rate_ci95=wilson(17, 78))

# ------------------------------------------------------------------ E. 사람 라벨 κ 의미
out["kappa_notes"] = dict(kappa_binary=0.91, kappa_fine=0.86, labelers=2, adjudicator="third author", n_labeled="2438+300 (평가 두 세트)",
                          verified_500="open coding, second author reviewed, third resolved; no kappa reported")

json.dump(out, open(os.path.join(HERE, "recompute_results.json"), "w"), ensure_ascii=False, indent=1, default=str)
print("ok", out["table3_reconstruction_max_diff_pp"], out["p_lt_0001_impossible_count"], out["gaps_total"])
