"""TIDE 표 재계산: AUV 항등식, Table 4 완전성, AUV 대 SR 정보량, LR·MI 점검, 표 8 민감도.
표준 라이브러리만 사용. 실행: python3 -I analysis/recompute_tide.py  (결과: analysis/recompute_tide_results.json)"""
import itertools, json, math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import table_data as D

HERE = Path(__file__).resolve().parent
T1 = D.parse(D.T1, 10); T2 = D.parse(D.T2, 5); T5 = D.parse(D.T5, 5); T7 = D.parse(D.T7, 10)
M = D.MODELS; E = D.ENVS
SR = {(m, e): T1[i][2*j] for i, m in enumerate(M) for j, e in enumerate(E)}
AUV = {(m, e): T1[i][2*j+1] for i, m in enumerate(M) for j, e in enumerate(E)}
LR = {(m, e): T2[i][j] for i, m in enumerate(M) for j, e in enumerate(E)}
T50 = {(m, e): T5[i][j] for i, m in enumerate(M) for j, e in enumerate(E)}
AUV7 = {(m, e): T7[i][2*j] for i, m in enumerate(M) for j, e in enumerate(E)}
MI = {(m, e): T7[i][2*j+1] for i, m in enumerate(M) for j, e in enumerate(E)}
out = {}

def ranks(x):
    o = sorted(range(len(x)), key=lambda i: x[i]); r = [0.0]*len(x); i = 0
    while i < len(o):
        j = i
        while j+1 < len(o) and x[o[j+1]] == x[o[i]]: j += 1
        for k in range(i, j+1): r[o[k]] = (i+j)/2+1
        i = j+1
    return r
def pearson(a, b):
    n = len(a); ma = sum(a)/n; mb = sum(b)/n
    sa = math.sqrt(sum((x-ma)**2 for x in a)); sb = math.sqrt(sum((y-mb)**2 for y in b))
    return sum((x-ma)*(y-mb) for x, y in zip(a, b))/(sa*sb)
def spearman(a, b): return pearson(ranks(a), ranks(b))
def partial(a, b, c):  # 순위 기반 편상관 a,b | c
    ra, rb, rc = ranks(a), ranks(b), ranks(c)
    rab, rac, rbc = pearson(ra, rb), pearson(ra, rc), pearson(rb, rc)
    return (rab-rac*rbc)/math.sqrt((1-rac**2)*(1-rbc**2))
def wilson(k, n, z=1.96):
    p = k/n; d = 1+z*z/n; c = p+z*z/(2*n); h = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return (c-h)/d, (c+h)/d

# 1. AUV 항등식: AUV = mean_i[1(solved) (tmax - T_i + 0.5)/tmax]  =>  AUV = SR (1 - (Tbar - 0.5)/tmax)
def auv_from_times(times, n, tmax):  # times: 성공 과제의 첫 성공 턴(1..tmax), 나머지 n-len 은 실패
    P = [0.0]+[sum(1 for t in times if t <= s)/n for s in range(1, tmax+1)]
    return sum((P[t]+P[t+1])/2 for t in range(tmax))/tmax
chk = []
for times, n, tmax in [([3, 5, 7, 20], 6, 20), ([1, 1, 2], 3, 15), ([], 4, 10), ([60], 1, 60)]:
    direct = auv_from_times(times, n, tmax)
    ident = sum((tmax-t+0.5)/tmax for t in times)/n
    chk.append((direct, ident)); assert abs(direct-ident) < 1e-12
out["identity_check"] = {"cases": len(chk), "max_abs_diff": max(abs(a-b) for a, b in chk)}

# 2. 칸별 Tbar(성공 과제의 평균 첫 성공 턴), T50과 교차 점검
tb = {}; viol = []
for (m, e) in SR:
    s = SR[(m, e)]/100; a = AUV[(m, e)]/100
    if s < 0.05: continue
    eff = a/s; t = D.TMAX[e]*(1-eff)+0.5
    tb[(m, e)] = t
    if t < 1-0.05 or t > D.TMAX[e]+0.5: viol.append((m, e, round(t, 2)))
cmp = [(m, e, round(tb[(m, e)], 1), T50[(m, e)]) for (m, e) in tb if tb[(m, e)] < T50[(m, e)]-0.75]
out["tbar"] = {"cells_SR>=5%": len(tb), "out_of_range": viol, "Tbar_below_T50_minus_0.75": cmp}

# 3. Table 4 완전성과 전사 확인
listed = {(e, frozenset((a, b))) for e, a, b, *_ in D.T4}
tr_err = []
for e, a, b, sa, sb, ua, ub in D.T4:
    if (SR[(a, e)], SR[(b, e)], AUV[(a, e)], AUV[(b, e)]) != (sa, sb, ua, ub): tr_err.append((e, a, b))
allpairs = []
for e in E:
    for a, b in itertools.combinations(M, 2):
        sa, sb, ua, ub = SR[(a, e)], SR[(b, e)], AUV[(a, e)], AUV[(b, e)]
        if sa < sb or (sa == sb and ua > ub): a, b, sa, sb, ua, ub = b, a, sb, sa, ub, ua
        if sa >= sb and ua <= ub: allpairs.append((e, a, b, sa, sb, ua, ub))  # 논문 캡션의 조건
missing = [p for p in allpairs if (p[0], frozenset((p[1], p[2]))) not in listed]
extra = [(e, sorted(f)) for (e, f) in listed if not any((q[0], frozenset((q[1], q[2]))) == (e, f) for q in allpairs)]
# 논문 조건(SR_A>=SR_B, AUV_A<=AUV_B)에 AUV 동률·SR 동률 쌍 중 어느 쪽도 순서가 바뀌지 않은 쌍도 포함되는지
out["table4"] = {"listed": len(D.T4), "transcription_mismatch": tr_err, "pairs_meeting_caption_condition": len(allpairs),
                 "missing_from_table4": [list(p) for p in missing], "listed_not_meeting_condition": extra,
                 "total_model_pairs": 5*math.comb(17, 2)}
# 순서 뒤집힘(SR 엄격히 높은데 AUV 엄격히 낮음), SR 동률, 그 밖
strict_rev = [p for p in allpairs if p[3] > p[4] and p[5] < p[6]]
tied_sr = []
for e in E:
    for a, b in itertools.combinations(M, 2):
        if SR[(a, e)] == SR[(b, e)]: tied_sr.append((e, a, b, AUV[(a, e)], AUV[(b, e)]))
out["table4"]["strict_reversals"] = len(strict_rev)
out["table4"]["tied_SR_pairs"] = len(tied_sr)
out["table4"]["tied_SR_pairs_AUV_differs"] = sum(1 for t in tied_sr if t[3] != t[4])

# 4. AUV 대 SR 상관, 환경별과 전체
corr = {}
for e in E:
    s = [SR[(m, e)] for m in M]; a = [AUV[(m, e)] for m in M]
    corr[e] = {"spearman": round(spearman(s, a), 4), "pearson": round(pearson(s, a), 4)}
# 선형 R^2 (AUV ~ SR) 환경별
r2 = {e: round(pearson([SR[(m, e)] for m in M], [AUV[(m, e)] for m in M])**2, 4) for e in E}
# 효율 Eff=AUV/SR (SR>=10%)
eff = {k: AUV[k]/SR[k] for k in SR if SR[k] >= 10}
out["auv_vs_sr"] = {"per_env": corr, "r2_linear": r2,
                    "eff_range_SR>=10%": [round(min(eff.values()), 3), round(max(eff.values()), 3)], "eff_cells": len(eff)}

# 5. AUV 표본 오차 범위(단일 롤아웃 가정, n=과제 수). Z_i in [0,1], 성공 시 Z=(tmax-T+0.5)/tmax
def se_range(m, e):
    n = D.N_TASKS[e]; p = SR[(m, e)]/100; a = AUV[(m, e)]/100
    if p == 0: return 0, 0
    zbar = a/p
    lb = math.sqrt(p*(1-p)*zbar**2/n)  # 성공 내 변동 0
    ub = math.sqrt(a*(1-a)/n)  # Z in [0,1] 의 최대 분산
    return lb, ub
out["se_examples"] = {f"{m}|{e}": [round(100*x, 2) for x in se_range(m, e)] for m, e in
                      [("Gemini 2.5 Pro", "BlocksWorld"), ("Qwen3-4B-Instruct", "FrozenLake"), ("Phi-4-reasoning", "FrozenLake"),
                       ("DeepSeek-V3.2", "AlfWorld"), ("gpt-oss-120b", "WebShop")]}

# 6. 동률 SR 쌍의 AUV 차를 평균 턴 차로 환산하고, 쌍 SD가 얼마 이하여야 유의한지(짝지은 SE = sd/sqrt(n))
tie_rows = []
for e, a, b, sa, sb, ua, ub in D.T4:
    n = D.N_TASKS[e]
    if sa == sb:
        d_aucu = (ub-ua)/100
        d_turns = d_aucu*D.TMAX[e]/ (sa/100)  # AUV 차 = SR*ΔTbar/tmax  => ΔTbar = ΔAUV*tmax/SR
        sd_break = abs(d_turns)*math.sqrt(n)/1.96 if d_turns else 0
        tie_rows.append({"env": e, "A": a, "B": b, "SR": sa, "dAUV_pts": round(ub-ua, 1), "dTbar_turns": round(d_turns, 2),
                         "break_even_pair_sd_turns": round(sd_break, 2)})
out["tied_sr_pairs"] = tie_rows

# 7. SR 차이의 Wilson 구간(독립 두 비율, n=과제 수)과 Table 4의 SR 차이 쌍
sr_rows = []
for e, a, b, sa, sb, ua, ub in D.T4:
    n = D.N_TASKS[e]
    if sa != sb:
        z = (sa-sb)/100/math.sqrt((sa/100*(1-sa/100)+sb/100*(1-sb/100))/n)
        sr_rows.append({"env": e, "A": a, "B": b, "dSR_pts": round(sa-sb, 1), "z_unpaired": round(z, 2)})
out["table4_sr_diff_pairs"] = sr_rows

# 8. LR 대 AUV·SR (모델 수준 85칸, 환경별), 편상관
cells = list(SR)
lr = [LR[k] for k in cells]; sr = [SR[k] for k in cells]; au = [AUV[k] for k in cells]
out["lr"] = {"spearman_LR_AUV_all85": round(spearman(lr, au), 3), "spearman_LR_SR_all85": round(spearman(lr, sr), 3),
             "spearman_SR_AUV_all85": round(spearman(sr, au), 3), "per_env": {}}
for e in E:
    l = [LR[(m, e)] for m in M]; s = [SR[(m, e)] for m in M]; a = [AUV[(m, e)] for m in M]
    out["lr"]["per_env"][e] = {"LR_AUV": round(spearman(l, a), 3), "LR_SR": round(spearman(l, s), 3),
                               "partial_LR_AUV_given_SR": round(partial(l, a, s), 3)}
big = [k for k in cells if SR[k] >= 10]
effs = [AUV[k]/SR[k] for k in big]; lrb = [LR[k] for k in big]; srb = [SR[k] for k in big]
out["lr"]["efficiency_cells(SR>=10)"] = len(big)
out["lr"]["spearman_LR_Eff"] = round(spearman(lrb, effs), 3)
out["lr"]["partial_LR_Eff_given_SR"] = round(partial(lrb, effs, srb), 3)
out["lr"]["partial_LR_AUV_given_SR_all"] = round(partial(lr, au, sr), 3)
for e in E:
    ks = [k for k in big if k[1] == e]
    out["lr"]["per_env"][e]["partial_LR_Eff_given_SR"] = round(partial([LR[k] for k in ks], [AUV[k]/SR[k] for k in ks], [SR[k] for k in ks]), 3) if len(ks) > 5 else None
    out["lr"]["per_env"][e]["cells_Eff"] = len(ks)

# 9. MI 점검
neg = [(m, e, MI[(m, e)]) for (m, e) in cells if MI[(m, e)] < 0]
mism = [(m, e) for (m, e) in cells if abs(AUV7[(m, e)]-AUV[(m, e)]) > 1e-9]
alf0 = [m for m in M if abs(MI[(m, "AlfWorld")]-AUV[(m, "AlfWorld")]) < 1e-9]
alf_zero_wo = [(m, round(AUV[(m, "AlfWorld")]-MI[(m, "AlfWorld")], 1)) for m in M]
big_neg = []
for m, e, v in neg:
    lb, ub = se_range(m, e); lbw = 100*lb
    if abs(v) > 1.96*math.sqrt(2)*lbw: big_neg.append((m, e, v, round(1.96*math.sqrt(2)*lbw, 1)))
fl_neg = [(m, MI[(m, "FrozenLake")]) for m in M if MI[(m, "FrozenLake")] < 0]
out["mi"] = {"table7_vs_table1_AUV_mismatch": mism, "negative_cells": len(neg), "of": len(cells),
             "negative_by_env": {e: sum(1 for (m, ee, v) in neg if ee == e) for e in E},
             "negative_FrozenLake": fl_neg, "AlfWorld_wo_memory_AUV_equals_0_models": len(alf0),
             "alf_wo_memory_AUV": alf_zero_wo,
             "negatives_exceeding_unpaired_lower_bound_threshold": big_neg,
             "negative_with_abs_lt_5": sum(1 for (_, _, v) in neg if abs(v) < 5)}

# 10. 표 8 임계값 민감도
ths = {}
for k, v in D.T8.items(): ths[k] = {"rel_change_0.999_to_0.90_pct": round((v[3]-v[0])/v[0]*100, 1), "abs_pts": round(v[3]-v[0], 1)}
aw = [k for k in D.T8 if k.startswith("AW")]
rk = [ranks([D.T8[k][i] for k in aw]) for i in range(4)]
out["table8"] = {"per_model": ths, "AW_rank_identical_across_thresholds": all(r == rk[0] for r in rk)}

# 11. LR 길이 의존: 시작 s에서 주기 p로 영원히 반복하는 궤적의 LR(식 4, 반복분만 센다), 길이 L
def lr_cycle(s, p, L):
    reps = (L-s)//p - 1
    return max(reps, 0)*p/L
out["lr_length_dependence"] = {f"s=3,p=2,L={L}": round(lr_cycle(3, 2, L), 3) for L in (8, 15, 30, 60)}


# 12. 통제된 쌍(같은 가중치에서 사고 모드만 전환): Qwen3-4B, Qwen3-30B-A3B. 그리고 Phi-4 대 Phi-4-reasoning(다른 모델)
def zdiff(sa, sb, n):
    pa, pb = sa/100, sb/100
    se = math.sqrt(pa*(1-pa)/n + pb*(1-pb)/n)
    return (pa-pb)/se if se else 0.0
think = {}
for ins, th in [("Qwen3-4B-Instruct", "Qwen3-4B-Thinking"), ("Qwen3-30B-A3B-Instruct", "Qwen3-30B-A3B-Thinking"), ("Phi-4", "Phi-4-reasoning")]:
    rows = {}
    for e in E:
        n = D.N_TASKS[e]; si, st = SR[(ins, e)], SR[(th, e)]
        ei = AUV[(ins, e)]/si if si >= 10 else None; et = AUV[(th, e)]/st if st >= 10 else None
        rows[e] = {"dSR": round(st-si, 1), "z_unpaired": round(zdiff(st, si, n), 2),
                   "Tbar_instruct": round(D.TMAX[e]*(1-ei)+0.5, 1) if ei else None, "Tbar_thinking": round(D.TMAX[e]*(1-et)+0.5, 1) if et else None}
    think[f"{ins} -> {th}"] = rows
out["thinking_pairs"] = think

# 13. SR 알갱이: 인쇄된 SR이 (정수/n)을 소수 첫째 자리로 반올림한 값인지(단일 롤아웃, n=과제 수 가정)
gran = {}
for e in E:
    n = D.N_TASKS[e]; bad = []
    for m in M:
        v = SR[(m, e)]; k = round(v/100*n)
        if abs(round(100*k/n, 1)-v) > 1e-9: bad.append((m, v, k))
    gran[e] = {"n": n, "cells": len(M), "not_integer_over_n": bad}
out["sr_granularity"] = gran

# 14. 전체 모델 쌍(환경당 136쌍, 합 680)의 SR 차이를 독립 두 비율 z로 검정하고 Holm(680)을 건 뒤, 순서 뒤집힘 쌍이 몇 쌍 유의한지
def pval(z): return math.erfc(abs(z)/math.sqrt(2))
allp = []
for e in E:
    n = D.N_TASKS[e]
    for a, b in itertools.combinations(M, 2):
        pa, pb = SR[(a, e)]/100, SR[(b, e)]/100
        pp = (pa+pb)/2; se = math.sqrt(2*pp*(1-pp)/n) if 0 < pp < 1 else 0
        z = (pa-pb)/se if se else 0
        allp.append((pval(z) if se else 1.0, e, a, b, pa-pb))
order = sorted(range(len(allp)), key=lambda i: allp[i][0]); m = len(allp); sig = set(); 
for r, i in enumerate(order):
    if allp[i][0] <= 0.05/(m-r): sig.add(i)
    else: break
rev_keys = {(p[0], frozenset((p[1], p[2]))) for p in strict_rev}
rev_sig = [i for i in sig if (allp[i][1], frozenset((allp[i][2], allp[i][3]))) in rev_keys]
rev_unc = [i for i, x in enumerate(allp) if x[0] < 0.05 and (x[1], frozenset((x[2], x[3]))) in rev_keys]
out["pairwise_sr"] = {"pairs": m, "holm_significant_pairs": len(sig), "strict_reversal_pairs": len(strict_rev),
                      "reversal_pairs_p<0.05_uncorrected": len(rev_unc), "reversal_pairs_holm_significant": len(rev_sig)}

(HERE/"recompute_tide_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
