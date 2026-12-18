"""논문 표 2, 4, 5의 산술 재계산과 표본 오차 점검 (공개 수치 + 저자 공개 사람 최종 라벨 80개).

실행: python3 -I analysis/table_checks.py [사람라벨파일]  -> analysis/table_checks_results.json
사람 라벨 파일(기본 data/human_labels.txt)은 저자 저장소의 review/review_gpt35_vicuna-13b_human.txt 이다.
결과 JSON에는 집계(개수)만 넣고 라벨 원문은 넣지 않는다. 결정적 산술만 한다(난수, 시뮬레이션 없음).
"""
import json
import math
import pathlib
import sys
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parent.parent
N = 80


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def binom_tail_two_sided(k, n):
    """H0: p=0.5 에서 k 이상(큰 쪽)의 양측 부호 검정 p 값."""
    k = max(k, n - k)
    s = sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return min(1.0, 2 * s)


def kn(pct, n=N):
    """퍼센트를 n 문항 중 개수로 복원. (개수, 정수 여부)"""
    x = pct / 100 * n
    return x, abs(x - round(x)) < 0.06  # 소수 첫째 자리 반올림 허용 오차 (0.05%*80=0.04)


out = {}

# ---------------------------------------------------------------- 표 2
t2 = {
    "GPT-4 / Vicuna vs ChatGPT": dict(a1=51.3, a2=23.8, conf=37),
    "GPT-4 / Vicuna vs Alpaca": dict(a1=92.5, a2=92.5, conf=4),
    "ChatGPT / Vicuna vs ChatGPT": dict(a1=2.5, a2=82.5, conf=66),
    "ChatGPT / Vicuna vs Alpaca": dict(a1=37.5, a2=90.0, conf=42),
}
rows2 = {}
for name, r in t2.items():
    k1, ok1 = kn(r["a1"]); k2, ok2 = kn(r["a2"])
    k1, k2 = round(k1), round(k2)
    conf = r["conf"]
    diff = abs(k1 - k2)
    # 승리 여부(이진)만 보면, 순서를 바꿔 승/비승이 갈린 문항 수 n_disc 는 diff 이상, conf 이하,
    # 그리고 n_disc = diff + 2*c (c = 반대 방향 문항 수) 라서 diff 와 같은 홀짝이다.
    # 부호 검정이 가장 약해지는 경우 = n_disc 가 최대.
    cands = [d for d in range(diff, conf + 1, 2)]
    worst = max(cands) if cands else None
    best = diff
    def p_for(nd):
        nb = (nd + diff) // 2
        return binom_tail_two_sided(nb, nd)
    rows2[name] = dict(
        a1_k=k1, a2_k=k2, conflict_k=conf,
        a1_ci=[round(x, 3) for x in wilson(k1, N)], a2_ci=[round(x, 3) for x in wilson(k2, N)],
        conflict_rate=conf / N, conflict_ci=[round(x, 3) for x in wilson(conf, N)],
        pct_restored=(ok1, ok2),
        win_diff_items=diff,
        sign_test_p_best=p_for(best) if diff > 0 else 1.0,
        sign_test_p_worst=p_for(worst) if (worst and diff > 0) else 1.0,
        n_disc_best=best, n_disc_worst=worst,
    )
out["table2"] = rows2

# 충돌률 비교: 같은 80문항에서 GPT-4 대 ChatGPT (비짝 Newcombe 구간, 짝 정보 없어 보수적)
def newcombe(k1, k2):
    l1, u1 = wilson(k1, N); l2, u2 = wilson(k2, N)
    p1, p2 = k1 / N, k2 / N
    d = p1 - p2
    return [round(d * 100, 1), round((d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)) * 100, 1), round((d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)) * 100, 1)]
out["table2_conflict_gpt4_vs_chatgpt"] = dict(vs_chatgpt=newcombe(66, 37), vs_alpaca=newcombe(42, 4),
                                              note="ChatGPT 충돌 - GPT-4 충돌, %p [하한, 상한]")

# ---------------------------------------------------------------- 사람 최종 라벨
lab_path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "human_labels.txt"
labels = [l.strip() for l in lab_path.read_text().split() if l.strip()]
assert len(labels) == N
cnt = Counter(labels)
p = {c: cnt[c] / N for c in ("CHATGPT", "VICUNA13B", "TIE")}
out["human_final"] = dict(counts=dict(cnt), proportions=p, constant_floor_acc=max(p.values()),
                          constant_floor_class=max(p, key=p.get), expected_chance_agree_uniform_marg=sum(v * v for v in p.values()))

# ---------------------------------------------------------------- 표 4
# (평가자, 방법): (정확도 %, kappa)
t4 = [
    ("Human 1", "-", 68.8, 0.50), ("Human 2", "-", 76.3, 0.62), ("Human 3", "-", 70.0, 0.50),
    ("Human avg", "-", 71.7, 0.54),
    ("GPT-4", "VANILLA", 52.7, 0.24), ("GPT-4", "EC k=1", 56.5, 0.29), ("GPT-4", "MEC k=3", 58.7, 0.30),
    ("GPT-4", "MEC k=6", 60.9, 0.33), ("GPT-4", "MEC3+BPC3", 62.5, 0.37), ("GPT-4", "MEC3+BPC3+HITLC20", 73.8, 0.56),
    ("ChatGPT", "VANILLA", 44.4, 0.06), ("ChatGPT", "EC k=1", 52.6, 0.23), ("ChatGPT", "MEC k=3", 53.2, 0.24),
    ("ChatGPT", "MEC k=6", 55.6, 0.27), ("ChatGPT", "MEC3+BPC3", 58.8, 0.31), ("ChatGPT", "MEC3+BPC3+HITLC20", 71.3, 0.52),
]
floor = out["human_final"]["constant_floor_acc"]
pmin, pmax = min(p.values()), max(p.values())
rows4 = []
for ev, me, acc, kap in t4:
    k, integer = kn(acc)
    lo, hi = wilson(k, N)
    pe = (acc / 100 - kap) / (1 - kap)  # kappa = (po - pe) / (1 - pe) 에서 pe 를 역산
    # 평가자 라벨 분포가 q 일 때 pe = sum p_c q_c 이므로 [min p, max p] 안이어야 한다.
    rows4.append(dict(evaluator=ev, method=me, acc_pct=acc, kappa=kap, acc_items=round(k, 2),
                      integer_items=integer, wilson=[round(lo, 3), round(hi, 3)],
                      implied_pe=round(pe, 3), pe_in_feasible_range=(pmin - 0.005 <= pe <= pmax + 0.005),
                      minus_const_floor_pts=round(acc - floor * 100, 1)))
out["table4"] = rows4

# 사람 세 명의 일치 구조 (계산에 쓰는 것은 표 4의 사람별 정확도 세 개뿐)
h = [68.8, 76.3, 70.0]
h_items = [round(x / 100 * N) for x in h]  # 55, 61, 56
tot_agree = sum(h_items)  # 각 사람이 최종(다수결) 라벨과 일치한 문항 수의 합
# 문항 i 에서 최종 라벨과 일치한 사람 수 a_i: 만장일치 3, 2:1 분열 2, 1:1:1 분열 1 (무승부 처리와 무관하게 1)
# n3*3 + n2*2 + x*1 = tot_agree, n3+n2+x = N  ->  n3 = tot_agree - 2N + x  (= 12 + x)
base = tot_agree - 2 * N
fleiss = []
pe_f = sum(v * v for v in p.values())  # 범주 비율을 최종 라벨 분포로 근사
for x in range(0, 35):
    n3 = base + x
    n2 = N - n3 - x
    if n3 < 0 or n2 < 0:
        continue
    pair_agree = (3 * n3 + 1 * n2) / (3 * N)  # 세 쌍 중 일치 쌍의 비율
    kf = (pair_agree - pe_f) / (1 - pe_f)
    fleiss.append(dict(x_three_way_split=x, unanimous=n3, split_2_1=n2, pair_agree=round(pair_agree, 3), fleiss_kappa=round(kf, 3)))
out["human_structure"] = dict(items_each=h_items, sum_agree=tot_agree, unanimous_min=base,
                              note="x=1:1:1 분열 문항 수. 만장일치 문항 수 = 12 + x, 2:1 문항 = 68 - 2x",
                              pe_used=round(pe_f, 3), table=fleiss,
                              fleiss_kappa_range=[min(r["fleiss_kappa"] for r in fleiss), max(r["fleiss_kappa"] for r in fleiss)],
                              unanimous_share_min=base / N)

# ---------------------------------------------------------------- 쌍 비교 한계 (짝 McNemar 가능 범위), 정확도 차
def paired_range(a_hi, a_lo):
    """두 방법의 정확 개수 R1(낮음) R2(높음). 겹쳐 맞힌 r 에 따라 불일치 수 = R1+R2-2r.
    부호 검정 양측 p 의 최선(r 최대 = R1)과 최악(r 최소)."""
    r1, r2 = a_lo, a_hi
    r_max = r1  # 낮은 쪽이 모두 높은 쪽에 포함
    r_min = max(0.0, r1 + r2 - N)
    def p_at(r):
        nc = r1 - r
        nb = r2 - r
        nd = nb + nc
        # 소수 개수(100회 평균)이므로 정수로 반올림해 근사
        nb_i, nd_i = round(nb), round(nd)
        return binom_tail_two_sided(nb_i, nd_i) if nd_i > 0 else 1.0, nd_i
    return p_at(r_max), p_at(r_min)

comps = {
    "ChatGPT MEC3+BPC3 vs VANILLA": (58.8, 44.4),
    "GPT-4 MEC3+BPC3 vs VANILLA": (62.5, 52.7),
    "ChatGPT MEC3+BPC3 vs MEC k=6": (58.8, 55.6),
    "GPT-4 MEC3+BPC3 vs MEC k=6": (62.5, 60.9),
    "ChatGPT EC k=1 vs VANILLA": (52.6, 44.4),
    "GPT-4 EC k=1 vs VANILLA": (56.5, 52.7),
    "ChatGPT MEC k=6 vs MEC k=3": (55.6, 53.2),
    "GPT-4 GPT vs ChatGPT (MEC3+BPC3)": (62.5, 58.8),
}
comp_out = {}
for name, (hi, lo) in comps.items():
    kh, kl = hi / 100 * N, lo / 100 * N
    (pb, ndb), (pw, ndw) = paired_range(kh, kl)
    # 비짝 두 비율 차이 (Newcombe 하이브리드 점수 구간)
    l1, u1 = wilson(round(kh), N); l2, u2 = wilson(round(kl), N)
    p1, p2 = round(kh) / N, round(kl) / N
    d = p1 - p2
    dl = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    du = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    comp_out[name] = dict(diff_pts=round(hi - lo, 1), diff_pts_from_rounded_items=round(d * 100, 1), diff_items=round(d * N, 1), newcombe_unpaired=[round(dl * 100, 1), round(du * 100, 1)],
                          paired_p_if_max_overlap=round(pb, 5), n_disc_max_overlap=ndb,
                          paired_p_if_min_overlap=round(pw, 4), n_disc_min_overlap=ndw)
out["table4_comparisons"] = comp_out

# ---------------------------------------------------------------- HITLC 산술
# 20% 인간 개입 = 상위 16문항(80*0.2)을 사람 최종 라벨로 대체. 최종 라벨이 정답이므로 그 16문항은 정확도 100%.
sel = round(0.2 * N)
hitl = {}
for ev, base_acc, hitl_acc in (("GPT-4", 62.5, 73.8), ("ChatGPT", 58.8, 71.3)):
    b = round(base_acc / 100 * N); a = round(hitl_acc / 100 * N)
    gain = a - b  # 정정된 문항 수: 선택 16문항 중 이전에 틀렸던 수
    rand_gain = sel * (1 - base_acc / 100)  # 무작위 16문항을 고를 때의 기대 정정 수
    hitl[ev] = dict(base_items=b, hitl_items=a, selected=sel, fixed_wrong=gain, already_right_in_selected=sel - gain,
                    expected_fixed_if_random=round(rand_gain, 1),
                    selected_precision_wrong=round(gain / sel, 3), base_error_rate=round(1 - base_acc / 100, 3))
    # 무작위로 16문항을 고를 때 틀린 문항이 fixed_wrong 개 이상 섞일 확률 (초기하 분포, 한쪽)
    K = N - b
    hitl[ev]["p_random_selection_ge_observed"] = round(sum(math.comb(K, i) * math.comb(N - K, sel - i) for i in range(gain, min(K, sel) + 1)) / math.comb(N, sel), 4)
    hitl[ev]["wrong_items_before"] = K
out["hitlc"] = hitl

# 비용: 사람 1인 30달러(80문항 x 3분 x 7.5달러/시), HITLC = LLM 비용 + 사람 3명 x 20% x 30달러
cost = {}
for ev, llm, rep in (("GPT-4", 6.38, 23.1), ("ChatGPT", 0.34, 18.3)):
    exp = llm + 3 * 0.2 * 30
    cost[ev] = dict(llm_cost=llm, reported_hitlc=rep, expected_3_annotators_20pct=round(exp, 2), gap=round(rep - exp, 2),
                    expected_1_annotator_20pct=round(llm + 0.2 * 30, 2))
cost["human_one_annotator_hours"] = 80 * 3 / 60
cost["human_one_annotator_usd_at_7_5"] = 80 * 3 / 60 * 7.5
cost["reported_reduction_pct"] = round((1 - 18.3 / 30) * 100, 1)
cost["v1_cost_note"] = "v1(2023-05): 시급 15달러, 총 180달러(3개 집단) / 분석 판: 가상 비용 7.5달러/시 x 3분 x 80 = 30달러(1인)"
out["cost"] = cost

# 일관성: 본문 숫자
out["text_numbers"] = dict(
    chatgpt_acc_gain=round(58.8 - 44.4, 1), gpt4_acc_gain=round(62.5 - 52.7, 1), chatgpt_kappa_gain=round(0.31 - 0.06, 2),
    reported=dict(chatgpt=14.3, gpt4=9.8, kappa=0.25),
)

# ---------------------------------------------------------------- 표 5
t5 = [("SCORING", "VANILLA", 44.4, 0.06, 82.5), ("SCORING", "MEC", 53.2, 0.24, 35.0), ("SCORING", "MEC+BPC", 58.8, 0.31, None),
      ("COMPARING", "VANILLA", 50.2, 0.18, 50.0), ("COMPARING", "MEC", 54.8, 0.27, 42.5), ("COMPARING", "MEC+BPC", 60.0, 0.35, None)]
rows5 = []
for tpl, me, acc, kap, cr in t5:
    k, ok = kn(acc)
    r = dict(template=tpl, method=me, acc_pct=acc, kappa=kap, acc_items=round(k, 2), integer_items=ok,
             implied_pe=round((acc / 100 - kap) / (1 - kap), 3))
    if cr is not None:
        kc, okc = kn(cr)
        r.update(conflict_pct=cr, conflict_items=round(kc, 2), conflict_integer=okc, conflict_ci=[round(x, 3) for x in wilson(round(kc), N)])
    rows5.append(r)
out["table5"] = rows5

# 길이 교란(저자 공개 답변 파일에서 센 값은 data_checks_results.json): 비동점 66문항 중 긴 답이 사람 승자인 39문항
out["length_confound_wilson_39_66"] = [round(x, 3) for x in wilson(39, 66)]

# 점검용 참고: Wilson 구간 (일반 표본 크기)
out["wilson_reference"] = {f"{k}/{n}": [round(x, 3) for x in wilson(k, n)] for k, n in ((45, 50), (40, 50), (43, 50), (36, 40), (58, 80), (47, 80))}

(ROOT / "analysis" / "table_checks_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps({k: out[k] for k in ("human_final", "human_structure")}, ensure_ascii=False)[:1500])
