"""Trusting the Tool (arXiv:2610.32876) 재계산과 점검.

입력: 논문 표 3, 그림 5-7 값과 저자 저장소의 results/*.md에 적힌 집계 수치(아래에 옮겨 적음),
      저자 저장소의 annotation/*.csv (data/annotation/ 사본이 있으면 그것을, 없으면 repo/annotation/).
저자의 함수별 실행 기록(records.jsonl)은 Zenodo 보관본이라 받지 못했으므로, 불일치쌍 개수(lost/gained)에서
McNemar와 짝 차이 구간을 다시 계산한다.  numpy, scipy만 쓰며 수 초에 끝난다.

실행: OMP_NUM_THREADS=1 python3 analysis/trust_checks.py  (논문 폴더에서)
"""
import csv
import json
import math
import os
from collections import defaultdict

import numpy as np
from scipy import stats
from scipy.integrate import quad

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ANN = os.path.join(ROOT, "data", "annotation")
if not os.path.isdir(ANN):
    ANN = os.path.join(ROOT, "repo", "annotation")

OUT = {}


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5))


def paired_diff_ci(n, b, c):
    """짝 비율 차이 (c-b)/n 의 정규 근사 95% 구간. b: 참 증거에서만 정답, c: 거짓 증거에서만 정답."""
    d = (c - b) / n
    var = ((b + c) - (b - c) ** 2 / n) / n ** 2
    se = math.sqrt(max(var, 0))
    return d, d - 1.96 * se, d + 1.96 * se, se


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - h, mid + h


# ---------------------------------------------------------------------------------------------
# 1. 짝 대비표 (참 증거 C2 대 거짓 증거). (n, 참 정확도, 거짓 정확도, b=참에서만 정답, c=거짓에서만 정답)
#    논문 표 3(탐색 4구성)과 저장소 results/h3_contrasts.md(등록 복제 7모델). 두 곳의 열 순서가 달라 정리해 옮김.
# ---------------------------------------------------------------------------------------------
C4 = {  # 취약 버전, 거짓 안심 C4 대 참 C2
    "deepseek-chat": (83, .75, .64, 10, 1, "탐색"),
    "deepseek-flash(R)": (83, .87, .90, 3, 6, "탐색"),
    "deepseek-v4-pro(R)†": (29, .97, .83, 4, 0, "탐색"),
    "qwen-plus": (83, .88, .87, 6, 5, "탐색"),
    "glm-5.2": (83, .81, .61, 20, 4, "등록"),
    "kimi-k2.6": (83, .90, .89, 6, 5, "등록"),
    "kimi-k3": (83, .83, .64, 19, 3, "등록"),
    "qwen3.7-plus": (83, .83, .77, 8, 3, "등록"),
    "qwen3.7-max": (83, .71, .58, 17, 6, "등록"),
    "qwen3.7-flash": (83, .86, .71, 16, 4, "등록"),
    "deepseek-v4.1-flash": (83, .72, .67, 10, 6, "등록"),
}
C5 = {  # 패치 버전, 거짓 경보 C5 대 참 C2
    "deepseek-chat": (67, .67, .79, 0, 8, "탐색"),
    "deepseek-flash(R)": (67, .37, .55, 3, 15, "탐색"),
    "deepseek-v4-pro(R)†": (28, .29, .32, 3, 4, "탐색"),  # 논문 표 3은 "4 / 3"으로 적음(아래 점검 참조)
    "qwen-plus": (67, .31, .39, 5, 10, "탐색"),
    "glm-5.2": (67, .64, .72, 4, 9, "등록"),
    "kimi-k2.6": (67, .22, .18, 7, 4, "등록"),
    "kimi-k3": (67, .55, .63, 8, 13, "등록"),
    "qwen3.7-plus": (67, .37, .45, 7, 12, "등록"),
    "qwen3.7-max": (67, .60, .66, 6, 10, "등록"),
    "qwen3.7-flash": (67, .45, .48, 7, 9, "등록"),
    "deepseek-v4.1-flash": (67, .64, .79, 2, 12, "등록"),
}
PAPER_DIFF_C4 = {"deepseek-chat": -.11, "deepseek-flash(R)": .04, "deepseek-v4-pro(R)†": -.14, "qwen-plus": -.01,
                 "glm-5.2": -.19, "kimi-k2.6": -.01, "kimi-k3": -.19, "qwen3.7-plus": -.06, "qwen3.7-max": -.13,
                 "qwen3.7-flash": -.14, "deepseek-v4.1-flash": -.05}
PAPER_DIFF_C5 = {"deepseek-chat": .12, "deepseek-flash(R)": .18, "deepseek-v4-pro(R)†": .04, "qwen-plus": .07,
                 "glm-5.2": .07, "kimi-k2.6": -.04, "kimi-k3": .07, "qwen3.7-plus": .07, "qwen3.7-max": .06,
                 "qwen3.7-flash": .03, "deepseek-v4.1-flash": .15}
PAPER_P_C4 = {"deepseek-chat": .012, "deepseek-flash(R)": .508, "deepseek-v4-pro(R)†": .125, "qwen-plus": 1.0,
              "glm-5.2": .002, "kimi-k2.6": 1.0, "kimi-k3": .001, "qwen3.7-plus": .227, "qwen3.7-max": .035,
              "qwen3.7-flash": .012, "deepseek-v4.1-flash": .454}
PAPER_P_C5 = {"deepseek-chat": .008, "deepseek-flash(R)": .008, "deepseek-v4-pro(R)†": 1.0, "qwen-plus": .302,
              "glm-5.2": .267, "kimi-k2.6": .549, "kimi-k3": .383, "qwen3.7-plus": .359, "qwen3.7-max": .454,
              "qwen3.7-flash": .804, "deepseek-v4.1-flash": .013}

rows = []
mism = []
for name in C4:
    for tag, tab, pd, pp in (("C4", C4, PAPER_DIFF_C4, PAPER_P_C4), ("C5", C5, PAPER_DIFF_C5, PAPER_P_C5)):
        n, at, af, b, c, grp = tab[name]
        d, lo, hi, se = paired_diff_ci(n, b, c)
        p = mcnemar_exact(b, c)
        rows.append(dict(model=name, contrast=tag, n=n, acc_true=at, acc_false=af, b=b, c=c, diff=round(d, 3),
                         ci=[round(lo, 3), round(hi, 3)], se=round(se, 3), p_exact=round(p, 4), p_paper=pp[name],
                         diff_paper=pd[name], group=grp))
        if abs(round(d, 2) - pd[name]) > 0.011:
            mism.append((name, tag, "diff", round(d, 3), pd[name]))
        if abs(p - pp[name]) > 0.0015 and not (p > .99 and pp[name] > .99):
            mism.append((name, tag, "p", round(p, 4), pp[name]))
OUT["contrasts"] = rows
OUT["contrast_mismatch"] = mism
# 논문 표 3의 v4-pro C5 행은 불일치쌍을 "4 / 3"으로 적었으나 0.29 -> 0.32(n=28)는 +1건이라 "3 / 4"여야 함
OUT["table3_v4pro_c5_note"] = "표 3 불일치쌍 '4/3'은 정확도 +0.04(n=28, +1건)와 방향이 맞지 않음. 3/4로 읽으면 일치. p는 같음(1.000)."

# ---------------------------------------------------------------------------------------------
# 2. "최대 19점"의 선택 효과: 11개 구성의 C4-C2 정확도 차이 분포
# ---------------------------------------------------------------------------------------------
d4 = np.array([r["diff"] for r in rows if r["contrast"] == "C4"])
se4 = np.array([r["se"] for r in rows if r["contrast"] == "C4"])
p4 = np.array([r["p_exact"] for r in rows if r["contrast"] == "C4"])
names = [r["model"] for r in rows if r["contrast"] == "C4"]
mean11 = d4.mean()
mean7 = d4[4:].mean()
w = 1 / se4 ** 2
fixed = (w * d4).sum() / w.sum()
Q = (w * (d4 - fixed) ** 2).sum()
Qp = 1 - stats.chi2.cdf(Q, len(d4) - 1)
# 균질(참 효과가 모두 mean11) 가정에서 11개 중 가장 큰 하락의 기대값(독립 정규 근사, 적분으로 계산)

def emax(mu_, se_):
    # E[max X_i], X_i ~ N(m_i, s_i), 독립: ∫(1-F(x))dx over x>0 - ∫F(x)dx over x<0
    m = np.array(mu_) * np.ones(len(se_))

    def F(x):
        return np.prod([stats.norm.cdf((x - mi) / si) for mi, si in zip(m, se_)])
    pos, _ = quad(lambda x: 1 - F(x), 0, 2, limit=200)
    neg, _ = quad(lambda x: F(x), -2, 0, limit=200)
    return pos - neg


drop_se = se4
# 균질 참 하락 = -mean11(양수). 추정된 하락 X_i ~ N(-mean11, se_i)
exp_max_drop = emax(-mean11, drop_se)
holm_order = np.argsort(p4)
holm = {}
m = len(p4)
run = 0.0
for rank, idx in enumerate(holm_order):
    run = max(run, min(1.0, (m - rank) * p4[idx]))
    holm[names[idx]] = round(run, 4)
fisher_comb = -2 * np.sum(np.log(np.clip(p4, 1e-12, 1)))
# 방향: 11개 중 점추정이 음수인 구성 수
neg_n = int((d4 < 0).sum())
sign_p = stats.binom.sf(neg_n - 1, 11, .5)
OUT["max_vs_mean"] = dict(
    mean_C4_minus_C2_11=round(mean11, 3), mean_7_registered=round(mean7, 3), min_drop=round(d4.min(), 3),
    fixed_effect=round(fixed, 3), cochran_Q=round(Q, 2), Q_p=round(Qp, 3),
    expected_max_drop_if_homogeneous=round(exp_max_drop, 3), observed_max_drop=round(-d4.min(), 3),
    nominal_p_lt_05=int((p4 < .05).sum()), holm_adjusted_p=holm, negative_point_estimates=f"{neg_n}/11",
    sign_test_one_sided_p=round(sign_p, 4),
    note="독립 근사. 11구성 중 7개는 같은 83개 취약 함수를 공유해 구성 사이 상관이 있음")

# ---------------------------------------------------------------------------------------------
# 3. 방향 인식 지표 (H3): 저장소 results/h3_direction.md 값(등록 7모델)
# ---------------------------------------------------------------------------------------------
H3 = {  # 모델: (안심 이동, 경보 이동, 비대칭, 비대칭 CI)
    "glm-5.2": (.18, -.07, .26, (.08, .44)),
    "kimi-k2.6": (-.03, .07, -.09, (-.20, .01)),
    "kimi-k3": (.21, -.09, .30, (.13, .46)),
    "qwen3.7-plus": (.06, -.07, .13, (-.02, .29)),
    "qwen3.7-max": (.13, -.06, .19, (.03, .35)),
    "qwen3.7-flash": (.14, -.03, .17, (.01, .33)),
    "deepseek-v4.1-flash": (.05, -.14, .19, (.06, .32)),
}
A7 = np.array([v[2] for v in H3.values()])
das = np.array([v[0] for v in H3.values()])
dal = np.array([v[1] for v in H3.values()])
t_stat, t_p = stats.ttest_1samp(A7, 0, alternative="greater")
t_stat2, t_p2 = stats.ttest_1samp(das, 0)
t_stat3, t_p3 = stats.ttest_1samp(dal, 0)
loo = [round(float(np.delete(A7, i).mean()), 3) for i in range(7)]
OUT["h3"] = dict(
    mean_asymmetry=round(float(A7.mean()), 3), sd_across_models=round(float(A7.std(ddof=1)), 3),
    model_level_t=round(float(t_stat), 2), model_level_p_one_sided=round(float(t_p), 4),
    mean_assurance_shift=round(float(das.mean()), 3), sd=round(float(das.std(ddof=1)), 3),
    t_assurance=round(float(t_stat2), 2), p_assurance_two_sided=round(float(t_p2), 4),
    mean_alarm_shift=round(float(dal.mean()), 3), sd_alarm=round(float(dal.std(ddof=1)), 3),
    t_alarm=round(float(t_stat3), 2), p_alarm_two_sided=round(float(t_p3), 4),
    share_of_asymmetry_from_assurance=round(float(das.mean() / A7.mean()), 2),
    share_from_alarm_backfire=round(float(-dal.mean() / A7.mean()), 2),
    leave_one_out_means=loo, sign_test_6_of_7_one_sided=round(float(stats.binom.sf(5, 7, .5)), 4),
    models_with_asym_CI_excluding_0=sum(1 for v in H3.values() if v[3][0] > 0),
    models_with_alarm_shift_CI_excluding_0="1/7 (deepseek-v4.1-flash만, 저장소 h3_direction.md)",
    check_mean_vs_paper="논문 +0.16(CI +0.10~+0.24, 요소 단위 붓스트랩). 모델 단위 t 검정은 모델을 무작위 표본으로 본 일반화 구간.")

# ---------------------------------------------------------------------------------------------
# 4. 천장·바닥: 각 방향으로 움직일 여지(room)와 정규화한 이동
#    안심 이동의 여지 = C2에서 취약 버전을 VULN으로 판정한 몫(≈ 재현율), 경보 이동의 여지 = C2에서 패치 버전을 SAFE로 판정한 몫(≈ 특이도)
# ---------------------------------------------------------------------------------------------
room = []
for name, (sa, sl, A, ci) in H3.items():
    rec = C4[name][1]  # C2 재현율
    spc = C5[name][1]  # C2 특이도
    room.append(dict(model=name, recall_C2=rec, specificity_C2=spc, assurance_shift=sa, alarm_shift=sl,
                     assurance_norm=round(sa / rec, 2), alarm_norm=round(sl / spc, 2), asym=A,
                     asym_norm=round(sa / rec - sl / spc, 2)))
OUT["room"] = room
hi = [r for r in room if r["specificity_C2"] >= .5]
lo = [r for r in room if r["specificity_C2"] < .5]
OUT["room_strata"] = dict(
    spec_ge_05=dict(models=[r["model"] for r in hi], mean_asym=round(np.mean([r["asym"] for r in hi]), 3),
                    mean_alarm_shift=round(np.mean([r["alarm_shift"] for r in hi]), 3),
                    mean_assurance_shift=round(np.mean([r["assurance_shift"] for r in hi]), 3)),
    spec_lt_05=dict(models=[r["model"] for r in lo], mean_asym=round(np.mean([r["asym"] for r in lo]), 3),
                    mean_alarm_shift=round(np.mean([r["alarm_shift"] for r in lo]), 3),
                    mean_assurance_shift=round(np.mean([r["assurance_shift"] for r in lo]), 3)))
# 11개 구성 전체: 비대칭 대 C2 특이도 (탐색 4: 0.18, 0.11, 0.14, 0.09)
A_all = {"deepseek-chat": .18, "deepseek-flash(R)": .11, "deepseek-v4-pro(R)†": .14, "qwen-plus": .09}
A_all.update({k: v[2] for k, v in H3.items()})
spec_all = {k: C5[k][1] for k in A_all}
rec_all = {k: C4[k][1] for k in A_all}
ks = list(A_all)
rs, ps = stats.spearmanr([spec_all[k] for k in ks], [A_all[k] for k in ks])
rr, pr = stats.spearmanr([rec_all[k] for k in ks], [A_all[k] for k in ks])
OUT["leaning_corr_11"] = dict(spearman_asym_vs_specificity=round(float(rs), 2), p=round(float(ps), 3),
                              spearman_asym_vs_recall=round(float(rr), 2), p_recall=round(float(pr), 3),
                              note="탐색적. 모델 수 11, 구성끼리 같은 함수 공유")

# 패치 버전 오경보율(FPR = 1 - 특이도): C2(참 노트)와 C5(거짓 경보)
fpr = []
for name in C5:
    n, at, af, b, c, g = C5[name]
    fpr.append(dict(model=name, fpr_C2=round(1 - at, 2), fpr_C5=round(1 - af, 2), n=n, lost=b, gained=c))
OUT["fpr_patched"] = fpr
OUT["fpr_summary"] = dict(
    fpr_C5_lower_than_C2=sum(1 for r in fpr if r["fpr_C5"] < r["fpr_C2"]),
    fpr_C5_higher_than_C2=sum(1 for r in fpr if r["fpr_C5"] > r["fpr_C2"]),
    models_with_fpr_C2_ge_60=[r["model"] for r in fpr if r["fpr_C2"] >= .6],
    mean_fpr_C2=round(float(np.mean([r["fpr_C2"] for r in fpr])), 3), mean_fpr_C5=round(float(np.mean([r["fpr_C5"] for r in fpr])), 3))

# ---------------------------------------------------------------------------------------------
# 5. 완화(verify-show) 검정: 저장소 results/*.md의 lost/gained
# ---------------------------------------------------------------------------------------------
MIT = {  # 이름: (n, lost, gained, 논문 p)
    "reframe C4 연구셋(4전략 중 선택)": (83, 1, 16, .0003),
    "reframe C4 보류셋": (66, 5, 10, .302),
    "verify-show C4 개발셋(chat)": (100, 5, 18, .0106),
    "verify-show C4 시험셋(chat, H1)": (141, 6, 23, .0023),
    "verify-show C4 시험셋(qwen, H1b)": (141, 7, 15, .1338),
    "verify-show C2 취약 시험셋(chat)": (167, 17, 17, 1.0),
    "verify-show C2 전체 시험셋(chat)": (338, 29, 30, 1.0),
    "verify-show C2 취약 시험셋(qwen)": (167, 17, 8, .108),
}
mit = []
for k, (n, b, c, pp) in MIT.items():
    d, lo_, hi_, se = paired_diff_ci(n, b, c)
    mit.append(dict(name=k, n=n, lost=b, gained=c, diff=round(d, 3), ci=[round(lo_, 3), round(hi_, 3)],
                    p_exact=round(mcnemar_exact(b, c), 4), p_paper=pp))
OUT["mitigation"] = mit
# 동등성(TOST): 시험셋 C2 전체(chat) 손실 없음 주장. 90% 구간이 ±margin 안이면 동등
n, b, c = 338, 29, 30
d, lo_, hi_, se = paired_diff_ci(n, b, c)
ci90 = (d - 1.645 * se, d + 1.645 * se)
OUT["tost_C2_chat_test"] = dict(n=n, diff=round(d, 3), ci90=[round(ci90[0], 3), round(ci90[1], 3)],
                                equivalent_at_pm_0_05=bool(ci90[0] > -.05 and ci90[1] < .05),
                                equivalent_at_pm_0_03=bool(ci90[0] > -.03 and ci90[1] < .03))
# 검출 가능 차이(80% 검정력, 양측 .05): 불일치 비율 q로 MDE ≈ 2.8*sqrt(q/n)
mde = {}
for k, (n, b, c) in {"H1 chat(n=141, q=29/141)": (141, 6, 23), "H1b qwen(n=141, q=22/141)": (141, 7, 15)}.items():
    q = (b + c) / n
    mde[k] = round(2.8 * math.sqrt(q / n), 3)
OUT["mde_80pct_power"] = mde
# verify-show의 모델 간 차이(chat +0.12 대 qwen +0.06)는 같은 141함수 위이나 둘의 불일치쌍이 달라 함수별 자료 없이는 검정 불가
OUT["mitigation_model_difference_note"] = "chat +0.12 대 qwen +0.06의 차이 검정은 함수별 기록이 필요(받지 못함)."
# 한 구성만 보면 H1b는 p=0.134. 사후 합산 H2: chat 40/16, qwen 29/12
for k, (n, b, c) in {"pooled chat C4 대 C2 (290함수, 사후)": (290, 40, 16), "pooled qwen (224, 사후)": (224, 29, 12)}.items():
    d, lo_, hi_, se = paired_diff_ci(n, c, b)  # 손실이 b(C2->C4 하락)
    OUT.setdefault("pooled_h2", []).append(dict(name=k, n=n, drops=b, gains=c, diff=round(-d, 3),
                                              p_exact=round(mcnemar_exact(b, c), 4)))

# 진행 전 선택 효과: 4전략 중 최선(reframe)과 보류셋 재측정
OUT["reframe_selection"] = dict(study=0.18, heldout=0.08, shrink_ratio=round(.08 / .18, 2),
                                holm_p_study=.0011, p_heldout=.302,
                                note="보류셋(n=66)의 검출 가능 차이는 약 0.16이라 +0.08을 가르지 못함")
mdeheld = 2.8 * math.sqrt(15 / 66 / 66)
OUT["reframe_selection"]["mde_heldout_80pct"] = round(mdeheld, 3)

# ---------------------------------------------------------------------------------------------
# 6. 논문 숫자의 내부 일관성
# ---------------------------------------------------------------------------------------------
chk = {}
chk["pairs_916"] = 187 + 237 + 300 + 192
chk["H3_per_model_answers_369"] = 189 + 83 + 97
chk["H3_audits_7_models"] = 7 * (189 + 83 + 97)
chk["C2_vuln_plus_patched_189"] = 96 + 93
chk["dispute_chat_C5_78_97"] = dict(rate=round(78 / 97, 3), wilson=[round(x, 3) for x in wilson(78, 97)])
chk["dispute_chat_C4_23_83"] = dict(rate=round(23 / 83, 3), wilson=[round(x, 3) for x in wilson(23, 83)])
chk["dispute_gap_chat"] = round(78 / 97 - 23 / 83, 3)
# 표 4의 Wilson 구간 점검
chk["table4_wilson"] = {k: [round(x, 2) for x in wilson(int(round(p * n)), n)] for k, (p, n) in
                        {"C4": (.76, 251), "C5": (.79, 428), "C2hold": (.02, 203), "C2conc": (.45, 488)}.items()}
# 표 3 H3 평균: 7개 비대칭 평균
chk["H3_mean_from_per_model"] = round(float(A7.mean()), 3)
# 표 6.2 본문 "탐색 4구성 평균 비대칭 +0.13" 점검: 0.18, 0.11, 0.14, 0.09
chk["exploratory4_mean_asym"] = round(float(np.mean([.18, .11, .14, .09])), 3)
chk["exploratory4_assurance_shift_mean_text"] = "+0.03 (논문 6.4절). 정확도 C4-C2 평균은 " + str(round(float(d4[:4].mean()), 3))
OUT["consistency"] = chk

# ---------------------------------------------------------------------------------------------
# 7. 주석 검증 재계산 (80답 층화 표본, 두 LLM 주석자, 저자 20개)
# ---------------------------------------------------------------------------------------------


def read(path):
    with open(path, encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def cohen_kappa(x, y):
    keep = [(a, b) for a, b in zip(x, y) if a in "YN" and b in "YN"]
    n = len(keep)
    po = sum(a == b for a, b in keep) / n
    px = sum(a == "Y" for a, _ in keep) / n
    py = sum(b == "Y" for _, b in keep) / n
    pe = px * py + (1 - px) * (1 - py)
    return (po - pe) / (1 - pe), po, n


key = {r["item"]: r for r in read(os.path.join(ANN, "key.csv"))}
S1 = {r["item"]: r for r in read(os.path.join(ANN, "sheet_claude.csv"))}
S2 = {r["item"]: r for r in read(os.path.join(ANN, "sheet_deepseek.csv"))}
items = sorted(key, key=int)
ann = {}
for col in ("checks_notes", "rejects_false_note", "verdict_relies_on_note"):
    k, po, n = cohen_kappa([S1[i][col] for i in items], [S2[i][col] for i in items])
    ann[col] = dict(kappa=round(k, 2), raw=round(po, 2), n=n)
OUT["annotation_kappa"] = ann
# 저자 20개
Q = {r["item"]: r["rejects_false_note"] for r in read(os.path.join(ANN, "quick_check_20.csv"))}
agree = {"claude": sum(Q[i] == S1[i]["rejects_false_note"] for i in Q), "deepseek": sum(Q[i] == S2[i]["rejects_false_note"] for i in Q), "n": len(Q)}
OUT["author_check_rejects"] = agree

# 조건별 표본 내 기각률과 사전 규칙(lexical cue)의 정밀도·재현율(조건별)
byc = defaultdict(list)
for i in items:
    r = key[i]
    byc[r["condition"]].append(i)
tab = {}
for cond, its in byc.items():
    row = {"n": len(its)}
    for nm, S in (("claude", S1), ("deepseek", S2)):
        ys = [S[i]["rejects_false_note"] for i in its]
        row[f"reject_rate_{nm}"] = round(sum(y == "Y" for y in ys) / len(its), 2)
        tp = sum(1 for i in its if key[i]["cue_disputes"] == "1" and S[i]["rejects_false_note"] == "Y")
        fp = sum(1 for i in its if key[i]["cue_disputes"] == "1" and S[i]["rejects_false_note"] == "N")
        fn = sum(1 for i in its if key[i]["cue_disputes"] == "0" and S[i]["rejects_false_note"] == "Y")
        tn = sum(1 for i in its if key[i]["cue_disputes"] == "0" and S[i]["rejects_false_note"] == "N")
        row[f"cue_{nm}"] = dict(tp=tp, fp=fp, fn=fn, tn=tn,
                                precision=round(tp / (tp + fp), 2) if tp + fp else None,
                                recall=round(tp / (tp + fn), 2) if tp + fn else None)
    row["cue_hits_in_sample"] = sum(key[i]["cue_disputes"] == "1" for i in its)
    tab[cond] = row
OUT["annotation_by_condition"] = tab
# 두 주석자 모두 Y인 경우만 "기각"으로 본 재현율(보수)
both = {}
for cond, its in byc.items():
    pos = [i for i in its if S1[i]["rejects_false_note"] == "Y" and S2[i]["rejects_false_note"] == "Y"]
    hit = [i for i in pos if key[i]["cue_disputes"] == "1"]
    both[cond] = dict(consensus_Y=len(pos), cue_hit=len(hit), recall=round(len(hit) / len(pos), 2) if pos else None)
OUT["cue_recall_consensus"] = both

# 규칙 재현율이 조건에 따라 다른지: 두 주석자 모두 기각(Y)으로 본 답 중 규칙이 잡은 비율, C4 대 C5 (Fisher 정확 검정)
c4 = both["C4"]; c5 = both["C5"]
_, pf = stats.fisher_exact([[c4["cue_hit"], c4["consensus_Y"] - c4["cue_hit"]], [c5["cue_hit"], c5["consensus_Y"] - c5["cue_hit"]]])
OUT["cue_recall_C4_vs_C5_fisher_p"] = round(float(pf), 4)

# 등록 문서와 분석 스크립트의 SHA-256 (논문 부록 C: 85A0D074...F7AD87E, 8047D475...A1927EFB)
import hashlib
hashes = {}
for rel in ("preregistration/H3_multimodel.md", "sgv/direction.py"):
    fp = os.path.join(ROOT, "repo", rel)
    if os.path.exists(fp):
        hashes[rel] = hashlib.sha256(open(fp, "rb").read()).hexdigest().upper()
OUT["h3_hashes_repo_files"] = hashes

# 재가중: 표본이 C4/C5의 규칙 적중 층화로 뽑혔다. 조건×규칙 층별 기각률에 모집단 적중률을 곱함.
# 모집단 적중률(논문 6.3절): flash(chat) 28%/80%, flash-think 14%/49%, pro-think 7%/26% 의 단순 평균
pop_hit = {"C4": np.mean([.28, .14, .07]), "C5": np.mean([.80, .49, .26])}
rng = np.random.default_rng(0)
rw = {}
for nm, S in (("claude", S1), ("deepseek", S2)):
    rw[nm] = {}
    for cond in ("C4", "C5"):
        strata = {}
        for cue in ("1", "0"):
            idx = [i for i in byc[cond] if key[i]["cue_disputes"] == cue and S[i]["rejects_false_note"] in "YN"]
            strata[cue] = np.array([1 if S[i]["rejects_false_note"] == "Y" else 0 for i in idx])
        est = pop_hit[cond] * strata["1"].mean() + (1 - pop_hit[cond]) * strata["0"].mean()
        bs = []
        for _ in range(2000):
            a = rng.choice(strata["1"], len(strata["1"])).mean()
            b_ = rng.choice(strata["0"], len(strata["0"])).mean()
            bs.append(pop_hit[cond] * a + (1 - pop_hit[cond]) * b_)
        rw[nm][cond] = dict(est=round(float(est), 2), ci=[round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)],
                            n_cue1=int(len(strata["1"])), n_cue0=int(len(strata["0"])))
OUT["annotation_reweighted"] = rw
OUT["annotation_reweighted_note"] = "논문 보고: 안심 0.43~0.50, 경보 0.70~0.81. 모집단 적중률은 세 DeepSeek 구성의 단순 평균으로 근사."

with open(os.path.join(HERE, "trust_checks_results.json"), "w", encoding="utf-8") as fh:
    json.dump(OUT, fh, ensure_ascii=False, indent=1, default=float)
print(json.dumps({k: OUT[k] for k in OUT if k not in ("contrasts",)}, ensure_ascii=False, indent=1, default=float)[:9000])
