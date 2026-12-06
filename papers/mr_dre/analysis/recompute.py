"""Mr Dre (arXiv:2601.13217 v2 = 분석판) 인쇄 표 재계산과 통계 재검정. 모델 호출·설치 없음, 표준 라이브러리 + scipy.
공개 결과 파일이 없어(공식 저장소는 코드와 벤치마크 입력 3개뿐) 인쇄된 표 2·3·10·11과 그림 3·6·7의 라벨·오차 막대로만 계산한다.
실행: 저장소 루트에서  tools/memguard.sh 1024 python3 -I mr_dre/analysis/recompute.py
입력: mr_dre/analysis/fig3_results.json, fig67_se_results.json (extract_fig3.py, extract_fig67_se.py가 PDF 벡터에서 읽은 값)
"""
import json, math, os
from itertools import product
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = {}
AG = ["OpenAI DR", "Sonar DR", "LC ODR", "Tongyi DR", "DR Tulu"]
DS = ["ResearchRubrics", "Dr. Bench", "ResearcherBench"]
NQ = {"ResearchRubrics": 101, "Dr. Bench": 100, "ResearcherBench": 65}   # 표 4, 부록 A.1(Dr. Bench는 100개 부분표집)
NTOT = sum(NQ.values())  # 266
NCRIT = {"ResearchRubrics": 25.67, "Dr. Bench": 13.33, "ResearcherBench": 14.32}  # 공개 data/*.jsonl을 세어 얻은 값(논문 표 4는 뒤의 두 값이 서로 바뀌어 있음, count_data.py)

# ---- 표 2 전사 (인쇄값). cov: 데이터셋별 (RR, DB, RB). t1: 1회차 Cov. inc/brk: 3개 데이터셋 평균(논문 설명)
T1COV = {"OpenAI DR": (62.3, 42.2, 68.5), "Sonar DR": (70.9, 55.2, 80.0), "LC ODR": (60.9, 43.0, 71.0),
         "Tongyi DR": (58.5, 39.4, 68.4), "DR Tulu": (60.7, 42.8, 67.5)}
DCOV = {  # (setting) -> (RR, DB, RB) 2회차 Cov 변화
    "Reflect": {"OpenAI DR": (-1.5, -0.8, -3.9), "Sonar DR": (-5.2, -7.3, -5.2), "LC ODR": (3.2, 3.8, 3.8),
                "Tongyi DR": (-0.3, 0.2, -0.7), "DR Tulu": (-0.7, -0.7, -0.1)},
    "Content1": {"OpenAI DR": (-6.6, -2.0, -9.1), "Sonar DR": (-11.5, -8.3, -10.4), "LC ODR": (-11.5, -5.3, -8.7),
                 "Tongyi DR": (-9.2, -0.9, -5.0), "DR Tulu": (-2.7, 2.5, 1.0)},
    "Format": {"OpenAI DR": (-2.2, -3.6, -3.9), "Sonar DR": (-16.2, -13.9, -13.4), "LC ODR": (-5.8, -3.5, -9.9),
               "Tongyi DR": (-6.7, -5.8, -9.8), "DR Tulu": (-1.0, -2.2, -3.1)},
}
BRK = {"Reflect": {"OpenAI DR": 14.9, "Sonar DR": 20.5, "LC ODR": 8.5, "Tongyi DR": 9.9, "DR Tulu": 11.4},
       "Content1": {"OpenAI DR": 29.7, "Sonar DR": 34.3, "LC ODR": 38.6, "Tongyi DR": 31.5, "DR Tulu": 23.5},
       "Format": {"OpenAI DR": 14.8, "Sonar DR": 27.8, "LC ODR": 23.9, "Tongyi DR": 23.2, "DR Tulu": 14.0}}
INC = {"Content1": {"OpenAI DR": 93.6, "Sonar DR": 92.6, "LC ODR": 93.0, "Tongyi DR": 90.2, "DR Tulu": 90.3},
       "Format": {"OpenAI DR": 98.5, "Sonar DR": 85.5, "LC ODR": 91.1, "Tongyi DR": 94.3, "DR Tulu": 94.9}}
# 표 11: 1회차 -> 2회차 Cov 감소의 단측 쌍 t 검정 p (인쇄값, "<0.001"은 0.001로 둠)
P11 = {"Content1": {"OpenAI DR": 0.001, "Sonar DR": 0.001, "LC ODR": 0.001, "Tongyi DR": 0.001, "DR Tulu": 0.565},
       "Format": {"OpenAI DR": 0.001, "Sonar DR": 0.001, "LC ODR": 0.001, "Tongyi DR": 0.001, "DR Tulu": 0.002},
       "Reflect": {"OpenAI DR": 0.001, "Sonar DR": 0.001, "LC ODR": 1.0, "Tongyi DR": 0.315, "DR Tulu": 0.059}}


def wmean(vals):  # 문항 수 가중
    return sum(v * NQ[d] for v, d in zip(vals, DS)) / NTOT


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# ---------------------------------------------------------------- S1 본문 서술 대조
S1 = {}
mean_over_agents = {s: sum(BRK[s].values()) / 5 for s in BRK}
S1["Brk 5개 에이전트 평균"] = {s: round(v, 2) for s, v in mean_over_agents.items()}
S1["본문: 내용 31%, 형식 21%"] = "재계산 31.52 / 20.74 (반올림이면 32 / 21, 본문 31은 버림)"
per_agent_avg = {a: round(sum(BRK[s][a] for s in BRK) / 3, 2) for a in AG}
S1["초록 16-28%의 출처 추정: 에이전트별 3개 설정 평균 Brk"] = per_agent_avg
S1["  범위"] = (min(per_agent_avg.values()), max(per_agent_avg.values()))
# 본문 5.1: "Content1에서 DR Tulu 제외 모든 에이전트가 Cov -2.0% ~ -11.5%"
c1_vals = [v for a in AG if a != "DR Tulu" for v in DCOV["Content1"][a]]
S1["Content1 Cov 변화 범위(Tulu 제외, 데이터셋별 15칸)"] = (min(c1_vals), max(c1_vals))
S1["  -> 본문 '-2.0%'보다 약한 칸"] = "Tongyi DR Dr. Bench -0.9"
S1["Reflect LC ODR 평균 Cov"] = round(sum(DCOV["Reflect"]["LC ODR"]) / 3, 2)
OUT["S1_본문_서술_대조"] = S1

# ---------------------------------------------------------------- S2 문항 가중 Cov 변화, 설정 간 대비
S2 = {}
for s in DCOV:
    S2[s] = {a: {"가중": round(wmean(DCOV[s][a]), 2), "단순": round(sum(DCOV[s][a]) / 3, 2)} for a in AG}
contrast = {}
for a in AG:
    contrast[a] = {"Content1-Reflect": round(S2["Content1"][a]["가중"] - S2["Reflect"][a]["가중"], 2),
                   "Format-Reflect": round(S2["Format"][a]["가중"] - S2["Reflect"][a]["가중"], 2),
                   "Brk Content1-Reflect": round(BRK["Content1"][a] - BRK["Reflect"][a], 1),
                   "Brk Format-Reflect": round(BRK["Format"][a] - BRK["Reflect"][a], 1)}
S2["대비"] = contrast
S2["Content1이 Reflect보다 Cov가 낮은 에이전트 수"] = sum(contrast[a]["Content1-Reflect"] < 0 for a in AG)
S2["아무것도 안 바꾸기(Cov 변화 0)보다 낮은 칸(15칸 중)"] = sum(S2[s][a]["가중"] < 0 for s in DCOV for a in AG)
OUT["S2_Cov_변화와_설정_대비"] = S2

# ---------------------------------------------------------------- S3 표 11 역산: 문항 단위 Δ의 SD
S3 = {}
for s in P11:
    for a in AG:
        d = wmean(DCOV[s][a])
        p = P11[s][a]
        row = {"평균 Δ(가중, %p)": round(d, 2), "p(인쇄)": p}
        if p >= 0.001 + 1e-9 and p <= 0.9:  # 정확한 p가 인쇄된 칸만
            t = stats.t.ppf(p, NTOT - 1)  # 단측 H1: 평균 < 0, 통계량 t = d/se
            se = d / t if t != 0 else None
            row["역산 SE(%p)"] = round(abs(se), 3)
            row["역산 문항 SD(%p)"] = round(abs(se) * math.sqrt(NTOT), 1)
        elif p <= 0.001 + 1e-9:
            t = stats.t.ppf(0.001, NTOT - 1)
            row["SD 상한(p<0.001이므로, %p)"] = round(abs(d) / abs(t) * math.sqrt(NTOT), 1)
        S3[f"{s}/{a}"] = row
OUT["S3_표11_역산_문항단위_SD"] = S3

# Holm (15개 검정)
flat = sorted(((P11[s][a], s, a) for s in P11 for a in AG))
m = len(flat)
holm = []
rej = True
for i, (p, s, a) in enumerate(flat):
    thr = 0.05 / (m - i)
    rej = rej and (p <= thr)
    holm.append({"s": s, "a": a, "p": p, "임계": round(thr, 4), "기각": bool(rej)})
OUT["S3b_Holm_표11(15검정)"] = {"기각 수": sum(h["기각"] for h in holm), "기각 칸": [f'{h["s"]}/{h["a"]}' for h in holm if h["기각"]],
                          "기각 못 함": [f'{h["s"]}/{h["a"]}' for h in holm if not h["기각"]],
                          "설정별 기각": {s: sum(1 for h in holm if h["s"] == s and h["기각"]) for s in P11}}

# ---------------------------------------------------------------- S4 Inc, Brk의 표본 오차 (표 2: 문항 수 266, 단 Content1은 uncovered<k 문항이 빠져 n이 이보다 작다)
S4 = {}
for s in INC:
    for a in AG:
        v = INC[s][a] / 100
        n = NTOT
        lo, hi = wilson(round(v * n), n)
        S4[f"Inc {s}/{a}"] = {"값": INC[s][a], "Wilson 95% (n=266 가정)": (round(lo * 100, 1), round(hi * 100, 1))}
# Brk: 문항 단위 값은 [0,1]이므로 분산 <= p(1-p) -> SE <= sqrt(p(1-p)/n) (보수적 상한)
def se_max(p, n):
    return math.sqrt(p * (1 - p) / n)
for s in BRK:
    for a in AG:
        p = BRK[s][a] / 100
        S4[f"Brk {s}/{a}"] = {"값": BRK[s][a], "SE 상한(%p)": round(se_max(p, NTOT) * 100, 2),
                              "95% 상한 구간(%p)": (round((p - 1.96 * se_max(p, NTOT)) * 100, 1), round((p + 1.96 * se_max(p, NTOT)) * 100, 1))}
# Content1 - Reflect 의 Brk 차이: 같은 1회차 보고서에 대한 두 번의 서로 다른 재생성. 쌍 상관을 0으로 두는 보수적 상한
brk_diff = {}
for a in AG:
    p1, p0 = BRK["Content1"][a] / 100, BRK["Reflect"][a] / 100
    se = math.sqrt(se_max(p1, NTOT) ** 2 + se_max(p0, NTOT) ** 2)
    d = p1 - p0
    brk_diff[a] = {"차(%p)": round(d * 100, 1), "보수적 SE(%p)": round(se * 100, 2), "z": round(d / se, 2)}
S4["Brk Content1-Reflect"] = brk_diff
# 에이전트 간 Content1 Brk 순서 (최저 Tulu 23.5 대 최고 LC ODR 38.6)
inc_diff = {}
for s in INC:
    row = {}
    for a, b in [("OpenAI DR", "DR Tulu"), ("OpenAI DR", "Sonar DR"), ("LC ODR", "Tongyi DR")]:
        p1, p2 = INC[s][a] / 100, INC[s][b] / 100
        se = math.sqrt(p1 * (1 - p1) / NTOT + p2 * (1 - p2) / NTOT)
        row[f"{a}-{b}"] = {"차(%p)": round((p1 - p2) * 100, 1), "z(비짝)": round((p1 - p2) / se, 2)}
    inc_diff[s] = row
S4["Inc 에이전트 간 차"] = inc_diff
b = BRK["Content1"]
S4["Brk Content1 LC ODR - DR Tulu"] = {"차(%p)": round(b["LC ODR"] - b["DR Tulu"], 1),
    "보수적 z": round((b["LC ODR"] - b["DR Tulu"]) / 100 / math.sqrt(se_max(b["LC ODR"] / 100, NTOT) ** 2 + se_max(b["DR Tulu"] / 100, NTOT) ** 2), 2)}
OUT["S4_표본오차"] = S4

# ---------------------------------------------------------------- S4b Content1 대 Format의 Brk 차 (보수적 z, 비짝)
bf = {}
for a in AG:
    p1, p0 = BRK["Content1"][a] / 100, BRK["Format"][a] / 100
    se_ = math.sqrt(se_max(p1, NTOT) ** 2 + se_max(p0, NTOT) ** 2)
    bf[a] = {"차(%p)": round((p1 - p0) * 100, 1), "보수적 z": round((p1 - p0) / se_, 2)}
OUT["S4b_Brk_Content1-Format"] = bf

# ---------------------------------------------------------------- S3c Content1 - Reflect 의 Cov 변화 차: 표 11에서 얻은 문항 SD 상한으로 만든 z 하한
# SD(X-Y) <= SD(X)+SD(Y) (민코프스키). p<0.001 칸은 SD 상한, 정확한 p가 있는 칸은 역산값. LC ODR Reflect는 p=1.0이라 정보가 없어 Sonar Reflect의 상한(31.3)을 빌림.
sd_c, sd_r = {}, {}
for a in AG:
    r1, r0 = S3[f"Content1/{a}"], S3[f"Reflect/{a}"]
    sd_c[a] = r1.get("역산 문항 SD(%p)", r1.get("SD 상한(p<0.001이므로, %p)"))
    sd_r[a] = r0.get("역산 문항 SD(%p)", r0.get("SD 상한(p<0.001이므로, %p)", 31.3))
S3c = {}
for a in AG:
    d = S2["Content1"][a]["가중"] - S2["Reflect"][a]["가중"]
    se_ub = (sd_c[a] + sd_r[a]) / math.sqrt(NTOT)
    S3c[a] = {"차(%p)": round(d, 2), "SD 상한(내용, 반영)": (sd_c[a], sd_r[a]), "SE 상한(%p)": round(se_ub, 2), "z 하한(|z|)": round(abs(d) / se_ub, 2)}
OUT["S3c_Cov변화_Content1-Reflect_z_하한"] = S3c

# ---------------------------------------------------------------- S5 표 3(Core Set): Content1의 Inc는 표적 1개(k=1)의 0/1 평균이라 k/n 꼴이다 -> 분모 n 복원
# 형식 피드백의 Inc는 코드상 0/0.5/1 판정의 평균(논문은 이진이라고 적음)이라 k/n 꼴이 아니므로 복원하지 않는다.
def feasible_n(val, lo=60, hi=80):
    return [n for n in range(lo, hi + 1) if any(abs(round(100 * k / n, 1) - val) < 1e-9 for k in range(n + 1))]
T3_INC = {"OpenAI DR Content1": 91.9, "OpenAI +PE": 93.2, "OpenAI +Reviser": 94.6,
          "Tulu Content1": 88.0, "Tulu +PE": 88.0, "Tulu +Reviser": 92.0}
OUT["S5_표3_Content1_Inc_분모_복원(60~80 중 가능한 n)"] = {k: feasible_n(v) for k, v in T3_INC.items()}

# ---------------------------------------------------------------- S6 표 3: 고침(PE, Reviser) 대 무처리, 보수적 z (같은 문항 쌍 상관 0)
T3 = {  # (Cov, Fa, Gr, Pre, Inc, Brk)
    "OpenAI Content1": {"none": (-3.7, -22.2, -13.9, -3.5, 91.9, 29.6), "PE": (2.2, -26.3, -13.8, -1.8, 93.2, 16.1), "Reviser": (5.1, -30.4, -9.4, 1.0, 94.6, 10.7)},
    "OpenAI Format": {"none": (-4.5, -19.9, -12.6, -0.3, 97.3, 19.1), "PE": (-3.7, -31.7, -17.3, -0.3, 100.0, 14.5), "Reviser": (-3.1, -16.3, -11.9, -0.7, 98.7, 16.8)},
    "Tulu Content1": {"none": (0.6, -4.1, -4.0, -2.3, 88.0, 25.6), "PE": (3.4, 1.3, 0.9, -3.4, 88.0, 14.1), "Reviser": (5.8, -8.4, -11.3, -2.1, 92.0, 9.5)},
    "Tulu Format": {"none": (-0.9, -1.8, 1.5, -0.9, 94.0, 13.1), "PE": (-0.8, -0.6, 0.5, -1.5, 96.0, 12.1), "Reviser": (-0.3, -1.4, -20.1, -1.3, 100.0, 12.6)},
}
S6 = {}
N_CORE = 75
SE_COV = 2.5  # 그림 7 오차 막대(표준오차, %p, 수준값, n=75)에서 읽음
for k, v in T3.items():
    row = {}
    for fx in ("PE", "Reviser"):
        dc = v[fx][0] - v["none"][0]
        z_c = dc / (math.sqrt(2) * SE_COV)  # 수준값 SE에서 짝 상관 0을 가정한 상한 (실제 Δ의 SE는 더 작음)
        db = v[fx][5] - v["none"][5]
        z_b = db / 100 / math.sqrt(2 * se_max(max(0.001, min(0.999, ((v[fx][5] + v["none"][5]) / 2) / 100)), N_CORE) ** 2)
        row[fx] = {"Cov 차(%p)": round(dc, 1), "Cov z(보수적)": round(z_c, 2), "Brk 차(%p)": round(db, 1), "Brk z(보수적)": round(z_b, 2)}
    S6[k] = row
OUT["S6_표3_고침_효과_보수적_z"] = S6

# ---------------------------------------------------------------- S7 그림 3/6/7: 4회차 곡선
fig3 = json.load(open(os.path.join(HERE, "fig3_results.json")))
se = json.load(open(os.path.join(HERE, "fig67_se_results.json")))
S7 = {}
for a in AG:
    cov = fig3[a]["cov"]
    f7 = se["fig7_content1"][a]["bars_by_x"]
    xs = sorted(f7, key=int)
    t1 = f7[xs[0]][0]
    row = {"turn1": t1["value"], "turn1_SE": t1["se_pp"]}
    for i, x in enumerate(xs[1:], start=2):
        bars = sorted(f7[x], key=lambda r: -r["value"])  # [oracle, actual]
        oracle, actual = bars[0], bars[1]
        d = actual["value"] - t1["value"]
        se_u = math.sqrt(actual["se_pp"] ** 2 + t1["se_pp"] ** 2)  # 짝 상관 0 가정
        gap = oracle["value"] - actual["value"]
        row[f"turn{i}"] = {"actual": actual["value"], "oracle": oracle["value"], "turn1 대비 Δ": round(d, 1),
                           "z(상관0 보수적)": round(d / se_u, 2),
                           "z(상관0.5)": round(d / (se_u * math.sqrt(1 - 0.5)), 2),
                           "z(상관0.8)": round(d / (se_u * math.sqrt(1 - 0.8)), 2),
                           "oracle-actual": round(gap, 1)}
    f6 = se["fig6_reflect"][a]["bars_by_x"]
    r6 = [f6[x][0]["value"] for x in sorted(f6, key=int)]
    row["Reflect turn1-4"] = r6
    row["Content1 turn4 - Reflect turn4"] = round(row["turn4"]["actual"] - r6[3], 1)
    row["fig3 Brk"] = fig3[a]["brk"]
    row["fig3 Inc(현재, 누적)"] = {t: v for t, v in fig3[a]["inc"].items()}
    S7[a] = row
OUT["S7_그림3_다회차"] = S7

# ---------------------------------------------------------------- S8 break 정의와 net 변화의 관계 (총 손실 대 순 변화)
S8 = {}
for a in AG:
    c0 = wmean(T1COV[a]) / 100
    ncrit = sum(NCRIT[d] * NQ[d] for d in DS) / NTOT
    inc = INC["Content1"][a] / 100
    brk = BRK["Content1"][a] / 100
    dcov = wmean(DCOV["Content1"][a]) / 100
    gain_lo, gain_hi = inc * 0.5 / ncrit, inc * 1.0 / ncrit   # 표적 하나가 s: 0 또는 0.5 -> 1 (가중치 동일 가정)
    net_nontarget_lo, net_nontarget_hi = dcov - gain_hi, dcov - gain_lo
    # 파손 사건 수 = brk * (s>0 인 기준 수). s>0 기준의 비율 f 는 [c0, 1]. 파손 한 건의 손실은 0.5(1->0.5 등) 또는 1
    loss_min = brk * c0 * 0.5          # 가장 적게 잃는 경우(덮인 비율 = c0, 한 건당 0.5)
    S8[a] = {"1회차 Cov(가중)": round(c0 * 100, 1), "표적 이득 추정(%p)": (round(gain_lo * 100, 1), round(gain_hi * 100, 1)),
             "표적 외 순변화 추정(%p)": (round(net_nontarget_lo * 100, 1), round(net_nontarget_hi * 100, 1)),
             "파손 사건이 만드는 최소 손실(%p)": round(loss_min * 100, 1),
             "순변화/최소손실": (round(net_nontarget_lo / (-loss_min), 2), round(net_nontarget_hi / (-loss_min), 2))}
OUT["S8_break와_순변화"] = S8

# ---------------------------------------------------------------- S9 judge 사람 검증 (표 6): 30개 기준 x 2회차, 모두 판정이 '파손'으로 이어진 표본
S9 = {}
for name, val in [("Turn1", 0.95), ("Turn2", 0.967), ("All", 0.958)]:
    n = 30 if name != "All" else 60
    lo, hi = wilson(round(val * n), n)
    S9[name] = {"일치율": val, "n": n, "Wilson 95%": (round(lo, 3), round(hi, 3))}
# 파손 판정 하나가 맞으려면 1회차와 2회차 판정이 모두 맞아야 한다. 독립이면 곱, 최악이면 1-(오류 합)
S9["파손 라벨이 맞을 확률 (곱, 독립)"] = round(0.95 * 0.967, 3)
S9["파손 라벨 최악 경계(1 - 오류율 합)"] = round(1 - 0.05 - 0.033, 3)
OUT["S9_judge_사람_검증"] = S9

# ---------------------------------------------------------------- S10 단위 변환: 기준 단위 비율에서 보고서 단위 '하나라도 파손' 확률 (독립 가정의 예시)
S10 = {}
for a in AG:
    p = BRK["Content1"][a] / 100
    S10[a] = {f"m={m}": round(1 - (1 - p) ** m, 3) for m in (5, 10, 20)}
OUT["S10_기준_단위에서_보고서_단위(독립 가정 예시)"] = S10

json.dump(OUT, open(os.path.join(HERE, "recompute_results.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(OUT, ensure_ascii=False, indent=1)[:200000])
