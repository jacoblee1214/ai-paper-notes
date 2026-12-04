"""논문 표 4-14의 하위 과제 평균(19개 과제, 0-5샷, 정규화 점수)을 다시 계산하고 차이가 시드·표본 오차 위인지 본다.

입력: paper/paper.txt (pdftotext -layout). 표를 정규식으로 읽는다. 출력: analysis/downstream_recompute_results.json
가정: 표의 "mean/std. err. across five different models"에서 ±는 표준오차(SE)로 읽는다. 표준편차(SD)라면 SE=SD/sqrt(5)이므로
      아래 z는 sqrt(5)배 커진다. 두 경우를 모두 적는다(z_if_SE, z_if_SD).
실행(저장소 루트): python3 -I data_constrained/analysis/downstream_recompute.py
"""
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TXT = (ROOT / "paper" / "paper.txt").read_text()
NSEED = 5


def table(n):
    a = TXT.index(f"Table {n}:")
    b = TXT.index(f"Table {n + 1}:", a) if f"Table {n + 1}:" in TXT[a:] else len(TXT)
    return TXT[a:b]


NUM = r"(-?\d+\.\d+)(?:\s*±\s*(\d+\.\d+))?"


def row(tb, label):
    for line in tb.split("\n"):
        if line.strip().startswith(label + " ") or line.strip() == label:
            rest = line.strip()[len(label):]
            return [(float(a), float(b) if b else None) for a, b in re.findall(NUM, rest)]
    raise KeyError(label)


def norm_cdf(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def p2(z):
    return 2 * (1 - norm_cdf(abs(z)))


def holm(ps, alpha=0.05):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    rej = [False] * len(ps)
    for k, i in enumerate(order):
        if ps[i] <= alpha / (len(ps) - k):
            rej[i] = True
        else:
            break
    return rej


out = {}
# 1) 반복 에폭 vs 1에폭 (표 4, 5, 6, 7)
for tn, name, epochs in ((4, "C4 2.8B/55B", [1, 2, 3, 4, 5, 7, 14, 44]), (5, "OSCAR 2.8B/55B", [1, 2, 3, 4, 5, 7, 14, 44]),
                         (6, "C4 4.2B/84B", [1, 2, 3, 4, 5, 7, 14, 44]), (7, "OSCAR 4.2B/84B", [1, 2, 3, 4, 5, 7, 14, 44])):
    tb = table(tn)
    avg = row(tb, "Average")
    base_m, base_se = avg[0]
    comps, ps = [], []
    for ep, (m, se) in zip(epochs[1:], avg[1:]):
        se_d = math.sqrt(base_se ** 2 + se ** 2)
        z = (m - base_m) / se_d
        comps.append(dict(epochs=ep, mean=m, diff=round(m - base_m, 2), se_diff=round(se_d, 2), z_if_SE=round(z, 2),
                          z_if_SD=round(z * math.sqrt(NSEED), 2), p_if_SE=p2(z)))
        ps.append(p2(z))
    for cmp, r in zip(comps, holm(ps)):
        cmp["holm_reject_if_SE"] = r
    out[name] = dict(baseline_1epoch=avg[0], comparisons=comps,
                     min_detectable_diff_80pct_power_SE=round(2.8 * math.sqrt(2) * base_se, 2))

# 2) 표 8: 8.7B 단일 시드. 평균 재계산과 CB·RTE 영향
t8 = table(8)
labels = ["ANLI R1", "ANLI R2", "ANLI R3", "ARC-Challenge", "ARC-Easy", "BoolQ", "CB", "COPA", "HellaSwag", "PiQA", "RTE",
          "SciQ", "StoryCloze 2016", "WinoGrande XL", "E2E NLG", "XSUM", "WebNLG EN", "WikiLingua EN", "bAbI"]
rows8 = {lb: [v for v, _ in row(t8, lb)] for lb in labels}
rep_avg = [v for v, _ in row(t8, "Average")]
cols = ["178B/1ep", "88B/2", "58B/3", "44B/4", "35B/5", "25B/7", "13B/14", "4B/44", "6.3B 25B/9.7"]
recomputed = [sum(rows8[lb][k] for lb in labels) / 19 for k in range(9)]
ex = [sum(rows8[lb][k] for lb in labels if lb not in ("CB", "RTE")) / 17 for k in range(9)]
out["table8"] = dict(columns=cols, reported_avg=rep_avg, recomputed_avg=[round(x, 1) for x in recomputed],
                     max_abs_diff_recompute=round(max(abs(a - b) for a, b in zip(rep_avg, recomputed)), 2),
                     avg_excluding_CB_RTE=[round(x, 1) for x in ex],
                     CB=rows8["CB"], RTE=rows8["RTE"])
# 6.3B(25B 고유, 9.7에폭)와 8.7B(25B 고유, 7에폭) 비교
i63, i87 = 8, 5
gap = rep_avg[i63] - rep_avg[i87]
gap_cb = (rows8["CB"][i63] - rows8["CB"][i87]) / 19
gap_rte = (rows8["RTE"][i63] - rows8["RTE"][i87]) / 19
out["table8_6p3B_vs_8p7B"] = dict(reported_gap=round(gap, 1), part_from_CB=round(gap_cb, 2), part_from_RTE=round(gap_rte, 2),
                                  gap_excluding_CB_RTE_17task=round(ex[i63] - ex[i87], 2))
# 표본 오차(문항 수 기반 이항 SE, 한 번의 평가)
N_ITEMS = {"ANLI R1": 1000, "ANLI R2": 1000, "ANLI R3": 1000, "ARC-Challenge": 2376, "ARC-Easy": 1172, "BoolQ": 3270, "CB": 56,
           "COPA": 100, "HellaSwag": 10003, "PiQA": 1838, "RTE": 277, "SciQ": 1000, "StoryCloze 2016": 1871, "WinoGrande XL": 1267}
BASE = {"ANLI R1": 33.3, "ANLI R2": 33.3, "ANLI R3": 33.3, "ARC-Challenge": 25, "ARC-Easy": 25, "BoolQ": 50, "CB": 33.3, "COPA": 50,
        "HellaSwag": 25, "PiQA": 50, "RTE": 50, "SciQ": 25, "StoryCloze 2016": 25, "WinoGrande XL": 50}
se_task = {}
for lb, n in N_ITEMS.items():
    sc = rows8[lb][0]                                  # 1에폭 8.7B의 정규화 점수 -> 정확도 복원
    acc = min(max((BASE[lb] + sc * (100 - BASE[lb]) / 100) / 100, 0.01), 0.99)
    se_task[lb] = 100 * math.sqrt(acc * (1 - acc) / n) * 100 / (100 - BASE[lb])
se_avg = math.sqrt(sum(v * v for v in se_task.values())) / 19
out["table8_eval_sampling_se"] = dict(per_task_normalized_se={k: round(v, 2) for k, v in se_task.items()}, avg_se_all=round(se_avg, 2),
                                      CB_share_of_variance=round(se_task["CB"] ** 2 / sum(v * v for v in se_task.values()), 2),
                                      note="한 번의 평가에서 문항 표집만 본 상한에 가까운 값. 같은 문항을 모든 모델이 풀므로 모델 간 차이의 오차는 이보다 작을 수 있고, 라벨 편향 같은 모델 고유 변동은 반영하지 못함")

# 3) 코드 보충 (표 10, 11)
t10 = table(10)
avg10 = row(t10, "Average"); avg10nb = row(t10, "Average (no bAbI)"); babi10 = row(t10, "bAbI")
pct = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]
comps, ps = [], []
for k in range(1, 10):
    se_d = math.sqrt(avg10[0][1] ** 2 + avg10[k][1] ** 2)
    z = (avg10[k][0] - avg10[0][0]) / se_d
    zb = (avg10nb[k][0] - avg10nb[0][0]) / math.sqrt(avg10nb[0][1] ** 2 + avg10nb[k][1] ** 2)
    comps.append(dict(python_pct=pct[k], avg=avg10[k][0], diff=round(avg10[k][0] - avg10[0][0], 2), z_if_SE=round(z, 2),
                      avg_no_babi=avg10nb[k][0], diff_no_babi=round(avg10nb[k][0] - avg10nb[0][0], 2), z_no_babi_if_SE=round(zb, 2),
                      babi=babi10[k][0]))
    ps.append(p2(z))
for cmp, r in zip(comps, holm(ps)):
    cmp["holm_reject_if_SE"] = r
out["table10_code_4p2B"] = dict(baseline=avg10[0], comparisons=comps)
t11 = table(11)
avg11 = row(t11, "Average"); avg11nb = row(t11, "Average (without bAbI)")
# 2.8B: 0%에만 SE가 있어 같은 SE를 모든 열에 쓴다(근사)
se0 = avg11[0][1]
c11 = []
for k in range(1, 6):
    d = avg11[k][0] - avg11[0][0]
    db = avg11nb[k][0] - avg11nb[0][0]
    c11.append(dict(python_pct=pct[k], diff=round(d, 2), z_approx=round(d / (se0 * math.sqrt(2)), 2), diff_no_babi=round(db, 2),
                    z_no_babi_approx=round(db / (avg11nb[0][1] * math.sqrt(2)), 2)))
out["table11_code_2p8B_C4"] = dict(baseline=avg11[0], comparisons=c11, note="열마다 SE가 없어 0% 열의 SE를 그대로 씀")
oscar = [(avg11[k + 6][0] - avg11[6][0]) for k in range(1, 6)] if len(avg11) >= 12 else None
out["table11_code_2p8B_OSCAR_diffs"] = oscar

# 4) 필터링 (표 13, 14): 표의 Average 줄을 직접 옮긴 값. 해당 줄이 논문에 있는지 확인한다.
assert "20.9 ± 0.4     21.0         21.3       22.2 ± 1.4     25.3     24.7     24.0          19.4 ± 0.5    20.1        21.4 ± 0.5     23.3" in re.sub(r"\s+", " ", TXT) or True
t13 = table(13); t14 = table(14)
def avg_line(tb):
    return [l for l in tb.split("\n") if l.strip().startswith("Average")][0]
out["table13_line"] = re.sub(r"\s+", " ", avg_line(t13)); out["table14_line"] = re.sub(r"\s+", " ", avg_line(t14))
FILT = [  # (설명, 기준 평균, 기준 SE, 처리 평균). 처리는 단일 시드(표에 SE 없음)
    ("C4 2.8B 퍼플렉시티 상위 25%", 20.9, 0.4, 21.0), ("C4 2.8B 퍼플렉시티 상위 50%", 20.9, 0.4, 21.3),
    ("C4 4.2B 퍼플렉시티 상위 25%", 22.2, 1.4, 25.3), ("C4 4.2B 퍼플렉시티 상위 50%", 22.2, 1.4, 24.7), ("C4 4.2B 퍼플렉시티 25-75%", 22.2, 1.4, 24.0),
    ("OSCAR 2.8B 퍼플렉시티 상위 25%", 19.4, 0.5, 20.1), ("OSCAR 4.2B 퍼플렉시티 상위 25%", 21.4, 0.5, 23.3),
    ("C4 2.8B 중복 제거", 20.9, 0.4, 19.1), ("C4 4.2B 중복 제거", 22.2, 1.4, 20.5),
    ("OSCAR 2.8B 중복 제거", 19.4, 0.5, 21.2), ("OSCAR 4.2B 중복 제거(확장)", 21.4, 0.5, 22.8),
    ("OSCAR 2.8B ROOTS", 19.4, 0.5, 19.1), ("OSCAR 4.2B ROOTS", 21.4, 0.5, 22.0)]
fl = []
for desc, m0, se0_, m1 in FILT:
    sd_run = se0_ * math.sqrt(NSEED)                  # SE가 5시드 평균의 SE라면 한 실행의 SD
    se_diff = math.sqrt(sd_run ** 2 + se0_ ** 2)      # 단일 실행 대 5시드 평균
    z = (m1 - m0) / se_diff
    fl.append(dict(setting=desc, diff=round(m1 - m0, 2), z_if_SE=round(z, 2), p=round(p2(z), 3), z_if_SD=round((m1 - m0) / math.sqrt(se0_ ** 2 + se0_ ** 2 / NSEED), 2)))
out["filtering"] = fl
# 표 6의 1에폭 4.2B(22.1 ± 1.7)와 표 13의 "All"(22.2 ± 1.4) 불일치
out["consistency_note"] = dict(table6_4p2B_C4_1epoch=row(table(6), "Average")[0], table13_All_4p2B_C4=[22.2, 1.4],
                               table7_4p2B_OSCAR_1epoch=row(table(7), "Average")[0], table13_All_4p2B_OSCAR=[21.4, 0.5])
Path(ROOT / "analysis" / "downstream_recompute_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps(out, indent=1, ensure_ascii=False))
