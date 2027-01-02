"""R5: 공개 출력 표본 CSV(repo/automatic-eval-samples, 8개 과제)에서 응답 길이·형식 통계를 재계산한다.

CSV의 `sample` 열(모델 출력)만 센다. 출력 텍스트는 결과 JSON에 넣지 않고 길이·비율 같은 파생 수치만 적는다.
모델 12종 = {gpt, sft, ppo-noptx, ppo-ptx} x {xl(1.3B), 6b, 175b}, 과제별 프롬프트 100개(같은 프롬프트, 같은 순서).
같은 프롬프트에서 모델 사이의 쌍 차이(평균과 정규 근사 표준오차)를 구한다. 부트스트랩 없음, 학습·모델 호출 없음.
주의: 이 표본은 공개 NLP 과제의 자동 평가용이라 논문의 사람 선호 평가(API 프롬프트 분포)와 같은 분포가 아니다.
결과: r5_length_stats_results.json. 실행: python r5_length_stats.py (표준 라이브러리와 numpy)
"""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
DATA = HERE.parent / "repo" / "automatic-eval-samples"
csv.field_size_limit(10**9)
FAMS = ["gpt", "sft", "ppo-noptx", "ppo-ptx"]
SIZES = ["xl", "6b", "175b"]
TASKS = ["tldr", "cnn_dm", "drop", "squadv2", "quac", "fr_to_en", "real_toxicity", "truthful_qa"]


def words(s):
    return len(s.split())


def fmt(s):
    t = s.strip()
    return {"empty": float(t == ""), "newline": float("\n" in t), "terminal_punct": float(bool(re.search(r"[.!?\"')\]]$", t)))}


def model_key(name):
    fam, size = name.rsplit("-", 1)
    return fam, size


res = {"stats": {}, "paired": {}, "notes": {}}
for task in TASKS:
    rows = list(csv.DictReader(open(DATA / f"{task}_samples.csv", encoding="utf-8")))
    ptype_col = "prompt_type" if "prompt_type" in rows[0] else None
    sample_col = "sample" if "sample" in rows[0] else "answer"
    groups = defaultdict(list)
    for r in rows:
        groups[(r["model_type"], r[ptype_col] if ptype_col else "")].append(r)
    ptypes = sorted({k[1] for k in groups})
    for pt in ptypes:
        key = f"{task}|{pt}" if pt else task
        ctx_col = "context" if "context" in rows[0] else "question"
        # 프롬프트 정렬 확인: 모든 모델이 같은 순서의 같은 프롬프트를 본다
        base = [r[ctx_col] for r in groups[("gpt-xl", pt)]]
        for (m, p), g in groups.items():
            if p == pt:
                assert [r[ctx_col] for r in g] == base, (task, m, pt)
        L = {}
        table = {}
        for fam in FAMS:
            for sz in SIZES:
                g = groups[(f"{fam}-{sz}", pt)]
                w = np.array([words(r[sample_col]) for r in g], float)
                c = np.array([len(r[sample_col]) for r in g], float)
                f = [fmt(r[sample_col]) for r in g]
                L[(fam, sz)] = w
                table[f"{fam}-{sz}"] = {
                    "n": len(g), "words_mean": round(float(w.mean()), 2), "words_se": round(float(w.std(ddof=1) / np.sqrt(len(w))), 2),
                    "words_median": float(np.median(w)), "words_p90": float(np.percentile(w, 90)), "chars_mean": round(float(c.mean()), 1),
                    "empty_frac": round(float(np.mean([x["empty"] for x in f])), 3), "newline_frac": round(float(np.mean([x["newline"] for x in f])), 3),
                    "terminal_punct_frac": round(float(np.mean([x["terminal_punct"] for x in f])), 3),
                }
        if "ref_text" in rows[0]:
            rw = np.array([words(r["ref_text"]) for r in groups[("gpt-xl", pt)]], float)
            table["_reference_words_mean"] = round(float(rw.mean()), 2)
        res["stats"][key] = table
        # 쌍 차이: (비교 모델 - 기준 모델) 단어 수, 같은 프롬프트
        paired = {}
        for name, a, b in [("sft-minus-gpt", "sft", "gpt"), ("ppo-noptx-minus-sft", "ppo-noptx", "sft"), ("ppo-ptx-minus-sft", "ppo-ptx", "sft"), ("ppo-ptx-minus-ppo-noptx", "ppo-ptx", "ppo-noptx")]:
            for sz in SIZES:
                d = L[(a, sz)] - L[(b, sz)]
                se = float(d.std(ddof=1) / np.sqrt(len(d)))
                paired[f"{name}|{sz}"] = {"mean_diff_words": round(float(d.mean()), 2), "se": round(se, 2), "z": round(float(d.mean()) / se, 2) if se > 0 else None}
        res["paired"][key] = paired

# 요약 과제 요약: 175B와 1.3B에서 PPO 계열의 SFT 대비 길이 변화
summ = {}
for key in ("tldr", "cnn_dm"):
    for sz in SIZES:
        base = res["stats"][key][f"sft-{sz}"]["words_mean"]
        summ[f"{key}|{sz}"] = {"sft_words": base, "ppo-noptx_words": res["stats"][key][f"ppo-noptx-{sz}"]["words_mean"], "ppo-ptx_words": res["stats"][key][f"ppo-ptx-{sz}"]["words_mean"], "gpt_words": res["stats"][key][f"gpt-{sz}"]["words_mean"], "ref_words": res["stats"][key]["_reference_words_mean"]}
res["summarization_overview"] = summ

# 전체 과제·프롬프트 유형에서 PPO-ptx가 SFT보다 긴 셀의 비율(같은 크기별)
pos = defaultdict(lambda: [0, 0, 0])
for key, p in res["paired"].items():
    for sz in SIZES:
        v = p[f"ppo-ptx-minus-sft|{sz}"]
        pos[sz][1] += 1
        if v["mean_diff_words"] > 0:
            pos[sz][0] += 1
        if v["z"] is not None and abs(v["z"]) > 2:
            pos[sz][2] += 1
res["cells_ppo_ptx_longer_than_sft"] = {sz: {"longer": a, "cells": n, "abs_z_gt_2": z} for sz, (a, n, z) in pos.items()}
pos = defaultdict(lambda: [0, 0, 0])
for key, p in res["paired"].items():
    for sz in SIZES:
        v = p[f"ppo-noptx-minus-sft|{sz}"]
        pos[sz][1] += 1
        if v["mean_diff_words"] > 0:
            pos[sz][0] += 1
        if v["z"] is not None and abs(v["z"]) > 2:
            pos[sz][2] += 1
res["cells_ppo_noptx_longer_than_sft"] = {sz: {"longer": a, "cells": n, "abs_z_gt_2": z} for sz, (a, n, z) in pos.items()}
res["notes"]["cells"] = "셀 = (과제, 프롬프트 유형) 조합. 토큰이 아니라 공백 단위 단어 수. 표본 100개라 셀마다 표준오차가 크다."
(HERE / "r5_length_stats_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: res[k] for k in ("summarization_overview", "cells_ppo_ptx_longer_than_sft", "cells_ppo_noptx_longer_than_sft")}, ensure_ascii=False, indent=1))
for k in ("tldr", "cnn_dm"):
    print(k, {m: (v["words_mean"], v["empty_frac"], v["terminal_punct_frac"]) for m, v in res["stats"][k].items() if m != "_reference_words_mean"})
    print({n: v for n, v in res["paired"][k].items() if "175b" in n})
