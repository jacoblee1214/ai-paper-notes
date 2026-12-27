"""R3의 점수 수집 부분(2026-12-27): 2024-10 이후 공개 모델의 벤치마크 점수를 공개 기술 보고서 표에서 모아, 논문의 8개 벤치마크·shot 설정과 맞는지 표시하고
사전 등록 계수(논문 표 C.1, v1)를 시험할 수 있는 모델 수를 센다. 모델 추론·평가 재실행 없음. 점수는 손으로 옮긴 값이고 출처(표 번호)를 붙인다.

논문의 설정(부록 B.1.1): MMLU 5-shot, ARC-C 25-shot, HellaSwag 10-shot, Winogrande 5-shot, TruthfulQA 0-shot(MC2), GSM8K 5-shot은 Open LLM Leaderboard v1 값,
XWinograd 5-shot은 LM Eval Harness, HumanEval은 EvalPlus 'Base Tests' pass@1.
섹션
  N1 수집표와 일치 판정(벤치마크별 shot·형식), 시험 가능 모델 수
  N2 같은 모델의 출처 간 점수 차이(저장소 CSV 대 기술 보고서 표, 같은 보고서 안의 다른 출처 값)
  N3 조건부 시험: 표 C.1 'GSM CoT + Greedy'(8-shot CoT) 식으로 Gemma 3 사전학습 모델 3개의 GSM8K(8-shot CoT)를 예측.
     TruthfulQA·XWinograd가 보고되지 않아 학습 분포로 보정하고 범위(학습 최솟값–최댓값)로 민감도를 본다. 논문의 프로토콜이 아니라서 엄격한 시험이 아니다.
실행: OMP_NUM_THREADS=1 python3 analysis/obs_new_models.py   (numpy, pandas; analysis/obs_lib.py, data/base_llm_benchmark_eval.csv 필요)
결과: analysis/obs_new_models_results.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from obs_lib import NONGSM, load_base, pca_impute  # noqa: E402

COLS = ["MMLU", "ARC-C", "HellaSwag", "Winograd", "TruthfulQA", "GSM8K", "XWinograd", "HumanEval"]
PAPER_SHOT = {"MMLU": "5", "ARC-C": "25", "HellaSwag": "10", "Winograd": "5", "TruthfulQA": "0", "GSM8K": "5", "XWinograd": "5", "HumanEval": "0 (EvalPlus 기본 테스트)"}

# ---- 수집: 점수(%), 순서 COLS. None = 보고 없음.
# Qwen2.5 기술 보고서(arXiv:2412.15115) 표 2–5. 쓰인 shot: MMLU 5, ARC-C 25, TruthfulQA 0, Winogrande 5, HellaSwag 10, GSM8K 4, HumanEval 0 (§3.1 평가 설명)
QWEN = {
    "Qwen2.5-72B": ("표 2", [86.1, 72.4, 87.6, 83.9, 60.4, 91.5, None, 59.1]),
    "Qwen2.5-32B": ("표 3", [83.3, 70.4, 85.2, 82.0, 57.8, 92.9, None, 58.5]),
    "Qwen2.5-14B": ("표 3", [79.7, 67.3, 84.3, 81.0, 58.4, 90.2, None, 56.7]),
    "Qwen2.5-7B": ("표 4", [74.2, 63.7, 80.2, 75.9, 56.4, 85.4, None, 57.9]),
    "Qwen2.5-3B": ("표 5", [65.6, 56.5, 74.6, 71.1, 48.9, 79.1, None, 42.1]),
    "Qwen2.5-1.5B": ("표 5", [60.9, 54.7, 67.9, 65.0, 46.6, 68.5, None, 37.2]),
    "Qwen2.5-0.5B": ("표 5", [47.5, 35.6, 52.1, 56.3, 40.2, 41.6, None, 30.5]),
}
# DeepSeek-V3 기술 보고서(arXiv:2412.19437) 표 3 (내부 평가 틀. ARC-C는 25-shot이나 값이 92–95%라 객관식 형식으로 보이며 Open LLM Leaderboard의 정규화 정확도와 다름)
DEEPSEEK = {"DeepSeek-V3-Base": ("표 3", [87.1, 95.3, 88.9, 84.9, None, 89.3, None, 65.2])}
# Gemma 3 기술 보고서(arXiv:2503.19786) 표 9·10(사전학습 모델). shot: HellaSwag 10, ARC-C 25, WinoGrande 5, MMLU 5, GSM8K 8, HumanEval 0(표집 pass@1)
GEMMA3 = {
    "Gemma-3-27B-pt": ("표 9·10", [78.6, 70.6, 85.6, 78.8, None, 82.6, None, 48.8]),
    "Gemma-3-12B-pt": ("표 9·10", [74.5, 68.9, 84.2, 74.3, None, 71.0, None, 45.7]),
    "Gemma-3-4B-pt": ("표 9·10", [59.6, 56.2, 77.2, 64.7, None, 38.4, None, 36.0]),
    "Gemma-3-1B-pt": ("표 9", [None, 38.4, 62.3, 58.2, None, None, None, None]),
}
# 일치 판정: 각 보고서가 쓴 shot(문자열)과 논문 설정. TruthfulQA·XWinograd 보고 없음은 '없음'
SETTING = {
    "Qwen2.5": {"MMLU": ("5", True), "ARC-C": ("25", True), "HellaSwag": ("10", True), "Winograd": ("5", True), "TruthfulQA": ("0", True),
                "GSM8K": ("4", False), "XWinograd": ("보고 없음", False), "HumanEval": ("0 (평가 도구 미기재)", True)},
    "DeepSeek-V3": {"MMLU": ("5 (EM, 내부 틀)", True), "ARC-C": ("25 (EM, 객관식으로 보임)", False), "HellaSwag": ("10 (EM, 내부 틀)", True),
                    "Winograd": ("5 (EM, 내부 틀)", True), "TruthfulQA": ("보고 없음", False), "GSM8K": ("8", False), "XWinograd": ("보고 없음", False),
                    "HumanEval": ("0 (Pass@1, 내부 틀)", True)},
    "Gemma-3": {"MMLU": ("5 (scoring, 길이 정규화)", True), "ARC-C": ("25 (scoring, 길이 정규화)", True), "HellaSwag": ("10 (scoring, 길이 정규화)", True),
                "Winograd": ("5 (scoring)", True), "TruthfulQA": ("보고 없음", False), "GSM8K": ("8", False), "XWinograd": ("보고 없음", False),
                "HumanEval": ("0 (표집 pass@1)", True)},
}
FAMILY_OF = lambda m: "Qwen2.5" if m.startswith("Qwen2.5") else ("DeepSeek-V3" if m.startswith("DeepSeek") else "Gemma-3")
ALL = {}
for src in (QWEN, DEEPSEEK, GEMMA3):
    ALL.update(src)

OUT = {"paper_shots": PAPER_SHOT}
rows = {}
for m, (tab, v) in ALL.items():
    fam = FAMILY_OF(m)
    ent = {"표": tab, "family": fam, "scores": {c: x for c, x in zip(COLS, v)}}
    ent["n_reported"] = int(sum(x is not None for x in v))
    ent["n_shot_matched_and_reported"] = int(sum(x is not None and SETTING[fam][c][1] for c, x in zip(COLS, v)))
    ent["unmatched_or_missing"] = [c for c, x in zip(COLS, v) if x is None or not SETTING[fam][c][1]]
    rows[m] = ent
OUT["N1"] = {"models": rows, "setting_by_family": {f: {c: {"shot": s, "match": ok} for c, (s, ok) in d.items()} for f, d in SETTING.items()}}
# 시험 가능 판정. 논문의 GSM8K 기반 사전 등록 과제는 post-training CSV의 5-shot Naive(CoT 없이 답만), 8-shot CoT, CoT + 5표본 다수결이다.
# (기반 CSV의 GSM8K 열은 Open LLM Leaderboard 5-shot 값으로 입력 벤치마크이고 사전 등록 하류 과제가 아니다.) 그 밖의 사전 등록 과제는
# Word Unscramble, Persian QA, 3자리 뺄셈, 2자리 곱셈, AgentBench, AgentBoard, BBH Naive·CoT이며 이 보고서들에 점수가 없거나(앞 여섯) 설정을 확인하지 못했다(BBH).
# 시험 가능(엄격) = 사전 등록 과제의 정답이 같은 설정으로 있고 입력 7개(GSM8K 제외)가 모두 shot 일치로 보고된 모델.
OUT["N1"]["testable_models"] = {
    "n_models_collected": len(rows),
    "strict_test_models": 0,
    "conditional_test_models": ["Gemma-3-27B-pt", "Gemma-3-12B-pt", "Gemma-3-4B-pt"],
    "reason": ["입력 7개 전부가 shot 일치로 보고된 모델이 없음: Qwen2.5는 XWinograd 없음, DeepSeek-V3와 Gemma 3은 TruthfulQA·XWinograd 없음, DeepSeek-V3는 ARC-C 형식도 다름",
               "GSM8K 정답: Qwen2.5는 4-shot이라 8-shot CoT 과제와 다름. DeepSeek-V3와 Gemma 3은 8-shot(Gemma 3은 CoT 표시)로 'GSM CoT + Greedy'와 shot이 같음",
               "조건부 = 결측 입력 2개(TruthfulQA, XWinograd)를 보정해야 하므로 엄격한 시험이 아님(N3)",
               "Word Unscramble, Persian QA, 3자리 뺄셈, 2자리 곱셈, AgentBench, AgentBoard는 점수가 없고 BBH는 설정을 확인하지 못함"]}

# ---- N2: 같은 모델의 출처 간 차이 (단위 %p)
d = pd.read_csv(os.path.join(HERE, "..", "data", "base_llm_benchmark_eval.csv")).set_index("Model")
REF = {  # 보고서 안에 있는 이전 모델 값. (모델, CSV 이름, 보고서, 점수 7개: MMLU, ARC-C, HellaSwag, Winograd, TruthfulQA, GSM8K, HumanEval)
    "Qwen2-72B": ("Qwen/Qwen2-72B", "Qwen2.5 표 2", [84.2, 68.9, 87.3, 85.1, 54.8, 89.0, 64.6]),
    "Qwen2-7B": ("Qwen/Qwen2-7B", "Qwen2.5 표 4", [70.3, 60.6, 80.7, 77.0, 54.2, 80.2, 51.2]),
    "Qwen2-1.5B": ("Qwen/Qwen2-1.5B", "Qwen2.5 표 5", [55.9, 43.7, 67.0, 65.0, 45.9, 46.9, 34.8]),
    "Qwen2-0.5B": ("Qwen/Qwen2-0.5B", "Qwen2.5 표 5", [44.3, 31.0, 49.1, 56.9, 39.7, 36.4, 22.6]),
    "Gemma2-9B": ("google/gemma-2-9b", "Qwen2.5 표 4", [71.3, 68.2, 81.9, 79.5, 45.3, 70.7, 37.8]),
    "Gemma2-27B": ("google/gemma-2-27b", "Qwen2.5 표 3", [75.2, 71.4, 86.4, 59.7, 40.1, 81.1, 54.9]),
    "Yi-1.5-34B": ("01-ai/Yi-1.5-34B", "Qwen2.5 표 3", [77.2, 65.6, 85.9, 84.9, 53.9, 81.7, 46.3]),
    "Mistral-7B": ("mistralai/Mistral-7B-v0.1", "Qwen2.5 표 4", [64.2, 60.0, 83.3, 78.4, 42.2, 36.2, 29.3]),
    "Llama-3-8B": ("meta-llama/Meta-Llama-3-8B", "Qwen2.5 표 4", [66.6, 59.3, 82.1, 77.4, 44.0, 55.3, 33.5]),
    "Mixtral-8x22B": ("mistralai/Mixtral-8x22B-v0.1", "Qwen2.5 표 2", [77.8, 70.7, 88.7, 85.0, 51.0, 83.7, 46.3]),
    "Llama-3.1-405B": ("meta-llama/Meta-Llama-3.1-405B-FP8", "DeepSeek-V3 표 3(HellaSwag·Winograd·HumanEval·GSM8K, MMLU)", [84.4, None, 89.2, 85.2, None, 83.5, 54.9]),
    "DeepSeek-V2": ("deepseek-ai/DeepSeek-V2", "DeepSeek-V3 표 3", [78.4, None, 87.1, 86.3, None, 81.6, 43.3]),
}
C7 = ["MMLU", "ARC-C", "HellaSwag", "Winograd", "TruthfulQA", "GSM8K", "HumanEval"]
diffs = {c: [] for c in C7}
detail = {}
for name, (csvn, src, v) in REF.items():
    row = d.loc[csvn]
    dd = {}
    for c, x in zip(C7, v):
        if x is None or pd.isna(row[c]):
            continue
        dd[c] = round(x - 100 * float(row[c]), 2)
        diffs[c].append(dd[c])
    detail[name] = {"출처": src, "보고서 - CSV(%p)": dd}
OUT["N2"] = {"detail": detail, "by_benchmark": {c: {"n": len(v), "mean": round(float(np.mean(v)), 2), "mean_abs": round(float(np.mean(np.abs(v))), 2),
                                                   "max_abs": round(float(np.max(np.abs(v))), 2)} for c, v in diffs.items() if v}}
# 같은 모델을 두 보고서가 다르게 보고: Qwen2.5-72B(Qwen 표 2 대 DeepSeek-V3 표 3), Gemma2-27B/9B(Qwen2.5 표 대 Gemma 3 표 9·10)
OUT["N2"]["same_model_two_reports"] = {
    "Qwen2.5-72B (DeepSeek-V3 표 3 - Qwen2.5 표 2)": {"MMLU": round(85.0 - 86.1, 1), "HellaSwag": round(84.8 - 87.6, 1), "Winograd": round(82.3 - 83.9, 1),
                                                       "GSM8K(8-shot 대 4-shot)": round(88.3 - 91.5, 1), "HumanEval": round(53.0 - 59.1, 1)},
    "Gemma2-27B (Gemma 3 표 9·10 - Qwen2.5 표 3)": {"MMLU": 0.0, "ARC-C": 0.0, "HellaSwag": 0.0, "Winograd": round(79.4 - 59.7, 1), "GSM8K(8-shot 대 4-shot)": round(74.6 - 81.1, 1),
                                                    "HumanEval": round(51.2 - 54.9, 1)},
    "Gemma2-9B (Gemma 3 표 9·10 - Qwen2.5 표 4)": {"MMLU": round(71.2 - 71.3, 1), "ARC-C": round(69.1 - 68.2, 1), "HellaSwag": 0.0, "Winograd": round(73.9 - 79.5, 1),
                                                   "GSM8K(8-shot 대 4-shot)": round(70.2 - 70.7, 1), "HumanEval": round(40.2 - 37.8, 1)},
    "Gemma2-27B (Gemma 3 표 9 - CSV)": {"Winograd": round(79.4 - 87.3, 1)},
}

# ---- N3: 표 C.1 GSM CoT + Greedy (post-training CSV의 gsm8k_cot_8_exact_match,flexible-extract에 적합, h = 1.00):
# logit(Y) = 5.03 MMLU + 2.04 ARC-C - 0.10 HellaSwag + 0.96 Winograd + 1.75 TruthfulQA - 2.39 XWinograd + 2.58 HumanEval - 4.77
W = {"MMLU": 5.03, "ARC-C": 2.04, "HellaSwag": -0.10, "Winograd": 0.96, "TruthfulQA": 1.75, "XWinograd": -2.39, "HumanEval": 2.58}
B0 = -4.77
sig = lambda z: 1 / (1 + np.exp(-z))


def predict(X):  # X: (n, 7) 열 순서 NONGSM
    return sig(sum(W[c] * X[:, j] for j, c in enumerate(NONGSM)) + B0)


pt = pd.read_csv(os.path.join(HERE, "..", "data", "base_llm_post_training_eval.csv"))
COT = "gsm8k_cot_8_exact_match,flexible-extract"
train = load_base(prereg=False)
Xtr = train[NONGSM].values.astype(float)
pool = load_base(prereg=True).merge(pt[["Model", COT]], on="Model").dropna(subset=NONGSM + [COT])
chk = predict(pool[NONGSM].values.astype(float)) - pool[COT].values.astype(float)
isp = pool["Model"].isin(set(load_base(prereg=True)["Model"]) - set(train["Model"])).values
OUT["N3"] = {"식 옮겨적기 검산(식 - CSV의 8-shot CoT GSM8K)": {"n": int(len(chk)), "mean": round(float(chk.mean()), 4), "rmse": round(float(np.sqrt((chk ** 2).mean())), 4),
                                                         "사전 등록 모델만": {"n": int(isp.sum()), "mse": round(float(np.mean(chk[isp] ** 2)), 5)}}}
names = ["Gemma-3-27B-pt", "Gemma-3-12B-pt", "Gemma-3-4B-pt"]
Xn = np.array([[np.nan if ALL[m][1][COLS.index(c)] is None else ALL[m][1][COLS.index(c)] / 100 for c in NONGSM] for m in names])
_, Xn_imp = pca_impute(Xtr, Xn, n_components=1)
rep = np.array([ALL[m][1][COLS.index("GSM8K")] / 100 for m in names])
pred = predict(Xn_imp)
# 민감도: 결측 두 열(TruthfulQA, XWinograd)을 학습 모델의 최솟값·최댓값으로 바꾼 네 조합의 예측 범위
jt, jx = NONGSM.index("TruthfulQA"), NONGSM.index("XWinograd")
lo_t, hi_t = np.nanmin(Xtr[:, jt]), np.nanmax(Xtr[:, jt])
lo_x, hi_x = np.nanmin(Xtr[:, jx]), np.nanmax(Xtr[:, jx])
rng = {}
for k, m in enumerate(names):
    ps = []
    for t in (lo_t, hi_t):
        for x in (lo_x, hi_x):
            z = Xn_imp[k:k + 1].copy()
            z[0, jt], z[0, jx] = t, x
            ps.append(float(predict(z)[0]))
    rng[m] = [round(min(ps), 3), round(max(ps), 3)]
OUT["N3"]["Gemma 3 조건부 시험(결측 TruthfulQA·XWinograd 보정)"] = {
    "보정값(TruthfulQA, XWinograd)": {m: [round(float(Xn_imp[k, jt]), 3), round(float(Xn_imp[k, jx]), 3)] for k, m in enumerate(names)},
    "예측": {m: round(float(p), 4) for m, p in zip(names, pred)}, "보고(8-shot CoT)": {m: round(float(r), 4) for m, r in zip(names, rep)},
    "오차(예측-보고)": {m: round(float(p - r), 4) for m, p, r in zip(names, pred, rep)},
    "MSE": round(float(np.mean((pred - rep) ** 2)), 5), "결측 보정 민감도 범위(학습 최소–최대로 두 열을 바꿈)": rng,
    "학습 분포 TruthfulQA 범위": [round(float(lo_t), 3), round(float(hi_t), 3)], "XWinograd 범위": [round(float(lo_x), 3), round(float(hi_x), 3)]}
OUT["N3"]["Gemma 3 입력 벤치마크 보고값(%)"] = {m: dict(zip(COLS, ALL[m][1])) for m in names}
with open(os.path.join(HERE, "obs_new_models_results.json"), "w") as f:
    json.dump(OUT, f, ensure_ascii=False, indent=1)
print(json.dumps(OUT["N3"], ensure_ascii=False, indent=1))
print(OUT["N1"]["testable_models"]); print({m: (r["n_reported"], r["n_shot_matched_and_reported"]) for m, r in rows.items()})
