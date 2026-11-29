"""입장 논문 arXiv:2506.02153의 계산 가능한 주장을 다시 계산한다(numpy 없이 표준 라이브러리만, 수 초)."""
import json, math, os

out = {}

# 1) 매개변수 비율로 본 추론 비용 배수 (§3.2 "7bn SLM은 70-175bn LLM보다 10-30x 싸다")
# 토큰당 순전파 FLOPs ~ 2N, 메모리 대역폭 한계 디코딩의 바이트 ~ N (같은 정밀도). 둘 다 비율은 N 비율.
slm = 7.0
out["param_ratio"] = {f"{n}B/7B": round(n / slm, 2) for n in (70, 175)}
out["params_needed_for_30x_B"] = 30 * slm  # 210B

# 2) Phi-2 인용: "30bn과 대등, ~15x 빠름"; Phi-2 블로그 표 1의 비교 대상은 Llama-2-70B와 Mistral-7B
out["phi2"] = {"30B/2.7B": round(30 / 2.7, 2), "70B/2.7B": round(70 / 2.7, 2),
               "blog_table1": {"llama2_70B": dict(BBH=66.5, commonsense=69.2, language=67.6, math=64.1, coding=38.3),
                               "phi2_2.7B": dict(BBH=59.2, commonsense=68.8, language=62.0, math=61.1, coding=53.7)}}
t = out["phi2"]["blog_table1"]
out["phi2"]["phi2_minus_70B"] = {k: round(t["phi2_2.7B"][k] - t["llama2_70B"][k], 1) for k in t["phi2_2.7B"]}

# 3) RETRO: 초록 "25x fewer parameters" 대 175B/7.5B
out["retro"] = {"175/7.5": round(175 / 7.5, 2), "178(J1)/7.5": round(178 / 7.5, 2)}

# 4) DeepSeek-R1 v1 표 5 (AIME24 pass@1, cons@64, MATH-500, GPQA-D, LiveCodeBench): R1-Distill-Qwen-7B 대 GPT-4o-0513, Claude-3.5-Sonnet-1022
bench = ["AIME24", "AIME24_cons64", "MATH500", "GPQA_D", "LCB"]
r7 = [55.5, 83.3, 92.8, 49.1, 37.6]
gpt = [9.3, 13.4, 74.6, 49.9, 32.9]
cla = [16.0, 26.7, 78.3, 65.0, 38.9]
out["r1_7b"] = {"vs_gpt4o": {b: round(a - c, 1) for b, a, c in zip(bench, r7, gpt)},
                "vs_claude35": {b: round(a - c, 1) for b, a, c in zip(bench, r7, cla)}}
out["r1_7b"]["wins_gpt4o"] = sum(a > c for a, c in zip(r7, gpt))
out["r1_7b"]["wins_claude"] = sum(a > c for a, c in zip(r7, cla))
# GPQA Diamond 198문항에서 0.8%p 차이는 표본 오차 안인가 (독립 이항 SE, p=0.5 근처)
n = 198
se = math.sqrt(0.5 * 0.5 / n) * 100
out["r1_7b"]["gpqa_se_pp_single"] = round(se, 2)
out["r1_7b"]["gpqa_se_pp_diff_independent"] = round(se * math.sqrt(2), 2)


# 4b) xLAM-2-8b-fc-r (APIGen-MT 표 1·τ-bench 표, arXiv:2504.03601). 입장 논문 [81]은 xLAM(2409.03215)이라 인용이 어긋남
x8 = dict(bfcl_overall=72.83, bfcl_multi=69.25, bfcl_live=66.73, tau=46.7)
gpt4o = dict(bfcl_overall=72.08, bfcl_multi=47.62, bfcl_live=79.83, tau=52.9)   # BFCL은 GPT-4o (Prompt) 행
claude = dict(tau_35sonnet_old=49.3, tau_35sonnet_new=60.1)
out["xlam2_8b"] = {k: round(x8[k] - gpt4o[k], 2) for k in x8}
out["xlam2_8b"]["tau_vs_claude35_old"] = round(46.7 - 49.3, 1)
out["xlam2_8b"]["tau_vs_claude35_new"] = round(46.7 - 60.1, 1)

# 5) 사례 연구 B: 대체 가능 질의 비율 x, SLM 단가가 LLM의 1/k, 실패 시 LLM 재호출 비율 f
cases = {"MetaGPT": 0.60, "Open Operator": 0.40, "Cradle": 0.70}
out["case_mean_unweighted"] = round(sum(cases.values()) / 3, 4)

def cost_ratio(x, k, f=0.0, w=1.0):
    """LLM 단독 비용을 1로 둔 상대 비용. w = 대체되는 질의의 질의당 토큰 비용이 평균의 몇 배인가(1이면 질의 수=비용 비중)."""
    share = min(1.0, x * w)            # 대체되는 질의가 차지하는 LLM 비용 비중
    return (1 - share) + share * (1 / k + f)

tab = {}
for name, x in cases.items():
    row = {}
    for k in (10, 30, 1e9):
        for f in (0.0, 0.1, 0.3):
            for w in (1.0, 0.5):
                c = cost_ratio(x, k, f, w)
                row[f"k={'inf' if k > 1e8 else int(k)},f={f},w={w}"] = round(1 / c, 2)
    tab[name] = row
out["case_saving_x"] = tab
out["amdahl_limit_x"] = {n: round(1 / (1 - x), 2) for n, x in cases.items()}

# 6) 판정 표본 크기별 비율 추정의 오차: 사례 연구에 n이 없으므로 가정값별 Wilson 95% 반폭(참고)
def wilson(p, n, z=1.96):
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 3), round(c + h, 3)

out["wilson_if_n_judged"] = {str(nn): {name: wilson(x, nn) for name, x in cases.items()} for nn in (10, 30, 100)}

json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "claim_check_results.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
