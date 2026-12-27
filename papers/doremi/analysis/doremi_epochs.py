"""R1: DoReMi 가중치의 도메인별 에폭 수 (Pile 논문 표 1 + DoReMi 부록 C의 기준선 가중치 정의).
부록 C: 기준선 가중치 w_i = (도메인 i의 1024토큰 예시 수 N_i x Pile 에폭 e_i) / 합.  따라서 N_i = S * w_i / e_i (S = 합 = Pile 1회 통과의 유효 토큰 수).
DoReMi가 뽑는 토큰 수 T*alpha_i 를 N_i로 나누면 에폭: epochs_i = (T/S) * (alpha_i/w_i) * e_i.
S의 절대값은 논문에 없어서 '유효 바이트 / (바이트 per 토큰 b)'로 두고 b를 훑는다. 학습·표본추출 없음.
실행: OMP_NUM_THREADS=1 python3 analysis/doremi_epochs.py   (표준 라이브러리만)
"""
import json
from pathlib import Path

DOM = ["Pile-CC", "PubMed Central", "Books3", "OpenWebText2", "ArXiv", "Github", "FreeLaw", "StackExchange",
       "USPTO Backgrounds", "PubMed Abstracts", "Gutenberg (PG-19)", "OpenSubtitles", "Wikipedia (en)",
       "DM Mathematics", "Ubuntu IRC", "BookCorpus2", "EuroParl", "HackerNews", "YoutubeSubtitles", "PhilPapers",
       "NIH ExPorter", "Enron Emails"]
# DoReMi 표 8 (기준선, 280M, 1B)
BASE = [0.1121, 0.1071, 0.0676, 0.1247, 0.1052, 0.0427, 0.0386, 0.0929, 0.0420, 0.0845, 0.0199, 0.0124, 0.0919,
        0.0198, 0.0074, 0.0044, 0.0043, 0.0075, 0.0042, 0.0027, 0.0052, 0.0030]
D280 = [0.6057, 0.0046, 0.0224, 0.1019, 0.0036, 0.0179, 0.0043, 0.0153, 0.0036, 0.0113, 0.0072, 0.0047, 0.0699,
        0.0018, 0.0093, 0.0061, 0.0062, 0.0134, 0.0502, 0.0274, 0.0063, 0.0070]
D1B = [0.1199, 0.0149, 0.0739, 0.3289, 0.0384, 0.0129, 0.0148, 0.0452, 0.0260, 0.1461, 0.0250, 0.0017, 0.0962,
       0.0004, 0.0044, 0.0029, 0.0078, 0.0058, 0.0159, 0.0063, 0.0094, 0.0033]
# Pile 논문(arXiv:2101.00027) 표 1: 원 크기(GiB), 에폭
RAW = [227.12, 90.27, 100.96, 62.77, 56.21, 95.16, 51.15, 32.20, 22.90, 19.26, 10.88, 12.98, 6.38, 7.75, 5.52, 6.30,
       4.59, 3.90, 3.73, 2.38, 1.89, 0.88]
EP = [1.0, 2.0, 1.5, 2.0, 2.0, 1.0, 1.5, 2.0, 2.0, 2.0, 2.5, 1.5, 3.0, 2.0, 2.0, 1.5, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
PILE_W = [18.11, 14.40, 12.07, 10.01, 8.96, 7.59, 6.12, 5.13, 3.65, 3.07, 2.17, 1.55, 1.53, 1.24, 0.88, 0.75, 0.73,
          0.62, 0.60, 0.38, 0.30, 0.14]
T = 200_000 * 512 * 1024  # 8B: 200k 스텝 x 배치 512 x 길이 1024
GiB = 1024 ** 3

out = {"T_tokens": T}
# 검산: 표 1의 유효 크기 = 원 크기 x 에폭, 합
eff = [r * e for r, e in zip(RAW, EP)]
out["pile_effective_GiB_sum"] = round(sum(eff), 2)  # 논문 1254.20
out["pile_raw_GiB_sum"] = round(sum(RAW), 2)        # 논문 825.18
# 상대 크기 N_i/S = w_i/e_i (DoReMi 기준선 가중치 정의)
rel = [w / e for w, e in zip(BASE, EP)]
srel = sum(rel)
out["N_over_S"] = {d: round(r / srel, 5) for d, r in zip(DOM, rel)}
# 도메인별 토큰/바이트가 일정한지: (w_i/e_i)/raw_i 를 Pile-CC 대비로
tpb = [(w / e) / r for w, e, r in zip(BASE, EP, RAW)]
out["tokens_per_byte_rel_to_PileCC"] = {d: round(t / tpb[0], 3) for d, t in zip(DOM, tpb)}
# Pile 논문 가중치(바이트 기준)와 DoReMi 기준선 가중치의 비
out["doremi_base_over_pile_byte_weight"] = {d: round(w / (p / 100), 3) for d, w, p in zip(DOM, BASE, PILE_W)}

scen = {}
for b in [3.0, 3.5, 4.0, 4.5, 5.0]:  # 바이트/토큰 (전체 평균 가정)
    S = sum(eff) * GiB / b
    N = [S * r / srel for r in rel]
    row = {"S_tokens_B": round(S / 1e9, 1), "T_over_S": round(T / S, 3)}
    for name, a in [("base", BASE), ("d280", D280), ("d1b", D1B)]:
        row[name] = {d: round(T * x / n, 3) for d, x, n in zip(DOM, a, N)}
    scen[f"b={b}"] = row
out["epochs_by_bytes_per_token"] = scen
# 방법 B: 가중치 정의를 쓰지 않고 원 바이트에서 직접 (N_i = raw_i / b). 방법 A와 도메인별로 크게 다르면 기준선 가중치가 표 1과 불일치한다는 뜻
direct = {}
for b in [3.5, 4.0, 4.5, 5.0]:
    N = [r * GiB / b for r in RAW]
    direct[f"b={b}"] = {"d280": {d: round(T * x / n, 2) for d, x, n in zip(DOM, D280, N)},
                        "d1b": {d: round(T * x / n, 2) for d, x, n in zip(DOM, D1B, N)},
                        "base_with_pile_epochs": {d: round(T * x / n, 2) for d, x, n in zip(DOM, BASE, N)}}
out["epochs_direct_raw_bytes"] = direct
out["direct_d280_over_1epoch_b4"] = {d: v for d, v in direct["b=4.0"]["d280"].items() if v > 1}
out["direct_base_over_1epoch_b4"] = {d: v for d, v in direct["b=4.0"]["base_with_pile_epochs"].items() if v > 1}
# Pile-CC 한 에폭이 되는 b, 280M 가중치가 1에폭을 넘는 도메인
# epochs_CC = T*alpha/(S*w/e/srel...) -> S = sum(eff)*GiB/b
alpha, w, e = D280[0], BASE[0], EP[0]
S1 = T * alpha / (w / srel) / 1.0   # N_CC = S*w/(e*srel)... 아래에서 정확히 계산
Ncc_needed = T * alpha  # 1 에폭이 되려면 N_CC = T*alpha
S_needed = Ncc_needed * e * srel / w
out["PileCC_one_epoch_break_even"] = {"S_tokens_B": round(S_needed / 1e9, 1),
                                       "bytes_per_token": round(sum(eff) * GiB / S_needed, 2)}
# 280M에서 에폭 > 1 인 도메인 (b=4.0)
r4 = scen["b=4.0"]["d280"]
out["d280_over_1epoch_b4"] = {d: v for d, v in r4.items() if v > 1}
out["d1b_over_1epoch_b4"] = {d: v for d, v in scen["b=4.0"]["d1b"].items() if v > 1}
Path(__file__).with_name("doremi_epochs_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps({k: out[k] for k in ["pile_effective_GiB_sum", "pile_raw_GiB_sum", "PileCC_one_epoch_break_even",
                                      "d280_over_1epoch_b4", "d1b_over_1epoch_b4", "direct_d280_over_1epoch_b4", "direct_base_over_1epoch_b4"]}, ensure_ascii=False, indent=1))
for k, v in scen.items():
    print(k, v["T_over_S"], "CC", v["d280"]["Pile-CC"], "YT", v["d280"]["YoutubeSubtitles"], "Phil", v["d280"]["PhilPapers"],
          "Wiki", v["d280"]["Wikipedia (en)"], "base CC", v["base"]["Pile-CC"], "base Wiki", v["base"]["Wikipedia (en)"])
print(out["tokens_per_byte_rel_to_PileCC"])
for k, v in direct.items():
    print(k, "CC", v["d280"]["Pile-CC"], "YT", v["d280"]["YoutubeSubtitles"], "Phil", v["d280"]["PhilPapers"], "base_CC", v["base_with_pile_epochs"]["Pile-CC"])
