"""짝 검정 재현, 불일치 쌍 복원, Holm, 짝 없는 비교의 민감도. 입력은 table_data.py. 실행: python3 -I significance_check.py"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from table_data import *
from scipy.stats import binom, norm, fisher_exact

def sign_p(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * binom.cdf(min(b, c), n, 0.5))

def holm(ps):
    m = len(ps); order = sorted(range(m), key=lambda i: ps[i]); adj = [0] * m; run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj

R = {}
# 1) 보고된 p 재현
R["reproduce_reported_p"] = {
    "mini_vs_spell_tb(9 vs 1)": {"mine": round(sign_p(1, 9), 4), "paper": 0.0215},
    "mini_vs_spell_swe(13 vs 16)": {"mine": round(sign_p(13, 16), 3), "paper": 0.711},
    "opus_spell_vs_cc_tb(6 vs 6)": {"mine": sign_p(6, 6), "paper": 1.0},
    "coding_medium(8 vs 4)": {"mine": round(sign_p(4, 8), 3), "paper": "ambiguous"},
    "coding_high(5 vs 2)": {"mine": round(sign_p(2, 5), 3), "paper": "ambiguous"},
    "appworld_published_text(1 vs 13)": {"mine": round(sign_p(1, 13), 4), "paper": 0.002},
}
# 2) 그림 4의 (b, c) 복원: c - b = Codex 해결 - Spell 해결, p = 보고값(소수 3자리)
rec = {}
for bench, v in T18.items():
    d = v["codex"][0] - v["spell"][0]
    cands = []
    for b in range(0, 200):
        c = b + d
        if c < 0: continue
        if abs(round(sign_p(b, c), 3) - v["p"]) < 0.0006:
            cands.append((b, c, b + c))
    rec[bench] = {"diff_codex_minus_spell": d, "p_reported": v["p"], "consistent_(spell_only, codex_only)": cands[:8] if bench != "swe" else "p=1.0은 c-b=1이면 b+c가 어떤 값이어도 성립(복원 불가)"}
R["reconstruct_discordant_fig4"] = rec

# 3) Holm
tests = [("TB Spell vs Codex (medium)", 0.549), ("SWE Spell vs Codex (medium)", 1.000), ("LongBench Spell vs Codex", 0.041), ("AppWorld Spell vs Codex", 0.002),
         ("TB Spell vs mini-swe-agent", 0.0215), ("SWE Spell vs mini-swe-agent", 0.711), ("TB Opus Spell vs Claude Code", 1.0)]
for fam_name, fam in (("fig4_4tests", tests[:4]), ("all7_pairwise_medium", tests)):
    adj = holm([p for _, p in fam])
    R.setdefault("holm", {})[fam_name] = [{"test": n, "p": p, "holm": round(a, 3)} for (n, p), a in zip(fam, adj)]
fam9 = tests + [("TB :coding vs default (medium, 8 vs 4)", round(sign_p(4, 8), 3)), ("TB :coding vs default (high, 5 vs 2)", round(sign_p(2, 5), 3))]
adj9 = holm([p for _, p in fam9])
R["holm"]["all9_incl_coding"] = [{"test": n, "p": p, "holm": round(a, 3)} for (n, p), a in zip(fam9, adj9)]

# 4) 짝 차이의 구간(짝 분할을 아는 경우는 정확히, 모르는 경우는 불일치율 민감도)
def paired_ci(b, c, N, z=1.959964):
    d = (c - b) / N
    se = math.sqrt(max(b + c - (c - b) ** 2 / N, 0)) / N
    return [round(100 * (d - z * se), 1), round(100 * (d + z * se), 1)]
ci = {}
ci["mini_minus_spell_tb(b=1 spell_only,c=9 mini_only)"] = {"diff_pp": round(100 * 8 / 80, 1), "ci": paired_ci(1, 9, 80)}
ci["mini_minus_spell_swe(16 vs 13)"] = {"diff_pp": round(-100 * 3 / 300, 1), "ci": paired_ci(16, 13, 300)}
ci["opus_cc_minus_spell_tb(6 vs 6)"] = {"diff_pp": 0.0, "ci": paired_ci(6, 6, 80)}
# 불일치 쌍 수가 미지인 SWE Spell 대 Codex: 불일치율 5, 10(mini 비교의 9.7%), 15, 20%
sens = {}
for rate in (0.05, 0.10, 0.15, 0.20):
    n_disc = int(round(rate * 300))
    if (n_disc - 1) % 2: n_disc += 1  # c-b=1 이므로 n_disc 홀수
    b = (n_disc - 1) // 2; c = b + 1
    sens[f"discordance_{int(rate*100)}pct(n_disc={n_disc})"] = paired_ci(b, c, 300)
ci["codex_minus_spell_swe_medium_sensitivity"] = sens
# TB Spell 대 Codex 복원 후보(위 2)에서 b+c 후보별 구간
tb_cands = rec["tb"]["consistent_(spell_only, codex_only)"]
ci["codex_minus_spell_tb_medium_from_reconstruction"] = [{"b_c": [b, c], "ci": paired_ci(b, c, 80)} for b, c, _ in tb_cands[:5]]
R["paired_ci_pp"] = ci

# 5) 짝 없는 비교(문항별 결과가 공개되지 않음): 하한/상한 민감도
def mcnemar_z_p(diff, n_disc):
    z = diff / math.sqrt(n_disc); return 2 * norm.sf(abs(z))
un = {}
def row(name, k1, k2, N):
    p_un = fisher_exact([[k1, N - k1], [k2, N - k2]])[1]
    un[name] = {"diff": k2 - k1, "diff_pp": round(100 * (k2 - k1) / N, 1), "unpaired_fisher_p": round(p_un, 4),
                "paired_p_if_discordance_10pct": round(mcnemar_z_p(k2 - k1, 0.10 * N), 4),
                "paired_p_if_discordance_20pct": round(mcnemar_z_p(k2 - k1, 0.20 * N), 4)}
row("SWE Codex medium -> high (172 -> 185)", 172, 185, 300)
row("SWE Codex low -> high (170 -> 185)", 170, 185, 300)
row("SWE Spell low -> medium (153 -> 171)", 153, 171, 300)
row("SWE Spell medium -> high (171 -> 171)", 171, 171, 300)
row("SWE Spell medium vs Codex high (171 vs 185)", 171, 185, 300)
row("TB Spell medium -> high (36 -> 40)", 36, 40, 80)
row("TB Spell high vs Codex high (40 vs 43)", 40, 43, 80)
row("TB Spell :coding high vs Codex high (43 vs 43)", 43, 43, 80)
row("TB Spell low -> :coding low (35 -> 35)", 35, 35, 80)
row("TB Spell default low -> high (35 -> 40)", 35, 40, 80)
row("SWE low: Spell vs Codex (153 vs 170)", 153, 170, 300)
row("SWE high: Spell vs Codex (171 vs 185)", 171, 185, 300)
row("TB low: Spell vs Codex (35 vs 38)", 35, 38, 80)
R["unpaired_comparisons"] = un

# 6) 최소 검출 차이: 짝 분할이 있을 때 sign test가 p<0.05에 이르려면 필요한 승패 차이
mde = {}
for n_disc in (10, 15, 20, 30, 45):
    for dd in range(0, n_disc + 1):
        b = (n_disc - dd) // 2; c = n_disc - b
        if (n_disc - dd) % 2 == 0 and sign_p(b, c) < 0.05:
            mde[n_disc] = {"min_net_difference": c - b, "b_c": [b, c]}; break
R["min_net_difference_for_p_lt_0.05_by_discordant_count"] = mde
R["tb_n80_min_net_diff_pp"] = {n: round(100 * v["min_net_difference"] / 80, 1) for n, v in mde.items()}
R["swe_n300_min_net_diff_pp"] = {n: round(100 * v["min_net_difference"] / 300, 1) for n, v in mde.items()}

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "significance_check_results.json")
json.dump(R, open(out, "w"), indent=1, ensure_ascii=False)
print("wrote", out)
for k in ("reproduce_reported_p", "reconstruct_discordant_fig4", "holm", "paired_ci_pp", "unpaired_comparisons", "min_net_difference_for_p_lt_0.05_by_discordant_count"):
    print(k, json.dumps(R[k], ensure_ascii=False)[:1400])
