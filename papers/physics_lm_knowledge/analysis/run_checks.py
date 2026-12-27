"""표 재계산과 닫힌 식 검산 -> results.json. 실행: python run_checks.py (CPU, 1초 안팎, 학습 없음)"""
import itertools
import json
import math
from pathlib import Path

import minimal_impl as mi
from paper_tables import FIG1A, FIG3_LEFT, FIG3_RIGHT, FIG17

out = {}


def gap_rows(rows):
    res = []
    for name, v in rows:
        calc = sum(v[1:]) / 6
        res.append(dict(row=name, reported=v[0], mean_of_six=round(calc, 2), gap=round(calc - v[0], 2)))
    return res


# 1. 표의 "mean acc" 열이 여섯 속성 정확도의 산술평균과 같은지
tables = {"fig3_left": FIG3_LEFT, "fig3_right": FIG3_RIGHT, "fig17": FIG17, "fig1a": FIG1A}
out["mean_column"] = {k: gap_rows(v) for k, v in tables.items()}
allgaps = [r["gap"] for k in out["mean_column"] for r in out["mean_column"][k] if r["row"] != "baseline"]
out["mean_column_summary"] = dict(n_rows=len(allgaps), n_positive=sum(g > 0 for g in allgaps),
                                  min=min(allgaps), max=max(allgaps), mean=round(sum(allgaps) / len(allgaps), 3))

# 2. 평가 인물 수와 표본 오차
n_test = 50_000
out["test_set_se_pp"] = {p: round(100 * math.sqrt(p * (1 - p) / n_test), 3) for p in (0.1, 0.5, 0.9)}

# 3. "증강이 많을수록 좋다"의 행별 확인 (Figure 3 왼쪽)
L = {n: v[0] for n, v in FIG3_LEFT}
out["more_augmentation"] = {
    "single->permute1/2/5": [L["bioS single"], L["bioS single + permute1"], L["bioS single + permute2"], L["bioS single + permute5"]],
    "multi2->multi5 (bare)": [L["bioS multi2"], L["bioS multi5"]],
    "multi2->multi5 +fullname": [L["bioS multi2 + fullname"], L["bioS multi5 + fullname"]],
    "multi2->multi5 +permute": [L["bioS multi2 + permute"], L["bioS multi5 + permute"]],
    "multi2->multi5 +permute+fullname": [L["bioS multi2 + permute + fullname"], L["bioS multi5 + permute + fullname"]],
}
out["multi2_to_multi5_delta"] = {k: round(v[1] - v[0], 1) for k, v in out["more_augmentation"].items() if k.startswith("multi")}

# 4. 혼합 학습 대 사전학습+미세조정 격차(평균 열)
R = {n: v[0] for n, v in FIG3_RIGHT}
out["mixed_minus_finetune_pp"] = {n: round(R[n] - L[n], 1) for n in L if n != "baseline"}

# 5. 모델 크기 산술
out["params_over_people"] = round(682e6 / 100_000)  # "약 7000배"
out["bits"] = dict(date_space_bits=round(math.log2(67_200), 2), people_bits=round(math.log2(100_000), 2),
                   date_city_bits=round(math.log2(67_200 * 200), 2))

# 6. 식별 가능성: prefix 값만으로 한 사람이 유일해질 확률 (N=100k)
out["unique_prefix_100k"] = {
    "birth_date(67,200)": round(mi.unique_prefix_fraction(100_000, 67_200), 4),
    "date+city(67,200x200)": round(mi.unique_prefix_fraction(100_000, 67_200 * 200), 4),
    "date+city+univ(x300)": round(mi.unique_prefix_fraction(100_000, 67_200 * 200 * 300), 6),
}
# 기대 고유 날짜 수
D = 67_200
out["expected_distinct_dates_100k"] = round(D * (1 - (1 - 1 / D) ** 100_000))

# 7. 문장 순서와 맥락 속 결정 칸 (720개 순열 전수)
tot = [mi.in_context_determined_cells(o) for o in itertools.permutations(mi.ATTRS)]
cells_cc = [o.index("company_city") + 1 for o in itertools.permutations(mi.ATTRS)]
out["in_context_cells"] = dict(total_over_720=sum(tot), mean=sum(tot) / 720, closed_form=7 / 6,
                               mean_cells_for_company_city=sum(cells_cc) / 720,
                               fraction_of_company_city_cells=round(sum(tot) / sum(cells_cc), 4),
                               fixed_order_cells=mi.in_context_determined_cells(mi.ATTRS))
# bioS couple(세 쌍의 내부 순서 고정): company가 company_city보다 항상 앞
couple_orders = []
pairs = [("birth_date", "birth_city"), ("university", "major"), ("company", "company_city")]
for perm in itertools.permutations(pairs):
    couple_orders.append(tuple(a for pr in perm for a in pr))
out["couple_company_city_cells"] = dict(n_orders=len(couple_orders),
                                        mean=sum(mi.in_context_determined_cells(o) for o in couple_orders) / len(couple_orders))

# 8. P-probing 과제 수와 매개변수
out["p_probe"] = dict(tasks_per_fixed_order=21, tasks_all_orders_upper_bound=36,
                      lora_rank2_params_gpt2small=mi.lora_embed_params(50256, 768, 2),
                      lora_rank16_params_gpt2small=mi.lora_embed_params(50256, 768, 16))

# 9. 생성기 확인: 논문 규모 풀의 기준선
P = mi.PAPER_POOLS
out["baselines_pct"] = dict(birth_city=100 / P["cities"], university=100 / P["univ"], major=100 / P["majors"],
                            company=100 / P["companies"], company_city=100 * P["nyc_companies"] / P["companies"])
out["baselines_pct"]["mean_with_date"] = (100 / 67_200 + sum(out["baselines_pct"].values())) / 6

# 10. 사전학습 횟수(passes) 산술: 단계 x 배치 x 512 / (인원 x 전기 평균 토큰)  (부록 B, C, 각주 10 대조)
def passes(steps, tok_per_bio, n=100_000, batch=96, seq=512):
    return steps * batch * seq / (n * tok_per_bio)
out["passes"] = dict(bioS_124M_80k_steps=round(passes(80_000, 73.0), 1), bioR_302M_150k_steps=round(passes(150_000, 72.3), 1),
                     bioS_682M_200k_steps=round(passes(200_000, 73.0), 1), bioR_682M_200k_steps=round(passes(200_000, 72.3), 1),
                     paper_text=dict(bioS_124M=540, bioR_302M=1000, bioS_682M=1350, bioR_682M=1350))
# 혼합 학습(QAr=0.8)에서는 시퀀스의 80%가 QA라 같은 단계 수에서 BIO 시퀀스는 20%뿐이다
out["mixed_bio_passes_bioS_single"] = round(0.2 * passes(80_000, 73.0), 1)

# 11. 3.1의 정보량과 Part 3.3 초록의 2비트/매개변수 상한 대비 (초록 수준 비교)
attr_bits = math.log2(67_200) + math.log2(200) + math.log2(300) + math.log2(100) + math.log2(263)  # company_city는 회사의 함수
name_bits = math.log2(400 * 400 * 1000)
total_bits = 100_000 * (attr_bits + name_bits)
out["capacity"] = dict(attr_bits_per_person=round(attr_bits, 1), name_bits_per_person=round(name_bits, 1),
                       total_Mbit=round(total_bits / 1e6, 2), cap_124M_Mbit=round(2 * 124e6 / 1e6, 0),
                       fraction_of_124M=round(total_bits / (2 * 124e6), 4), fraction_of_302M=round(total_bits / (2 * 302e6), 4))

Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: out[k] for k in ("mean_column_summary", "multi2_to_multi5_delta", "unique_prefix_100k",
                                      "in_context_cells", "passes", "mixed_bio_passes_bioS_single", "capacity", "couple_company_city_cells", "bits", "baselines_pct")}, indent=1))
