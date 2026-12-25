"""공개된 평가 프롬프트 파일(repo/data/prompts_for_human_evaluations.jsonl, 1048줄)로 논문의 평가 집합 서술을 다시 센다.

P1 총수·혼합 모달 수·범주별 수가 논문(§4.1, 표 11–14의 N)과 같은지
P2 범주 구성이 혼합 모달 부분집합과 텍스트만 부분집합에서 얼마나 다른지
P3 범주별 승률이 같다고 두었을 때 혼합 모달 부분집합의 기대 승률(구성 효과)과 관측 승률의 차이
P4 이미지 수, 프롬프트 길이, 이미지 출처 도메인

공식 저장소(facebookresearch/chameleon)를 repo/ 에 얕게 clone 해야 한다(Chameleon Research License, 파일은 게시본에 넣지 않는다).
실행: tools/memguard.sh 1024 python3 -I analysis/prompts_check.py   (BLAS 스레드 1, 1초 이내)
"""
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
rows = [json.loads(l) for l in open(HERE.parent / "repo" / "data" / "prompts_for_human_evaluations.jsonl", encoding="utf-8")]
E = json.loads((HERE / "eval_results.json").read_text())
T = E["tables_11_14_raw_(wins,ties,losses,printed_win_rate_%)"]
CATS = ["Advice", "Article", "Brainstorming", "Comparison", "Explanation", "How-to", "Hypothetical", "Identification", "Other", "Reasoning", "Report", "Story"]

R = {}
tot = Counter(r["task_type"] for r in rows)
mix = Counter(r["task_type"] for r in rows if r["image_urls"])
txt = Counter(r["task_type"] for r in rows if not r["image_urls"])
n_tab = {c: sum(T["Gemini+"][c][:3]) for c in CATS}
R["P1"] = {"n": len(rows), "mixed": sum(mix.values()), "text_only": sum(txt.values()), "paper": {"n": 1048, "mixed": 441, "text_only": 607},
           "category_counts_equal_table_N": all(tot[c] == n_tab[c] for c in CATS), "by_category": {c: [tot[c], mix[c], txt[c]] for c in CATS},
           "img_tag_count_equals_url_count_all_rows": all(r["prompt"].count("<img>") == len(r["image_urls"]) for r in rows),
           "unique_ids": len({r["id"] for r in rows}), "duplicate_prompts": len(rows) - len({r["prompt"] for r in rows})}
R["P2"] = {"mixed_share_by_category_%": {c: round(100 * mix[c] / tot[c], 1) for c in CATS},
           "category_share_in_mixed_%": {c: round(100 * mix[c] / 441, 1) for c in CATS},
           "category_share_in_text_only_%": {c: round(100 * txt[c] / 607, 1) for c in CATS},
           "note": "Story(41)는 모두 텍스트만, Hypothetical·Article·Report는 혼합 모달이 적고, Identification은 97개 중 94개가 혼합 모달이다."}
R["P3"] = {}
for b in T:
    rate = {c: (T[b][c][0] + 0.5 * T[b][c][1]) / sum(T[b][c][:3]) for c in CATS}
    exp_mix = sum(mix[c] * rate[c] for c in CATS) / 441
    exp_txt = sum(txt[c] * rate[c] for c in CATS) / 607
    obs_mix = (T[b]["Mixed-modal"][0] + 0.5 * T[b]["Mixed-modal"][1]) / 441
    obs_txt = (T[b]["Text-only"][0] + 0.5 * T[b]["Text-only"][1]) / 607
    R["P3"][b] = {"expected_mixed_%": round(100 * exp_mix, 1), "observed_mixed_%": round(100 * obs_mix, 1), "expected_text_only_%": round(100 * exp_txt, 1),
                  "observed_text_only_%": round(100 * obs_txt, 1), "observed_minus_expected_mixed_pt": round(100 * (obs_mix - exp_mix), 1),
                  "composition_only_gap_mixed_minus_text_pt": round(100 * (exp_mix - exp_txt), 1), "observed_gap_pt": round(100 * (obs_mix - obs_txt), 1)}
R["P3"]["note"] = "범주 구성만으로 생기는 혼합 대 텍스트 차이(composition_only)를 뺀 뒤에도 남는 차이가 입력 모달리티 효과의 거친 추정이다. 범주×모달리티 표가 없어 범주 안에서 두 모달리티의 승률이 같다는 가정을 쓴다(표본 오차 반영 안 함)."
words = [len(r["prompt"].split()) for r in rows]
R["P4"] = {"images_per_prompt": dict(Counter(len(r["image_urls"]) for r in rows)), "prompt_words_median": median(words), "prompt_words_mean": round(mean(words), 1),
           "top_image_domains": Counter(urlparse(u).netloc for r in rows for u in r["image_urls"]).most_common(6),
           "n_image_urls": sum(len(r["image_urls"]) for r in rows), "unique_image_urls": len({u for r in rows for u in r["image_urls"]})}
(HERE / "prompts_results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False))
print(json.dumps(R, indent=1, ensure_ascii=False))
