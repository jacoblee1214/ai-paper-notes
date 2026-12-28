"""R5(정리 부분): VideoChat2 계열 지시 학습 자료와 평가 벤치마크(MVBench, Perception Test, EgoSchema)의 출처 데이터 노출을 정적으로 정리한다.
입력(.scratch/refs, 저장소에는 없음): Ask-Anything `video_chat2/configs/instruction_data.py`(공개 설정, 커밋은 askanything_sha.txt), MVBench 논문 표 1(출처 표기).
IV2 논문 §4.3의 HD 단계 자료 서술(PerceptionTestQA, TVQA, NTU-RGB-D, EgotaskQA, DiDeMo·COCO 접지)과 공개 설정을 대조한다. 학습·평가 영상이 같은지는 모르고 출처 데이터셋 수준의 노출이다.
결과: hd_stage_exposure_results.json
"""
import json, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF = HERE.parent / ".scratch" / "refs"
src = (REF / "instruction_data.py").read_text()
sha = (REF / "askanything_sha.txt").read_text().strip()


def corpus_names(key):
    m = re.search(r'available_corpus\["%s"\]\s*=\s*\[(.*?)\n\]' % key, src, re.S)
    return re.findall(r'available_corpus\["([^"]+)"\]', m.group(1))


stages = {"stage3_instruction_new": corpus_names("videochat2_instruction_new"), "stage4_hd_instruction": corpus_names("videochat2_instruction_hd")}
paper_hd_named = ["PerceptionTestQA", "TVQA", "NTU-RGB-D", "EgotaskQA", "DiDeMo(grounding)", "COCO(grounding)", "GPT-4 annotated videos (Chen et al. 2024a)"]
pat = {"PerceptionTestQA": r"percep|ptest", "TVQA": r"tvqa", "NTU-RGB-D": r"ntu", "EgotaskQA": r"egotask", "DiDeMo(grounding)": r"grounding_didemo",
       "COCO(grounding)": r"grounding_coco", "GPT-4 annotated videos (Chen et al. 2024a)": r"sharegptvideo|sharegpt4v"}
res = {"askanything_commit_read": sha, "n_entries": {k: len(v) for k, v in stages.items()}, "paper_sec4_3_hd_named_sources": {}}
for name, p in pat.items():
    res["paper_sec4_3_hd_named_sources"][name] = {k: [c for c in v if re.search(p, c)] for k, v in stages.items()}
res["public_hd_config_lacks_named_in_paper"] = [n for n in ("PerceptionTestQA", "TVQA", "NTU-RGB-D", "EgotaskQA") if not any(res["paper_sec4_3_hd_named_sources"][n].values())]
res["public_hd_config_other_video_sources_of_interest"] = [c for c in stages["stage4_hd_instruction"] if re.search(r"ego|k710|ssv2|clevrer|next_qa|tgif|vidln|smit|favd", c)]
# MVBench 20개 과제의 출처(MVBench 논문 표 1)
mv = {"STAR": 3, "PAXION": 1, "MiT V1": 1, "FunQA": 1, "CLEVRER": 5, "Perception Test": 4, "Charades-STA": 1, "MoVQA": 1, "NTU RGB+D": 1, "VLN-CE": 1, "TVQA": 1}
assert sum(mv.values()) == 20
in_stage3 = {"CLEVRER": any("clevrer" in c for c in stages["stage3_instruction_new"])}
exposed_paper = {"CLEVRER": "공개 설정 3단계·HD에 reasoning_clevrer_qa/mc", "Perception Test": "논문 §4.3의 HD 단계(PerceptionTestQA), 공개 설정에는 없음",
                 "NTU RGB+D": "논문 §4.3의 HD 단계, 공개 설정에는 없음", "TVQA": "논문 §4.3의 HD 단계, 공개 설정에는 없음"}
res["mvbench_task_sources"] = {"tasks_per_source": mv, "sources_with_training_data_in_mix": exposed_paper,
                               "n_tasks_from_exposed_sources": sum(mv[k] for k in exposed_paper), "n_tasks": 20,
                               "n_tasks_from_exposed_sources_stage3_only(CLEVRER)": mv["CLEVRER"]}
res["other_benchmarks"] = {"Perception Test": "PerceptionTestQA(학습 분할로 보임)가 HD 단계 자료. 표 14의 Perception Test 점수는 HD 단계에서 53.0 -> 60.1로 오름. 평가 분할과 학습 분할의 비중복은 서술 없음",
                           "EgoSchema": "공개 설정에 vqa_ego_qa(EgoQA), 논문에 EgotaskQA(둘 다 Ego4D 계열 QA). EgoSchema 클립도 Ego4D 출처라 영상 영역은 같고 같은 영상인지는 확인되지 않음",
                           "MVBench": "IV2 논문 §4.3이 지시 학습 자료를 'updated training version of MVBench'(원래 1.9M 표본)라고 부름. 평가 벤치마크와 이름이 같은 계열의 자료로 학습하므로 도메인이 같음(표본 겹침 여부는 확인하지 못함)"}
res["caveat"] = "출처 데이터셋 수준의 노출 정리이며 학습·평가 샘플이 겹치는지는 확인하지 못했다. 공개 설정과 논문 서술이 다른 것은 공개 설정이 논문의 HD 단계를 그대로 담지 않았거나 일부만 공개했기 때문일 수 있다(확인 안 함)."
(HERE / "hd_stage_exposure_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(json.dumps({k: res[k] for k in ("n_entries", "public_hd_config_lacks_named_in_paper", "mvbench_task_sources")}, indent=1, ensure_ascii=False))
print(res["paper_sec4_3_hd_named_sources"])
