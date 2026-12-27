# 02. 계보와 관련 분석

## 1. 이 논문이 서 있는 곳

이 논문은 "자기 보고가 행동과 맞는가"를 시각 입력에 옮긴 진단입니다. 자기 보고 신뢰성을 다루는 텍스트 쪽 논문은 모델이 **말하는 근거**와 **실제로 답을 바꾼 요인**을 갈라 보는 설계를 씁니다. VisualSwap은 그 갈라 보기를 "다시 보겠다"는 말과 이미지 의존성에 적용한 것입니다. 새로운 것은 개입의 종류(이미지를 문맥 중간에 바꿈)와 대상(VLM의 시각 재확인)이고, 방법의 뼈대(문맥을 조작해 자기 보고와 행동을 비교)는 아래 선행과 같습니다.

| 이 저장소의 분석 | 개입 | 자기 보고로 본 것 | VisualSwap과의 관계 |
|---|---|---|---|
| `unfaithful_cot_explanations/` (arXiv:2305.04388) | 퓨샷 정답을 (A)로 바꾸거나 답을 암시하는 편향 단서를 넣음 | CoT가 단서를 언급하는가 | 둘 다 문맥을 조작해 행동이 바뀌는지와 말이 그것을 반영하는지를 봅니다. 여기는 텍스트 단서, VisualSwap은 이미지 교체이고 "말"이 행동 선언("다시 확인하겠다")입니다. 위 논문은 CoT가 편향을 **언급하지 않는** 문제이고, 이 논문은 CoT가 확인을 **언급하지만 이행하지 않는** 문제입니다 |
| `cot_faithfulness/` (arXiv:2307.13702) | CoT를 자르거나 실수를 넣음 | 답이 CoT에 의존하는가 | 이 논문의 그림 4(유지 비율 0, 25, 50, 75, 100%)는 early answering(CoT 자르기)과 같은 모양의 실험입니다. 방향은 반대입니다(여기서는 CoT가 길수록 이미지 의존이 줄어듦) |
| `thought_branches/` (arXiv:2510.27484) | 부분 CoT 뒤를 재표집 | 문장 하나의 인과 영향 | 표 8은 성찰 문장 지점에서 swap하지만 성찰 문장 자체의 인과 영향(그 문장을 빼고 이어 쓴 분포)은 재지 않습니다. 해당 논문은 그런 재표집이 필요하다는 입장입니다 |
| `prefill_self_report/` (arXiv:2606.23671) | 적대적 prefill로 응답을 유도 | 모델이 응답이 자기 것인지 알아채는가 | VisualSwap의 probe도 R_a를 모델의 어시스턴트 턴에 프리필한 구조입니다(부록 F). 모델이 프리필된 텍스트를 자기 것으로 이어 쓰는 성질이 swap 실패의 한 원인일 수 있고, 두 논문은 "문맥에 끼워 넣은 텍스트를 모델이 자기 것으로 받아들인다"는 현상을 공유합니다 |
| `lm_know_what_they_know/` (arXiv:2207.05221) | P(True)·P(IK) | 자기 평가가 정오를 구분하는가 | 확률 보정형 자기 평가입니다. VisualSwap은 확률이 아니라 행동(이미지를 반영한 답)으로 자기 보고(성찰 문장)를 확인합니다 |
| `eyes_wide_shut/` (arXiv:2401.06209) | CLIP은 비슷하고 DINOv2는 다른 이미지 쌍(MMVP) | MLLM이 쌍을 구분해 답하는가 | 같은 모양의 쌍 설계(닮았지만 답이 다른 이미지)입니다. Eyes Wide Shut은 **정적 입력에서의 시각 실패의 원인**(CLIP 특징)을 찾고, VisualSwap은 **같은 입력을 문맥 중간에 바꿀 때의 동적 실패**(텍스트 관성)를 봅니다. 표 3·11이 두 이미지가 독립적으로는 비슷하게 풀린다고 보이는 것은 정적 실패가 원인이 아니라는 통제 역할입니다 |
| `cannot_self_correct/`, `self_correction_survey/`, `reflexion/` | 자기 수정 | 외부 신호 없이 고치는가 | 자기 수정 논쟁의 시각판입니다. 여기서는 "고칠 수 없다"가 아니라 "다시 보겠다는 말이 입력을 다시 읽게 만들지 못한다"입니다 |
| `precise_uncoupled/` (arXiv:2607.15388) | 리뷰어의 비판 정밀도 | 비판이 다음 답을 바꾸는가 | 진단·언급과 반영이 분리된다는 같은 구조입니다(말해진 비판 대 반영된 비판) |

## 2. 구성 요소별 출처

| 요소 | 출처 |
|---|---|
| 짝 이미지로 시각 의존성을 재기 | `eyes_wide_shut/`의 MMVP 계열, 논문 자체는 CLIP·SSIM·LPIPS로 유사도를 확인 |
| 모델이 쓴 CoT의 일부를 남기고 이어 쓰기 | `cot_faithfulness/`의 early answering, `thought_branches/`의 재표집 |
| 문맥 프리필 | `prefill_self_report/`와 같은 구조(어시스턴트 턴에 텍스트 삽입) |
| 시각 주의 점수 | 이미지 토큰으로 가는 주의 확률의 합. LVLM 주의 분석 계열(`lvlm_attention_sinks/`, `saliency_hallucination/`) |
| 대상 모델 | `qwen3_vl/`(Qwen3-VL 보고서), Kimi-VL, ERNIE-4.5-VL, OpenVLThinker, VL-Rethinker |
| 데이터 원본 | MathVista, MathVerse, MathVision, MMMU-Pro |
| 평가 틀 | VLMEvalKit(공식 코드의 `vlmeval/`가 포크 일부) |

주의: `lvlm_attention_sinks/`는 LVLM의 시각 토큰 중 일부(sink)가 주의를 모으는 구조를 다룹니다. 이미지 토큰 주의의 합은 소수 토큰에 쏠릴 수 있어서 "이미지 정보를 쓰는 정도"와 같지 않을 수 있고, VisualSwap의 S_vis도 같은 해석 한계를 받습니다(`03` §7).

## 3. 이후 문헌과의 관계

이 논문은 2026-05 공개라 같은 시기 후속 문헌은 확인하지 못했습니다. 이 저장소에서 가까운 것은 위 표뿐입니다. 이 폴더에서는 새 후속 논문을 찾지 않았습니다(웹 검색은 쓰지 않았고 `reading_list.md`의 인접 행만 봄).

## 4. 자료 표

| 자료 | 주소 | 라이선스 | 비고 |
|---|---|---|---|
| 논문 | arxiv.org/abs/2605.15864 | CC BY 4.0 (abs 페이지, 2026-12-27) | v1, v2 본문 동일 |
| 프로젝트 페이지 | visualswap.github.io | 명시 없음 | 코드 링크, 초록 |
| 코드 | github.com/visualswap/visualswap | **라이선스 없음**(GitHub API `license: null`) | 별 16, 마지막 push 2026-08-22, 8.4 MB, 커밋 `b84c052`. `repo/`에 얕게 clone해 정적으로 읽음 |
| 데이터 | huggingface.co/datasets/ChufanSHI/VisualSwap | **라이선스 없음**(HF API `license: null`, 게이트 없음) | parquet 4개(MathVista_MINI, MathVerse_MINI, MathVision, MMMU_Pro_10c_COT), 800 쌍, 이 폴더에서는 받지 않음 |
| 문항별 결과 파일 | 없음 | | 저자가 출력(JSON)과 점수를 공개하지 않음 |
