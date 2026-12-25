# 02. 계보와 자료

## 1. 계보

| 단계 | 연구 | 이 논문이 가져온 것 | 이 논문이 더한 것 |
|---|---|---|---|
| 정보 흐름 saliency | Label Words Are Anchors (Wang 외, arXiv:2305.14160) | attention ⊙ 기울기로 토큰 간 정보 흐름을 재는 방식(절 1, 부록 A.2) | 자기회귀 생성 단계의 출력 토큰 사이로 옮김 |
| 객체 환각 지표 | CHAIR (Rohrbach 외, arXiv:1809.02156), POPE (Li 외, arXiv:2305.10355) | 평가 지표 | 토큰 수준 "사람 주석" 라벨(부록 B.1) |
| attention sink | StreamingLLM (arXiv:2309.17453, `streamingllm/`), Massive Activations (arXiv:2402.17762, `massive_activations/`) | sink가 정보 흐름을 바꾼다는 배경(부록 A.2) | 시각 sink가 아니라 출력 토큰 사이의 saliency에 집중 |
| sink와 환각 | OPERA (CVPR 2024), DOPRA, PAI, EAH (arXiv:2411.09968, 같은 저자 그룹), TAME, FarSight, VisAttnSink(Vissink) | "sink 토큰에 대한 과잉 의존이 환각을 부른다"는 관점. 표 1·2의 비교 대상 | 같은 시각 sink 대신 이전 출력 토큰의 saliency 저하를 원인으로 지목 |
| 디코딩 기반 완화 | DoLa, VCD, HALC, ICD, RITUAL, AGLA, SID, ONLY, MemVR | 표 1 비교 | SGRS는 후보 재샘플링, LocoRE는 attention 재가중 |
| 후보 재샘플링 | Generate, but Verify (arXiv:2504.13169, REVERSE), HALC | "생성 중 검증으로 후보를 거른다"는 발상 | 검증 기준이 saliency |
| LVLM 환각 탐지 | 이 저장소의 `selfcheckgpt/`(문장 일관성), `semantic_uncertainty/`(의미 엔트로피), `lm_know_what_they_know/` | 해당 없음(이 논문은 인용하지 않음) | 해당 없음. 탐지 지표의 상수 바닥 비교가 이 문헌의 표준 점검이라는 점이 03에서 쓰임 |

- **이 논문은 EAH(Zhang 외 2024a)와 저자 그룹이 겹칩니다**(Xiaofeng Zhang, Chaochen Gu, Chen Shen, Xiaosong Yuan). EAH, DOPRA, 이 논문은 같은 그룹이 LLaVA-1.5·Qwen2-VL 위에 attention 개입을 쌓은 계열이고, 표 1에서는 EAH 36.4(EMNLP 2025)가 가장 가까운 자기 인용 기준선입니다.
- 이 논문은 `lvlm_attention_sinks/`(2604)와 `eyes_wide_shut/`(2401)를 인용하지 않습니다(두 번째는 발표 시기상 가능했으나 환각 지표가 아닌 시각 패턴 실패).
- 선행 환각 탐지 연구가 쓰는 점검(AUROC, 기준률, 자료 분할)을 이 논문은 쓰지 않습니다. 아래 §2에서 가까운 분석과 접점을 정리합니다.

## 2. 이 저장소의 관련 분석과의 관계

| 폴더 | 접점 | 읽는 법 |
|---|---|---|
| `lvlm_attention_sinks/` | 같은 문제(LVLM에서 attention이 몰리는 곳의 의미)를 시각 sink 쪽에서 본 논문. 개입 효과의 상수 대조, 시험 벤치마크로 고른 층 등 같은 종류의 통제 부재를 지적했음 | 이 논문의 표 2 개선과 α·β 선택도 같은 점검 대상. 이 논문은 층(코드 `[6,7,8]`)·α·β를 어느 자료로 골랐는지 적지 않음 |
| `eyes_wide_shut/` | MLLM의 실패를 이미지 쌍으로 분리(MMVP). 점수 격자(k/150쌍)와 선택 효과를 감사 | 여기서도 점수 격자(CHAIR_S가 k/n인지)를 확인해 n을 역추정함(03 §3) |
| `selfcheckgpt/` | 환각 탐지 점수를 문단 단위 사람 주석에서 AUC-PR과 기준률로 점검, 문단 군집 구간, 문단 정보만 쓰는 오라클 | 이 논문의 표 4·그림 8은 (구간 비율은 있으나) 기준률, AUROC, 군집, 오라클이 없음. 토큰이 이미지·문장에 묶여 있으므로 유효 표본은 12,000보다 작을 것 |
| `semantic_uncertainty/` | 불확실성 점수를 AUROC로 평가하고 길이 정규화 엔트로피 같은 단순 기준선과 비교 | saliency 점수에도 토큰 확률·엔트로피 같은 단순 기준선이 필요 |
| `massive_activations/`, `streamingllm/`, `attention_sink_emerges/` | sink의 출현과 해석 | 이 논문의 saliency는 attention 가중치를 쓰므로 sink 토큰 하나가 정규화 분모를 지배할 수 있음(03 §8 참고) |
| `llava/`, `prismatic_vlms/`, `cambrian1/` | 이 논문의 기준 모델(LLaVA-1.5)과 일반 평가 | 표 2의 LLaVA-1.5 기준선 값이 원 논문 값과 같은지(03 §1 일부) |

## 3. 공식 자료 표

| 항목 | 값 |
|---|---|
| 코드 | github.com/zhangbaijin/LVLMs-Saliency, 기본 브랜치 `master`, 커밋 `05c0d0d`(2026-02-12 "Add files via upload", 이력 1건), 별 70, 포크 2, 생성 2025-03-21, 마지막 push 2026-02-12 |
| 라이선스 | **LICENSE 파일 없음.** GitHub API의 license는 null이고 README 배지만 "MIT". README 인용문 베이스는 "The Fourteenth International Conference on Learning Representations, 2026", OpenReview `sjnErRHXf3` |
| 저장소 크기 | 약 154 MB(GitHub API). 대부분 `Qwen2.5-VL-main/`(예제 이미지)와 `data/aokvqa/validation/data-00000-of-00001.arrow` 60.8 MB(파일당 50 MB 초과라 받지 않음), `observation/`의 이미지 약 40장. sparse checkout으로 최상위 `*.py`, `*.md`, `*.pt`, `.gitignore`만 받음(2.9 MB) |
| 코드 구성 | `demo_step1_llava.py`, `demo_step2_llava.py`, `Qwen-step1.py`, `Qwen-step2.py`(saliency 시각화 분석), `do_reject_sample.py`(SGRS 생성), `hallu_index.py`(사람이 준 단어의 위치 찾기), `modeling_llama.py`, `modeling_qwen2_vl.py`(attention 후크), `enum.py`, `Attention-Qwen.py` |
| **없는 것** | LocoRE(식 8–10) 구현, CHAIR·POPE·MME·MM-Vet·VizWiz·ScienceQA 평가 스크립트, 표 4·그림 8·표 5를 만든 토큰 라벨과 집계 코드, 설정 파일, 결과 파일, 환경·의존성 목록 |
| 코드 의존 | 저장소 밖의 `/root/autodl-tmp/ClearSight/LLaVA`(절대 경로, `sys.path.append`), 같은 그룹의 다른 코드 |
| 프로젝트 페이지 | 없음. README는 세 장의 그림 링크만 가짐 |
| 공개 결과 | 없음. `499775_hall.pt`, `Qwen.pt`(수 KB)는 한 이미지의 토큰 id |
| 평가 자료 | 이 분석에서 받지 않음. POPE(COCO val2014 500장, 질문 9,000개)와 CHAIR(COCO val2014 이미지 수는 논문에 없음)는 선행 논문의 표준 구성으로 알려져 있으나 이 논문이 쓴 구성은 확인되지 않음 |
