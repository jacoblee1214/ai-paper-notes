# 02. 계보, 가까운 대안, 자료

이 문서의 선행 연구는 **논문의 §2와 부록이 인용한 것**을 옮긴 것이고 원문은 열어 보지 않았습니다(웹 검색 0회, arXiv·Anthology·GitHub·HF 확인만). 이 저장소의 폴더는 README 인용 카드만 읽었습니다.

## 1. 계보

| 줄기 | 방법 | 이 논문에서의 자리 |
|---|---|---|
| 말한 확신 | Lin 외 2022(말로 표현한 불확실성), Yoon 외 2025(추론 모델용 10단계 범주 + "nudge" 한 턴, 논문이 YVCE라 부름) | YVCE 기준선(학습 없음) |
| 일관성 | Self-consistency(Wang 외 2023) | **제외**(긴 추론을 여러 번 뽑는 비용, Limitations) |
| 로짓·토큰 확률 | 시퀀스 로그확률(Zhou 외 2025), 온도 스케일링(Jiang 외 2021) | 학습 없는 로짓 기준선은 없음. 토큰 로짓 통계 10종을 청크 단위로 집계해 학습시킨 TLCC만 있음 |
| 은닉 상태 프로브 | P(IK)(Kadavath 외 2022), SAPLMA(Azaria & Mitchell 2023), InternalInspector(Beigi 외 2024) | P(IK) 변형 |
| 섭동 안정성 | CCPS(Khanmohammadi 외 2025, 이 논문의 제1저자) | 토큰 수준이라 "표현 규모" 문제로 제외 |
| 추론 모델 전용 | PHSV(Zhang 외 2025, 청크 은닉 상태 MLP를 순차 적용해 조기 종료) | 핵심 기준선과 변형(SFHS, GNN 등)의 출발점 |
| 라벨 | LLM 판정자(Kapoor 외 2024, Zhang 외 2025, Chaudhry 외 2024) | GPT-5-nano 의미 동치 판정 |

## 2. 가까운 대안

- 이 논문의 위치는 "벤치마크 + 비교 연구"입니다. 새 추정기는 SFHS, GNN-SB/SR/CD, CE, LateFusion, ETTIN(-HGA)로 저자들이 직접 만든 변형이고, 원리는 모두 "고정한 LRM의 표현 위에 얹은 사후 분류기"입니다.
- 코드에는 논문 표에 없는 추정기 파이프라인이 들어 있습니다: P(True)(`models/PTRUE_query.py`, `evaluation/PTRUE_evaluation.py`), 로짓 기반 기준선(`models/train_logit_baseline.py`, 입력 2차원: 청크별 평균·최소 로그확률), MCTT, SFHS-HAN, GNN 변형 여러 개(`04` D3). 논문이 말한 "전체 토큰 로짓" 학습 없는 기준선과 가장 가까운 것은 이 로짓 기준선이지만 결과가 논문에 없습니다.
- 같은 문제의 에이전트판은 이 저장소의 `confidence_dichotomy/`(도구 사용 에이전트의 말한 확신과 보정 RL), `last_step_matters/`(deep research의 시점별 판별력)입니다. 둘 다 말한 확신이 신호이고, 이 논문은 **사후 학습 추정기** 쪽입니다.

## 3. 구성 요소별 출처

| 구성 요소 | 출처 |
|---|---|
| 청크 분할 | Zhang 외(2025)의 키워드 규칙에 키워드 추가(표 25) |
| 청크 단위 라벨링 | Zhang 외(2025)의 방식을 변형(표 26 프롬프트) |
| Optuna TPE, Median Pruner | Akiba 외(2019) |
| 합성 목적 0.6·AUROC + 0.4·(1−ECE), 민감도·특이도 ≥ 0.5 제약 | 이 논문(부록 E) |
| 데이터셋 16개 | 부록 B.2의 표(GSM8K, TAT-QA, MedQA, LEXam, ARC, CommonsenseQA2, LogiQA, OpenBookQA, QuaRTz, ReClor / MATH, FinQA, MedMCQA, LegalBench, MMLU-Pro, BBH) |

## 4. 이 저장소의 다른 분석과의 관계

README 인용 카드와 `03` 요약을 읽었습니다.

| 폴더 | 관계 |
|---|---|
| `confidence_dichotomy/` | 도구 사용 에이전트의 말한 확신. 바닐라 확신이 거의 상수이고 ECE는 정확도로 설명됨(R² 0.845). 이 논문에서는 사후 학습 추정기를 쓰고 ECE가 훈련-시험 기준률 이동으로 설명됨(R² 0.48-0.50, `03` §4.3). 둘 다 ECE 단독 비교가 위험하고 상수 기준선이 필요하다는 결론 |
| `last_step_matters/` | 에이전트 궤적의 시점별 AUROC(완료 .85, 진행 50% .60). 이 논문의 완료 시점 말한 확신 AUROC는 0.60(고위험 0.56)으로 크게 낮아 설정 의존성이 큼(`03` §9). `last_step_matters`가 요구한 난이도·길이·상수 기준선 사다리가 이 논문에도 없음 |
| `lm_know_what_they_know/` | P(IK) 은닉 상태 프로브의 출처(Kadavath 외 2022). 이 논문의 P(IK)는 훈련 질문 끝 토큰의 은닉 상태 MLP |
| `whole_elephant/` | 방법 간 차이가 표본 오차 안인지 검정하는 같은 틀. 상위 방법은 구별되지 않고 하위만 구별됨 |
| `overclaim_bench/` | LLM 판정자 하나와 사람 대조 부재라는 같은 약점 |
| `eval_error_bars/` | 군집 SE와 짝지은 차이의 처방. 이 논문은 문항별 점수 비공개라 쓰지 못하고 칸(6×6)으로 대신함 |
| `llm_as_judge/` | LLM 판정자의 일반 타당도(이 논문의 라벨 근거와 같은 계열) |
| `test_set_contamination/` | 해당 없음(암기 문제는 이 논문의 주제가 아님. 다만 MMLU-Pro·BBH·MATH가 6개 LRM의 사전학습에 포함됐을 가능성은 논문에서 다루지 않음) |

로봇·physical AI 폴더와는 겹치지 않아 이웃 저장소의 같은 번호 논문은 없음을 확인했습니다(README 첫 줄 arXiv 번호 검색, 2026-12-07).

## 5. GitHub·자료 표 (확인일 2026-12-07)

| 항목 | 주소 | 라이선스 | 크기·상태 |
|---|---|---|---|
| 코드 | `github.com/ledengary/RMCB` | MIT(LICENSE 파일) | 8.9 MB(raw_data 포함 clone 50 MB), 별 0, 커밋 1개(`4a371fd`, 2026-01-12, "Initial commit"), 마지막 push 2026-01-12 |
| 데이터 | `huggingface.co/datasets/ledengary/RMCB` | 카드에 MIT(논문 B.9는 derived data CC BY 4.0이라 서술, `04` D4) | `data/RMCB/rmcb_public_metadata.jsonl` 단일 파일 **2,831,210,744 바이트(2.83 GB)**, 다운로드 94, 수정 2026-01-10 |
| 데이터 내용 | 카드의 필드: `public_id`, `record_id`(원문 MD5), `dataset`, `model_id`, `model_response`, `grading.overall_grade` | | 확신 점수, 은닉 상태, 청크 라벨 **없음**. 질문과 정답은 재구성 스크립트로 원 데이터셋에서 합쳐야 함 |
| 코드 구성 | `RMCB/`(재구성), `models/`(훈련 약 20개 스크립트), `evaluation/`, `utils/` | | 설치는 conda 환경(Python 3.12.11, CUDA 12.6, H200). 사전학습 가중치·훈련된 추정기·결과 JSON은 저장소에 없음 |

- 데이터 한도(파일당 50 MB, `data/` 200 MB)를 넘어 **데이터는 받지 않았습니다**. 코드는 8.9 MB라 `repo/`에 얕게 clone해 정적으로만 읽었습니다(`gitignore`).
