# 02. 계보와 관련 자료

## 1. 계보: 이 논문이 서 있는 자리

| 갈래 | 선행 | 이 논문이 가져온 것 | 이 논문이 바꾼 것 |
|---|---|---|---|
| 검증기로 고르기 | Cobbe 외 2021 (GSM8K 검증기, 최선 N) | 최선 N 기준선 | 가중 최선 N (Li 외 2023 방식) |
| 단계 검증기(PRM) | Lightman 외 2023 (PRM800k, 최솟값 집계), Uesato 외 2022, Wang 외 2023 (Math-Shepherd, MC 라벨) | Math-Shepherd식 MC 소프트 라벨 | PRM800k 사람 라벨을 안 씀(분포 이동), **마지막 단계 점수** 집계 (Sec 5.1, 부록 E) |
| 트리 탐색 | Yao 외 2023 (Tree of Thoughts), Feng 외 2024 (AlphaZero식) | 빔 탐색 (BFS-V 비슷) | lookahead를 "무작위성 없는 MCTS의 특수형"으로 정의 (Sec 5.2) |
| 순차 수정 | Madaan 외 2023 (Self-Refine), Qu 외 2024 (RISE, arXiv:2407.18219) | 오답을 문맥에 넣고 정답을 SFT | 온폴리시 롤아웃 대신 독립 샘플을 이어 붙임 + 편집 거리 매칭 (Sec 6.1, 부록 H) |
| 사전학습 대 추론 계산 | Hoffmann 외 2022 (6ND), Sardana·Frankle 2023 (추론 포함 스케일링), Villalobos·Atkinson 2023 | X=6ND, Y=2ND 근사 | 교환율을 R=D_inf/D_pre에 매개화 (Sec 7) |
| 추론 계산의 스케일링 | Jones 2021 (보드게임), Brown 외 2024 (Large Language Monkeys, arXiv:2407.21787, 같은 시기) | 난이도 의존성 | "계산 최적" 개념과 5구간 난이도 정의 |

`chinchilla/`의 6ND 분석에서 이미 확인했듯 6ND는 근사이고 (`../chinchilla/README.md` 인용 카드 4, "같은 계산량" 약 17% 차이), 이 논문의 R 정의도 같은 근사에 기댑니다.

## 2. 이후 문헌 (제목과 날짜만 확인, 본문은 읽지 않음)

- Wu 외, Inference Scaling Laws (arXiv:2408.00724): 같은 시기에 추론 계산의 최적 배분을 다룬 병행 연구. 본문은 읽지 않았습니다.
- Setlur 외, RL on Incorrect Synthetic Data Scales the Efficiency of LLM Math Reasoning by Eight-Fold (arXiv:2406.14532): 이 논문이 PRM의 "가치 추정" 해석에 인용합니다.
- Guo 외, DeepSeek-R1 (arXiv:2501.12948, 2025-01-22): 검증기·탐색 없이 긴 사고를 RL로 학습해 추론 계산을 늘리는 길입니다. 이 묶음의 100번 분석(`../deepseek_r1/`)이 다룹니다. 이 논문의 두 축(검증기 탐색, 순차 수정)과 다른 축으로, 순차 수정을 학습된 긴 사고로 대체한 계보입니다.
- Muennighoff 외, s1: Simple test-time scaling (arXiv:2501.19393, 2025-01-31)와 Chen 외, Overthinking of o1-Like LLMs (arXiv:2412.21187, 2024-12-30): 긴 추론의 비용 대비 이득과 과잉 사고를 다룹니다. 초록 수준으로만 알고, 이 논문의 결론이 어떻게 수정되는지는 읽지 않았습니다.

## 3. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `../cannot_self_correct/` (6번) | 이 논문 [15]로 인용됩니다. 외부 신호 없는 프롬프트 기반 자기 수정은 안 된다는 결과이고, 이 논문은 "파인튜닝한 수정 모델 + 검증기 선택"으로 그 한계를 우회합니다. 그쪽에서 GSM8K GPT-3.5는 오답의 31.5%를 고치고 정답의 11.6%를 깨뜨렸습니다 (`../cannot_self_correct/analysis/03_analysis.md` §5). 이 논문의 "정답의 38% 되돌림"은 같은 종류의 수치입니다 (`03` §7). |
| `../self_repair/` (1번) | 같은 예산의 독립 샘플링 대비 자기 수정의 이득은 작고 피드백 품질에 달렸다는 결과입니다. 이 논문의 그림 6·8(순차 대 병렬 +1–2.6%p, 표본 오차 안)과 방향이 같습니다. |
| `../error_location_correction/` (2번) | 오류 위치를 알면 수정이 좋아진다는 결과로, 이 논문의 수정 모델이 "오답 위치를 모른 채" 편집 거리로 맞춘 오답만 보는 한계를 비춥니다. |
| `../self_correction_survey/` (7번) | 오라클 사용, 약한 초기 응답, 불공정 비교의 세 판정 축. 이 논문의 난이도 구간은 오라클(정답 기반)과 예측(검증기 기반) 두 판이어서 이 축에 직접 닿습니다. |
| `../critique_mechanism/` (261번) | 수정 신호가 실제로 다음 답에 반영되는가를 모델 내부에서 본 분석입니다. |
| `../precise_uncoupled/` | 리뷰어 정밀도가 높아도 수정 반영(업테이크)이 안 따라오는 결과로, 진단 품질과 수정 반영의 분리 문제입니다. |
| `../deepseek_r1/` (100번, 진행 중) | 순차 수정을 RL로 학습한 긴 사고로 바꾼 갈래. |
| `../chinchilla/`, `../kaplan_scaling/` | 사전학습 계산 쪽 6ND와 스케일링 법칙. |


## 4. 공개 자료

| 자료 | 있나 | 비고 |
|---|---|---|
| 공식 코드 | 없음 | 논문에 코드 링크가 없고 `gh search repos`로도 찾지 못했습니다. |
| 문항별·궤적별 결과 | 없음 | 그림 점만 있습니다. 그래서 이 분석은 PDF 벡터에서 점을 읽었습니다. |
| PRM·수정 모델 가중치 | 없음 | PaLM 2-S\* 기반으로 비공개입니다. |
| 수정 모델 학습 데이터 생성 | 논문 안 서술(Sec 6.1, 부록 H)뿐 | 저자는 "Training revision models with synthetic data. Coming soon, 2024" [1]를 인용하지만 이 분석에서는 찾지 못했습니다. |
| 서드파티 재현 | `huggingface/search-and-learn` | Apache-2.0, 별 1,134, 마지막 push 2026-09-23 (`gh api`, 2026-12-04). 설명: "Recipes to scale inference-time compute of open models". 공식 구현이 아니며, 읽거나 실행하지 않았습니다. |
| PRM 학습 데이터(선행) | `openai/prm800k` | MIT, 별 2,153, 마지막 push 2023-06-01. 이 논문은 이 사람 라벨을 쓰지 않았습니다. |

## 5. 판본·학회 정보

- arXiv: v1 하나(2024-08-06). abs 페이지 라이선스 CC BY 4.0 (2026-12-04 확인).
- ICLR 2025: 공식 목록 `iclr.cc/static/virtual/data/iclr-2025-orals-posters.json`에서 확인(id 31924, "Accept (Oral)", Oral Session 1A, 2025-04-23, 저자 Charlie Snell, Jaehoon Lee, Kelvin Xu, Aviral Kumar). 같은 논문의 포스터 항목(id 31024, Poster Session 2)도 있습니다. 목록의 제목은 arXiv와 다르며 "Scaling LLM Test-Time Compute Optimally Can be More Effective than Scaling Parameters for Reasoning"입니다. 사이트 `iclr.cc/virtual/2025/oral/31924`.
- OpenReview는 API가 403(챌린지)이라 최종본과 리뷰를 보지 못했습니다.
