# 02. 선행 연구와 관계: Large Language Monkeys (arXiv:2407.21787)

## 1. 계보

1. **pass@k와 불편 추정:** Chen 외 2021(Codex, arXiv:2107.03374)이 pass@k 정의와 식 1을 냈습니다. 이 논문은 정의와 추정량을 그대로 가져와 GSM8K·MATH에서는 "정답 오라클"을 검증기로 둡니다(§2).
2. **많이 뽑아 고르기:** AlphaCode(Li 외 2022)는 문제당 100만 표본까지 성능이 오르는 코딩 사례(§1). 자기 일관성(Wang 외 2023, `../self_consistency/`)은 다수결로 고르기. 검증기 학습은 Cobbe 외 2021(`../training_verifiers/`), 단계별 검증은 Lightman 외 2023(`../prm_verify_step/`).
3. **스케일링 법칙 틀:** GPT-4 보고서의 평균 로그 통과율 거듭제곱 법칙을 coverage에 옮긴 것이 식 2·3입니다(§3.1).
4. **이 논문(2024-07-31):** 표본 수를 추론 계산의 축으로 세우고 coverage 대 precision으로 나눕니다.
5. **같은 달의 병행 연구:** Snell 외 2024(`../ttc_scaling/`, arXiv:2408.03314, 난이도별 배분), Wu 외 2024(arXiv:2408.00724, 추론 스케일링 법칙, 같은 FLOPs에서 작은 모델 + 탐색이 낫다).
6. **이후:** s1(`../s1_budget_forcing/`, 순차 연장), 같은 그룹의 CodeMonkeys, 거듭제곱 형태의 설명(아래 §2).

## 2. 가까운 대안과 이후 문헌

arXiv API로 초록을 확인한 것만 적습니다(2026-12-26).

| 문헌 | 관계 | 이 논문에 대해 바꾸는 것 |
|---|---|---|
| **How Do Large Language Monkeys Get Their Power (Laws)?** (arXiv:2502.17578, Schaeffer 외; ICML 2025 구두. 공식 목록에서 같은 제목 확인) | 이 논문의 거듭제곱 적합을 다시 설명 | 문항 하나에서는 실패율이 k에 지수로 준다(우리 `03` §5의 (1−p)^k). 집계에서 거듭제곱이 나오는 것은 문항별 성공 확률 분포가 0 근처에 무겁게 쌓였기 때문이라고 하고, 이 관점으로 거듭제곱 지수 예측이 상대 오차 1/10, 곧 계산량 2–4자릿수 절약이라고 합니다(초록). 우리 베타 분포 정확 계산(`03` §5)과 같은 구조 |
| **CodeMonkeys** (arXiv:2501.14723, Ehrlich 외) | 같은 그룹의 SWE-bench 후속 | 후보를 많이 만들고 **모델이 만든 테스트로 투표 + 선택 전용 궤적**으로 고릅니다. SWE-bench Verified 57.4%(약 2300달러), 기존 제출 앙상블 선택 66.2%(초록). 선택이 따로 풀어야 할 문제라는 것을 같은 그룹이 인정한 셈 |
| **Inference Scaling Laws** (arXiv:2408.00724, Wu 외) | 같은 FLOPs에서 모델 크기 대 추론 전략 | 이 논문의 §2.3과 같은 방향. 탐색 알고리즘까지 비교 |
| **s1** (arXiv:2501.19393) | 병렬 대신 순차 연장 | 우리 `../s1_budget_forcing/` 05는 s1의 곡선이 절단 쪽에서 온다고 봄. 두 논문의 곡선은 단위(표본 수 대 사고 토큰)가 달라 직접 비교가 안 됨 |
| **Verification Trap** (arXiv:2610.05170) | 생성기와 검증기가 같은 거짓 전제를 공유 | 이 논문의 §5가 말한 "모델이 자기 출력을 평가"가 공유 오류에 취약함(`../verification_trap/`) |

공식 학회 목록의 같은 제목 검색에서 이 논문은 나오지 않았습니다(`README` 학회 절).

## 3. 구성 요소별 출처

| 구성 요소 | 출처 | 이 논문의 몫 |
|---|---|---|
| pass@k 불편 추정, 수치 안정형 | Chen 외 2021 | 사용만 |
| 데이터셋 | GSM8K(Cobbe 외 2021), MATH(Hendrycks 외 2021), MiniF2F(Zheng 외 2021), CodeContests(Li 외 2022), SWE-bench Lite(Jimenez 외 2024) | 사용. 128문항 무작위 부분집합은 자체 선택 |
| 모델 | Llama-3, Gemma, Pythia, DeepSeek-Coder-V2 | 사용 |
| 에이전트 틀 | Moatless Tools(Örwall 2024, 커밋 `a1017b7`) | 사용. 수정 없음(부록 B.1) |
| 보상 모델 | ArmoRM-Llama3-8B(Wang 외 2024) | 사용 |
| 거듭제곱 함수형 | GPT-4 보고서(평균 로그 통과율) | k에 옮김. 새로움 |
| 같은 계열 곡선 평행이동(그림 6) | 이 논문 | 새로움 |
| 선택 방법의 coverage 대비 격차(그림 7) | 이 논문 | 새로움 |
| flaky 테스트·CodeContests 거짓 음성 정량(§4.2) | 이 논문 | 새로움. 단 거짓 양성은 재지 않음 |

## 4. 이 저장소·이웃 저장소와의 관계

- `../self_consistency/`: 다수결 정체가 "정답이 최빈이 아니라서"라는 정확식 해석을 이미 적었습니다. 이 논문의 그림 7이 그 해석의 큰 표본 사례입니다.
- `../training_verifiers/`, `../prm_verify_step/`: 검증기가 N과 함께 오르는지에 대한 반례(PRM은 N=1860까지 오름)를 가진 쪽. 이 논문은 결과 보상 모델 하나(ArmoRM)만 시험했습니다.
- `../ttc_scaling/`, `../s1_budget_forcing/`, `../ttc_can_hurt/`: 5축의 병렬·순차·후보 증가 편향.
- SWE-bench 검증기의 한계: `../swe_bench/`, `../swebench_solved_issues/`(통과 패치 7.8%가 개발자 테스트 전체에서 실패), `../utboost/`(약한 테스트), `../swebench_test_overfitting/`(생성 테스트 과적합), `../swebench_plus/`, `../agentless/`.
- 평가 통계: `../sampling_not_curiosity/`(표집 통제), `../computer_use_precipice/`(pass@k·pass^k의 표본 오차), `../agentic_eval_randomness/`, `../statistical_precipice/`.

## 5. 자료 표

| 자료 | 위치 | 라이선스 | 크기·상태 |
|---|---|---|---|
| 논문 | arxiv.org/abs/2407.21787 (v1 2024-07-31, v2 2024-09-16, v3 2024-12-30) | CC BY 4.0(abs 페이지) | PDF 1.0 MB |
| 공식 코드 | github.com/ScalingIntelligence/large_language_monkeys, 커밋 `ed2bdb0` | Apache-2.0(저장소 LICENSE 파일. GitHub API의 license 필드는 NOASSERTION) | 별 132, 포크 26, 열린 이슈 3, 마지막 push 2024-09-25, 코드 약 1,900줄 |
| 표본 데이터 | huggingface.co/datasets/ScalingIntelligence/monkey_business | MIT(카드) | JSON 22개, 합 18.5 GB, 파일당 333 MB–1.27 GB. **50 MB 한도를 모두 넘어 받지 않음** |
| SWE-bench Lite 표본 | 공개 위치를 찾지 못함 | | 코드 저장소는 GSM8K·MATH·CodeContests·MiniF2F만 지원하고 SWE-bench Lite 생성·평가 코드는 없음 |

데이터 파일 목록(크기, MB): GSM8K 70B 333, GSM8K 8B-Inst 367, MATH 70B-Inst 656, MATH 8B-Inst 687, MATH 8B 785, MATH Gemma-2B 768, Gemma-7B 696, Pythia 70M 1062, 160M 1270, 410M 858, 1B 888, 1.4B 852, 2.8B 824, 6.9B 915, 12B 804, CodeContests 8B-Inst 681, 70B-Inst 755, 8B 1081, Gemma-2B 1203, Gemma-7B 1119, MiniF2F 8B-Inst 949, 70B-Inst 907.
