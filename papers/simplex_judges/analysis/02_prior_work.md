# 02. 계보와 관련 연구

arXiv 번호는 이 분석에서 직접 확인한 것만 적었습니다. 논문 참고문헌에서 가져온 항목은 저자·연도·게재처로만 적었습니다.

## 1. 계보

### 1.1 이 논문이 쓰는 도구의 출처

| 요소 | 출처 | 이 논문에서의 역할 |
|---|---|---|
| 정답 없는 평가자 오차 추정 | Dawid & Skene 1979(EM으로 평가자 혼동 행렬과 참 라벨 복원), Raykar 외 2010, Welinder & Perona 2010 | 크라우드소싱과 같은 구조(판정자 = 평가자). 차이: 이 논문의 목표는 라벨 복원이 아니라 후보 **순위** |
| 진단 검사의 불완전한 기준 표준 | Reitsma 외 2009, Umemneku Chikere 외 2019, Sun & Zhou 2025, Sun 외 2024 | "라벨 뒤집기 문제"(label flipping)와 가정 3의 출처 |
| 2×2 표의 기하와 식별 | Fienberg & Gilbert 1970, Black & Craig 2002, Jones 외 2010, Duan 외 2020(Gröbner 기저) | 심플렉스 그림의 직접 선조. 이 논문은 이진 진단 검사의 **정확도 식별**을 **순위 식별**과 다단계 점수로 확장한다고 주장(§2) |
| 순위의 신뢰구간 | Xie, Singh & Zhang 2009(JASA) | 부트스트랩 순위 구간 기준선 |
| 쌍 비교 | Bradley & Terry 1952, Rao & Kupper 1967(동률), Herbrich 외 2006(TrueSkill), Ameli 외 2025(ICLR) | BT 기준선(동률 허용 Rao-Kupper) |
| 예측 기반 추론 | Angelopoulos 외 2023(Science), Chatzi 외 2024(NeurIPS, "prediction-powered ranking of LLMs") | 일부 정답이 있을 때의 대안. 부록 E.1에서 5%·10% 라벨로 비교 |
| 판정자 검증 | Guerdan 외 2025("Validating LLM-as-a-judge systems in the absence of gold labels"), Shankar 외 2024, Jung 외 2025(ICLR, 인간 일치 보장) | 척도가 합의되지 않았을 때의 한계(Guerdan 외)를 이 논문은 "합의된 척도에서도 식별 한계가 있다"로 보강한다고 주장 |
| LLM 판정자 일반 | Zheng 외 2023(MT-Bench, 이 저장소 `llm_as_judge`), Chiang & Lee 2023, Gu 외 2024(서베이) | 판정자-후보 구조와 자기 선호·위치·장황함 편향의 문제 설정 |

### 1.2 이 논문의 위치

- **새로움:** (a) 심플렉스에서 π = 무게중심 좌표, 기대 점수 = 증강 높이라는 기하 대응(식 (1), 정리 3). (b) M=2 대 M≥3의 식별 상전이를 한 틀로(정리 1, 2). (c) 불변성 위반과 판정자 품질을 각각 사전으로 둔 베이즈 민감도 절차. (d) 포함률 기준의 비교.
- **새롭지 않음/정리 수준:** 단일 판정자·이진 점수의 순위 식별(정리 1(i))은 γ가 π의 증가 함수라는 한 줄입니다. 가치는 이를 M≥3과 대비한 점과 정리 1(ii)의 척도 맞춤 논증에 있습니다. M≥3의 모호성은 모호성 군 {A: 1ᵀA = 1ᵀ} 위의 선형 대수 사실이고 판정자를 늘려도 풀리지 않는다는 점이 이 틀의 직접 귀결입니다(`03` §2.3, 우리 유도).
- 이후 인용 연구와 반박은 이 폴더가 확인한 범위에서 확인하지 못했습니다(AISTATS 2026 논문이라 후속 문헌이 적음).

## 2. 가까운 대안

| 대안 | 필요한 것 | 이 논문과의 차이 |
|---|---|---|
| κ·일치율 보고(`llm_as_judge`) | 사람 라벨(부분 집합) | 판정자 품질을 직접 재지만 순위 식별 조건(불변성, J>0)과 연결하지 않음. `03` §9.1 |
| PPI·예측 기반 순위 | 후보·벤치마크마다 라벨 일부 | 라벨 있는 곳에서 점근적 포함 보장. 이 논문은 라벨이 없는 곳이 목표(§7에서 베이즈 확장 가능성만 언급). `03` §6 토이 C |
| 사전분포 없는 최악의 경우 구간(partial identification) | 판정자 오차의 범위 | 이 논문은 사전으로 부드럽게 만들고 민감도 분석. 식별 집합 자체의 크기는 보고하지 않음(`03` §3.2, 토이 B가 그 대용) |
| 후보별 혼동 행렬 추정(Dawid-Skene 확장) | 판정자 ≥ 3 또는 앵커 | 라벨 복원이 목적. 불변성을 가정하지 않고 후보 의존 오류를 추정하지만 식별에 추가 조건 필요 |
| 군집 SE·짝지은 SE(`eval_error_bars`) | 문항별 결과 | **표집(알레아토릭) 부분의 정확한 표준오차.** 이 논문의 부트스트랩 기준선이 이 부분만 반영하는데, 문항·후보 군집을 어떻게 다뤘는지는 논문에 없음 |

## 3. 이 저장소의 다른 분석과의 관계

| 폴더 | 판정 방식 | 이 논문의 틀로 읽으면 |
|---|---|---|
| `llm_as_judge/` (arXiv:2306.05685) | GPT-4 쌍 판정 대 사람 | 우연 보정 κ와 질문 무시 기준선이 보고 규범. 이 논문은 "후보 간 불변성"이라는 다른 축을 추가 |
| `agentic_rubrics/` (2601.04171) | GPT-5가 루브릭 항목 판정(이진), 항목 판정 불안정 2–9%, 효용 라벨도 LLM | 이진 항목이라 정리 1(i)이 적용되는 구조. 항목 판정이 후보(패치)의 스타일에 따라 달라지면 불변성 위반 |
| `pararecover/` (2609.12345) | 14항목 LLM 판정 루브릭, 판정자가 평가 대상이기도 함 | 판정자 = 후보인 자기 선호 사례. 중간 불변성(가정 2)이 필요하고 κ·주석자 간 일치 없음 |
| `car_bench/` (2601.22027) | 환각 실패의 74–77%가 LLM 사용자 시뮬레이터 판정 | 시뮬레이터가 후보 응답에 반응하는 판정자. 불변성이 가장 약한 경우 |
| `paichecker/` (2607.28587) | 점검기 대 사람 라벨, Youden J | 사람 라벨이 있어 후보(에이전트)별 혼동 행렬을 직접 추정할 수 있음 |
| `rmcb_confidence/` (2601.08134) | 정답 라벨 = 문자열 일치 + GPT-5-nano 판정 | 라벨 잡음 5%만 있어도 AUROC 0.67 → 0.65. 이진 라벨이라 정리 1(i) 영역이지만 모델별 라벨 잡음이 다르면 순위를 바꿈 |
| `eval_error_bars/` (2411.00640) | 문항 군집·짝지은 SE | `03` §9.2 |

## 4. 자료 표

| 항목 | 값 |
|---|---|
| 논문 | arXiv:2505.21972 v3(2026-04-05), AISTATS 2026 포스터 id 13705, OpenReview `HxmC9vLZE3`, PMLR 300:1603–1611 |
| 저자 | Vossler(UCSF), Xia(UCSF), Mai(Stanford), Subbaswamy(Johns Hopkins, PMLR 서식은 U. Maryland, Baltimore), Feng(UCSF). 후원: PCORI 상(ME-2022C1-25619), FDA CDRH 연구자의 토론 감사 |
| 공식 코드 | `github.com/jjfenglab/judging-llms-on-a-simplex`, 커밋 `b0e5794`, 190 KB, 별 0, 마지막 push 2026-03-24, **라이선스 파일 없음** |
| 결과·데이터 | 저장소에 없음(SCons 파이프라인이 생성). 벤치마크는 GPQA, MMLU Pro, Omni-MATH, MTBench, SummEval(TLDR)의 공개 판 |
| 의존 | CmdStan, `lab_llm`(jjfenglab/llm-api), OpenAI·Anthropic API |
| 라이선스(논문) | arXiv abs: CC BY 4.0(v1, v2, v3 모두). PDF: "Copyright 2026 by the author(s)" |
| 관련 목록 번호 | reading_list 320(Prediction-Powered Evaluation, 번호만) |

## 5. 학회

- AISTATS 2026 포스터. 공식 JSON의 `decision`: "Accept (Poster)", `eventtype`: Poster, 세션 Poster Session 1, `virtualsite_url` `/virtual/2026/poster/13705`. 제목·저자 5명이 논문과 일치(2026-12-07 확인).
- PMLR v300에서 같은 제목, 쪽 1603–1611, 서지 `vossler26a`, 발행일 2026-08-30으로 확인. 개최지는 PMLR 서식에 따라 Tangier, Morocco.
