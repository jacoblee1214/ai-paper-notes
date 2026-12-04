# 02. 계보와 관련 연구: Are Emergent Abilities a Mirage? (arXiv:2304.15004)

후속·반론 논문은 arXiv API로 받은 초록(2026-12-04)만 읽었습니다. 본문은 읽지 않았으므로 "초록 수준"입니다. 원전(Wei et al. 2022)은 초록과 이 논문의 인용만 봤습니다.

## 1. 계보: 이 논문이 기대는 것

| 구성 요소 | 출처 | 이 논문에서의 쓰임 |
|---|---|---|
| 창발 능력의 정의와 목록 | Wei et al. 2022, arXiv:2206.07682, TMLR 2022 (초록: "작은 모델에는 없고 큰 모델에는 있는 능력, 작은 모델 성능의 외삽으로 예측 불가") | 반박 대상. 정의의 두 성질(급함·예측 불가능)로 쪼갬(§1) |
| 137개 창발 목록 | Wei의 블로그 "137 emergent abilities of large language models"(2022-11-14) | BIG-Bench 67개 과제 목록이 그림 5B, C의 원자료(`03` §5에서 67개 일치 확인) |
| 창발 점수(식 1) | Srivastava et al. 2022(BIG-Bench), arXiv:2206.04615 | 지표별 "가능한 창발" 분포(그림 5A) |
| 지표 때문이라는 가설 | BIG-Bench 논문(Srivastava)이 이미 "정확도는 급하지만 교차 엔트로피는 매끄럽다"고 논의, Ganguli et al. 2022 "Predictability and Surprise" | 이 논문은 그 논의를 "예측"으로 바꿔 시험했다고 주장(§6) |
| 매끄러운 스케일링 법칙 | Kaplan 2020(arXiv:2001.08361), Hoffmann 2022(arXiv:2203.15556), Hestness 2017 외 | 수식 모형의 L_CE = (N/c)^α(§2) |
| 대안 설명 | Caballero et al. 2022 BNSL(arXiv:2210.14891, 구간별 거듭제곱), Michaud et al. 2023 양자화 모형(arXiv:2303.13506, NeurIPS 2023) | §6에서 비교: 전자는 창발이 실재, 후자는 강한 데이터 가정에서 실재 |
| 모형 평가 대상 | GPT-3(Brown 2020), InstructGPT(Lowe·Leike 2022), LaMDA, PaLM | 공개 질의가 가능한 것은 GPT뿐이라 §3, 나머지는 BIG-Bench 공개 점수(§4) |

## 2. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `data_constrained/`(Scaling Data-Constrained LMs, arXiv:2305.16264) | 같은 NeurIPS 2023 수상 묶음(그 논문은 Outstanding Main Track **Runner-Up**, 이 논문은 Outstanding Main Track Paper). 둘 다 "손실은 매끄러운 법칙을 따른다"를 전제로 함. 이 논문은 그 법칙 위의 **하류 지표**가 무엇을 만드는지를 다룸 |
| `dclm/`(DataComp-LM, arXiv:2406.11794) | 평가 지표·벤치마크 구성이 결론을 바꾸는 또 다른 사례. DCLM은 중심화(기준선) 정규화와 문항 표본 오차(`dclm/analysis/03_analysis.md` §5.5), 이 논문은 지표의 비선형성과 문항 수 |
| `eval_error_bars/`(arXiv:2411.00640), `little_power/`(arXiv:2010.06595) | 문항 수·검정력 논증의 정식 도구. 이 논문의 "해상도 = 1/문항 수"는 이 둘의 특수한 경우(0개 관찰)이며 `03` §4의 3의 법칙 상한과 같은 계열 |
| `construct_validity/`(arXiv:2511.04703) | "과제와 지표는 다른 선택"(§6 시사점 1)은 구성 타당도 논의와 같은 방향 |
| `small_scale_proxies/`(arXiv:2309.14322) | 작은 규모에서 큰 규모의 거동을 예측하려는 동기가 같음 |

## 3. 이후·동시기 연구와의 관계 (초록 수준)

| 논문 | 초록이 말하는 것 | 이 논문과의 관계 |
|---|---|---|
| Du et al. 2024 "Understanding Emergent Abilities of Language Models from the Loss Perspective", arXiv:2403.15796, NeurIPS 2024 | 규모 대신 사전학습 **손실**로 보면, 같은 손실의 모델은 모델·데이터 크기가 달라도 하류 성능이 같고, 손실이 **특정 임계값 아래**로 떨어질 때 **지표의 연속성과 무관하게** 창발이 나타남 | **부분 반박.** 지표를 연속으로 바꿔도 사라지지 않는 창발이 있다는 주장. 이 논문의 "지표가 전부"를 약하게 만듦 |
| Schaeffer et al. 2024 "Why Has Predicting Downstream Capabilities of Frontier AI Models with Scale Remained Elusive?", arXiv:2406.04391 | 다지선다 벤치마크의 하류 성능은 음의 로그우도에서 일련의 변환을 거치며 규모와의 통계적 관계가 점점 나빠진다 | **같은 저자 후속.** 이 논문의 주장을 로그우도 → 정답 확률 → 정확도 변환 단계별로 정량화 |
| Hu et al. 2023 "Predicting Emergent Abilities with Infinite Resolution Evaluation", arXiv:2310.03262 | 작은 모델도 기존 평가의 해상도가 모자라 보이지 않는 개선이 있다 | 해상도 논증(§2 요인 2)과 같은 방향, 새 평가 방식 제안 |
| Lu et al. 2023 "Are Emergent Abilities in LLMs just In-Context Learning?", ACL 2024, arXiv:2309.01809 | 1000회 넘는 실험으로, 창발이 맥락 내 학습·모델 기억·언어 지식의 조합이라는 이론 | **다른 설명.** 지표가 아니라 프롬프팅이 교란 요인 |
| "Observational Scaling Laws and the Predictability of Language Model Performance"(222번), arXiv:2405.10938, NeurIPS 2024 스포트라이트 | 공개 모델 약 100개로 저차원 능력 공간의 스케일링 법칙을 만들고, 창발처럼 보이는 능력이 이 공간에서 예측 가능하다는 결과(초록의 "surprising" 예측) | **창발을 예측하는 쪽.** 지표 바꾸기 대신 모델군 통합으로 해결 |
| "Smooth Scaling Laws Hide Stepwise Token Learning"(273번, arXiv:2606.29858, NeurIPS 2026 스포트라이트) | 토큰별 손실 궤적을 시그모이드로 적합하면 토큰 학습이 국소적 전이에 몰려 있고, 이 학습 시점 스펙트럼이 스케일링 법칙의 모양을 지배함 | **반대 방향.** 매끄러운 곡선 아래에 계단이 있다는 주장. 이 논문이 "지표 쪽 계단"을 지웠다면 273번은 "토큰 쪽 계단"을 찾음. 둘은 모순이 아니라 집계 수준이 다름 |
| Michaud et al. 2023 양자화 모형, arXiv:2303.13506, NeurIPS 2023 | 지식·기술이 이산 덩어리(quanta)이고 사용 빈도 거듭제곱으로 손실 법칙과 갑작스러운 능력 출현을 함께 설명 | 이 논문 §6에서 "강한 데이터 가정에서 실재"로 인용 |

## 4. 이 논문 결론의 성립 범위 (정리)

- **성립하는 부분(우리 재계산으로 확인).** 같은 출력에서 지표만 바꾸면 급함이 줄어든다(`03` §3, GPT 4점의 창발 점수 4791 대 3.7), BIG-Bench의 창발 과제 67개의 94%가 MCG·정확 일치이고(`03` §5), LaMDA 과제 둘(irony, sports)은 Brier에서 매끄러워진다(`03` §5.3).
- **약한 부분.** 그 94%는 전체 과제의 76%가 이미 이 두 지표라는 기저율 위에 있고(`03` §5.2), 같은 점검을 다른 과제 둘(logical args, swahili proverbs)에 하면 Brier 쪽이 더 "창발 점수가 큰" 곡선입니다(`03` §5.3). 수식 모형의 곡선도 점 4개일 때만 급하다(`03` §2).
- **반박되는 부분.** "지표가 완전히 설명한다"(§6)는 Du 2024(초록)의 손실 임계값 결과와 충돌하고, 매끄러움은 집계 수준에서만이라는 273번과 모순되지는 않지만 다른 층의 이야기입니다(모두 초록 수준).

## 5. GitHub·자료 표 (2026-12-04 확인)

| 자료 | 주소 | 라이선스 | 비고 |
|---|---|---|---|
| 논문 | arXiv:2304.15004 (v2) | CC BY-NC-ND 4.0 | NeurIPS 2023 구두, Outstanding Main Track Paper |
| 저자 코드 | **찾지 못함** | - | 저자 GitHub 사용자의 저장소 목록(100여 개 중 이름에 emerg·mirage 없음), 저장소 검색 결과 없음. 논문·초록에 링크 없음 |
| BIG-Bench | github.com/google/BIG-bench | Apache-2.0, 별 3,242, 마지막 push 2024-07-19 | `bigbench/benchmark_tasks/<과제>/results/scores_*.json` 9,085개, 합 131 MB. 우리는 BIG-G T=0·GPT·PaLM·Gopher 4,920개(70 MB, 파일당 1 MB 미만)를 받음 |
| Wei 137개 목록 | jasonwei.net/blog/emergence | 명시 없음 | 블로그 HTML 한 쪽을 `data/`에 둠(비공개 저장소 밖으로 내보내지 않음) |
