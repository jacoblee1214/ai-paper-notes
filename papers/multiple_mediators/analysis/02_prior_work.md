# 02. 계보와 이후 문헌

표시: **[논문]** = 이 논문의 참고문헌에서 가져온 것(원문은 읽지 않았습니다). **[초록 확인]** = arXiv API로 초록만 읽은 것. 둘 다 아닌 항목은 없습니다.

## 1. 계보: 무엇이 새롭고 무엇이 고전인가

| 요소 | 출처 | 이 논문에서의 역할 |
|---|---|---|
| NIE, 자연 직접·간접 효과 | Pearl 2001 [논문] | 정의 2.1(각주 1이 Pearl의 NIE를 PIE라 부름) |
| 경로 특정 효과(PSE), recanting witness | Avin, Shpitser, Pearl 2005 [논문] | PIE = 우회 간선을 막은 PSE(명제 3.1a), skip connection이 모든 성분에 우회를 만든다는 논거 |
| 순수·총 간접 효과 | Robins & Greenland 1992 [논문] | PIE, NIE의 명명 |
| 총효과 3분해, 4분해, 매개 상호작용 | VanderWeele 2013, 2014 [논문] | INT = 매개 상호작용(INT_med). 식 (1)은 새 식이 아니라 이 분해를 순전파 네 번으로 쓴 것 |
| 상호작용의 해석 | Ikram & VanderWeele 2015, VanderWeele 2019 [논문] | "INT는 제거할 잡음이 아니라 진단"(§6)의 근거 |
| 활성 패칭, 인과 매개로서의 해석 | Vig 외 2020(성별 편향, NIE ≈ PIE 가정), Geiger 외 2021, Meng 외 2022 [논문] | 이 논문의 대상 |
| noising과 denoising이 다르다 | Heimersheim & Nanda 2024 [논문] | AND/OR 회로 위상으로 설명했고 이 논문은 INT의 부호와 크기로 일반화(§3) |
| 경로 패칭, 속성 패칭 | Goldowsky-Dill 외 2023, Syed 외 2024 [논문] | 근사 추정량. 이 논문은 정확한 패칭만 씀 |
| 회로 평가와 불안정성 | Wang 외 2023(IOI), Hanna 외 2023·2024, Miller 외 2024, Shi 외 2024, Makelov 외 2023, Grant 외 2026, Méloux 외 2026 [논문] | 반례를 INT로 통일해 설명 |
| 반사실의 어려움(과잉 결정, 선점) | Mueller 2024, Mueller 외 2026 [논문] | 중복성이 INT를 만든다는 논의 |
| 합 분해의 뫼비우스 구조 | (집합 함수의 하사니 배당) 이 논문은 인용하지 않음 | 정리 4.1은 같은 구조의 항등식(`03` §3) |

**새로운 것.** (1) 활성 패칭이 재는 양이 NIE이고 denoising은 다른 양(PIE)이라는 정의를 VanderWeele의 분해 위에서 정확히 쓰고 INT를 이름 붙인 것. (2) INT의 곡률 표현과 상한(명제 3.2). (3) 다중 성분 효과를 NIE 합과 xINT로 쓴 것(정리 4.1)과 IOI·Greater-Than 회로에서의 측정. **새롭지 않은 것.** noising ≠ denoising(Heimersheim & Nanda), 백업 헤드가 단일 ablation에서 안 보인다는 사실(Wang 외), 충실도의 비단조성(Shi 외), 뫼비우스 반전 자체.

## 2. 가까운 대안과의 관계

- **Heimersheim & Nanda 2024:** AND/OR로 noising과 denoising의 차이를 설명합니다. 이 논문의 게이트 표(`03` §5)에서 AND는 PIE 0·NIE 1, OR는 PIE 1·NIE 0이라 정확히 같은 구분이 나옵니다. 이 논문의 추가는 "INT < 0 또는 > 0이 AND/OR만이 아닌 여러 기능 역할을 가린다"(§5.1)는 점과 곡률 상한입니다.
- **Wang 외 2023(IOI):** 조합 ablation으로 backup을 찾았습니다. 이 논문은 그 방법이 xINT를 직접 잰 것이라고 읽습니다(§5.3).
- **평균 소거·무작위 소거:** 어떤 입력도 만들지 않는 값이라 PIE와 INT가 정의되지 않습니다(§5). 그 대신 분포 이탈이 문제가 됩니다(Makelov 외 2023, Grant 외 2026 [논문]).
- **이 저장소의 `dead_salmons/`(323):** 해석 도구에는 신호 없는 대조(무작위 초기화, 셔플)가 있어야 한다고 요구합니다. 이 논문은 INT의 부호·크기 군집이 기능 역할을 따른다고 하지만 그런 널 대조가 없습니다(`04` C11).

## 3. 이후 문헌이 바꾼 것 (arXiv API로 확인한 초록, 2026-12-23)

Semantic Scholar 인용 목록(2026-12-23 조회, 요청 한도로 일부만 받음)에서 관련 있는 것만 읽었습니다. 본문은 읽지 않았고 초록 수준입니다.

| 논문 | 판단 |
|---|---|
| **Slaying the Hydra: Interaction-Aware Circuit Discovery in Language Models** (arXiv:2610.04017, Vaidyanathan(같은 첫 저자), Urbaniak 외, v2 "revised after review") [초록 확인] | "성분을 하나씩 점수 매기면 맥락 의존 효과가 순위를 왜곡"한다는 문제를 이어, 증인(witness) 변수를 쓰는 실제 인과 관계(actual causality)의 추정량 WISE를 성분·증인 집합에 대한 기댓값으로 바꿔 조합 열거를 피하고, 이를 목적함수로 학습하는 회로 발견법 JuntaLearner를 제안. 이 논문(§6)이 말한 "조합 탐색 없이는 INT를 통제할 수 없다"에 대한 후속 해법. 코드 BasisResearch/hydra-paper(Apache-2.0) |
| **What Can Activation Patching Actually Establish?** (arXiv:2611.39166, NeurIPS 2026 워크숍 TAE 포스터) [초록 확인] | 단일 지점 패칭으로는 "업스트림 헤드가 바뀐 뒤에도 이 헤드의 효과가 그대로인가"를 검정할 수 없다고 보고, 직접 검정(네 점 수송 대비)을 제안. IOI에서 S-Inhibition을 바꿔도 Name Mover의 효과가 중앙값으로 전형 크기의 2.62%만 달라졌다고 보고합니다(이 논문 표 3은 S-Inh × NMH 쌍을 싣지 않아 직접 비교는 못 했습니다). 아핀 연결에서도 단일 지점 패칭이 놓치는 상호작용 가족을 증명했다고 하는데 이는 `03` §4.2의 "아핀에서도 xINT ≠ 0"과 같은 방향입니다 |
| **Right Answer, Wrong Mechanism: Detecting Pernicious Divergence in Causal Interventions** (arXiv:2609.39243) [초록 확인] | 활성 패칭과 DAS가 모델의 자연 분포 밖 표현을 만들고 그 분포 이탈이 해롭기도 하다고 하며, 숨은 경로를 심은 GPT-2로 가려내는 방법을 시험. 이 논문의 혼합 꼭짓점(Y(a', M(a)), Y(a, M(a')))이 분포 밖일 수 있다는 점과 같은 층위의 문제 |
| ObserverBench (arXiv:2609.03026) [초록 확인] | 개입·제어에 쓰는 기계적 추정량의 평가. INT를 직접 다루지는 않음(초록 기준) |
| Do Mixture-of-Experts Transformers Repair Routing Errors? (arXiv:2612.12529) [초록 확인] | 이 논문을 인용하지만 초록상 직접 관련 없음 |

반박하거나 수치를 바꾼 후속 연구는 찾지 못했습니다. 인용 목록 전체를 받지 못했으므로 "없다"가 아니라 "초록 수준에서 못 찾았다"입니다.

## 4. 이 저장소의 관련 분석


| 폴더 | 관계 |
|---|---|
| `dead_salmons/` (323) | 해석 도구의 통계·인과 타당도. 이 논문에 무작위 초기화 모형 널을 요구할 수 있음 |
| `sycophancy_not_one/` (331) | "부분공간 ablation" 결과가 기하학적 항등식이라는 점을 확인. 이 논문의 정리 4.1도 항등식이라는 점과 같은 종류의 주의 |
| `rome/` | 인과 추적 = 단일 성분 NIE(noising류, 세 실행). 토이에서 논문의 봉우리가 재현되지 않았음 |
| `induction_heads/` | 묶음 ablation이 개별 ablation보다 효과가 큰 이유(중복·K-composition). xINT의 직접 사례 |
| `sparse_autoencoders/` | SAE 잠재 변수도 매개로 쓸 수 있음(§2). 널 대조(무작위 초기화) 선례 |

## 5. 자료 표

| 자료 | 주소 | 라이선스 | 별 | 마지막 push | 비고 |
|---|---|---|---|---|---|
| 논문 | arxiv.org/abs/2606.27510 | CC BY 4.0 | | v2 2026-11-25 | |
| 공식 코드 | github.com/sankaranv/mech-interp-mediation-analysis | MIT | 0 | 2026-11-09 (HEAD `4ff7f32`) | 코드와 프롬프트·직업 목록만. 결과 배열 없음. 실험은 GPU 필요. `repo/`에 얕게 clone(7.8 MB), 실행하지 않음 |
| Hydra | github.com/BasisResearch/hydra-paper | Apache-2.0 | 0 | 2026-12-04 | 후속 |
| 워크숍 후속 | github.com/Ankush-kadu/activation-patching-reachable-state-geometry | MIT | 0 | 2026-11-28 | 후속 |
| OpenReview | openreview.net/forum?id=DA12jH1hET | | | | NeurIPS 2026 공식 목록 JSON의 paper_url |
