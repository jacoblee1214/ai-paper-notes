# 02 계보와 자료

## 계보

붕괴 이론을 선형·가우시안 모형에서 다룬 흐름에 "검증기가 거른다"는 한 요소를 더한 논문입니다. 아래는 논문 1.1절과 참고문헌 기준이고, 초록만 읽은 항목은 표시했습니다.

| 갈래 | 문헌 | 이 논문과의 관계 |
|---|---|---|
| 붕괴의 명명과 실험 | Shumailov 외 2024(Nature, `curse_of_recursion/`), Alemohammad 외 2024(자기 소비 모델), Dohmatob 외 2024·2025(회귀에서의 붕괴, 강한 붕괴, 스케일링 법칙 변화) | 필터 없는 반복의 기준선. 이 논문은 같은 1차원·선형 설정에서 필터를 더함 |
| 붕괴 완화: 데이터 누적 | Gerstgrasser 외 2024, Dey & Donoho 2024(π²/6 경로), Xu 외 2025, Kazdan 외 2025, Barzilai & Shamir 2025 | 합성 표본을 늘리거나 실데이터를 쌓아 오차를 유계로 만듦. 이 논문의 필터 없는 경우 T = 항등(4절)에 해당하고 수축이 없음 |
| 붕괴 완화: 실데이터 혼합 | Bertrand 외 2024, Fu 외 2024·2025, He 외 2025(황금비 가중), Garg 외 2025 | 이 논문은 실데이터를 다시 쓰지 않는 discard 방식 |
| 붕괴 완화: 알고리즘 개입 | Zhu 외 2025(토큰 재표본) | 같은 선형 회귀 설정 |
| 필터 있는 합성 | Amin 외 2025(약한 데이터의 힘, 완벽한 검증기 가정), Feng 외 2025(Beyond model collapse: scaling up with synthesized data requires verification, 이진 라벨 잡음), Ferbach 외 2024·Wei & Zhang(선호 큐레이션이 최대 보상 수준집합으로 수렴) | 가장 가까운 이론. 이 논문은 검증기의 편향과 선택도를 연속적으로 다룸. 이 저장소에는 해당 문헌 분석이 없음 |
| 경험적 필터링 | STaR(Zelikman 2022), 검증 기반 합성(He 2023, Tian 2023, Haluptzok 2023), LLM 판정자 | 이론이 설명하려는 현상 |
| 정의 논의 | Schaeffer 외 2025(Model collapse does not mean what you think) | 논문 각주 3이 정의 합의가 없다고 인용. 이 논문은 붕괴를 lim sup MSE(θ̂ᵏ) > MSE(θ̂⁰)로 정의(4절) |

초록만 확인한 문헌은 Amin 외 2025(arXiv:2502.08924), Feng 외 2025, Ferbach 외 2024, Wei & Zhang입니다.

## 구성 요소별 출처

| 구성 | 출처 | 비고 |
|---|---|---|
| 절단 정규분포 모멘트 m1, m2, m3 | 표준 결과(식 9–12) | 우리가 식 12를 구적으로 검산(`03` §1) |
| 수축 사상 + 확률 근사(supermartingale) | 확률적 근사 이론 | 정리 A.2. T'(x) = v(x)라는 항등식이 핵심 |
| 직교 블록 설계 | Dohmatob 외, Gerstgrasser 외 등 선형 회귀 붕괴 문헌의 대각화 관례 | 식 2 |
| 생성-검증-재학습 | STaR, 거부 표본 미세조정(rejection sampling) 계열 | 그림 2 |

## 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `curse_of_recursion/` | 필터 없는 반복의 붕괴 이론. 이 논문의 비필터 기준선은 직전 추정량으로만 합성하는 랜덤워크(`03` §6)이고 그쪽의 1차원 가우시안 재귀와 같은 설정 |
| `training_verifiers/` | 검증기를 "생성기와 분리된 학습 대상"으로 쓰는 고전(best-of-N). 이 논문의 검증기는 학습되지 않고 중심 θ_c를 가진 필터라서 질문이 다름: 거기는 검증기 점수로 후보를 고르는 효과, 여기는 반복에서 고정점 |
| `verification_trap/` | 검증기가 생성기와 같은 거짓 전제를 받으면 선택이 실패. 이 논문의 이론은 검증기가 독립 정보를 가진다고(θ_c가 θ*에 가깝다고) 가정하므로, 검증기가 생성기와 오차를 공유하면 가정이 깨지는 사례로 이어짐 |
| `semantic_self_verification/` | 자기 검증의 계산 복잡도 하한(이론). 이 논문은 검증이 공짜라고 가정(판정 비용을 세지 않음) |
| `data_filtering_bitter/` | 계산이 충분하면 필터 없는 쪽이 낫다는 논문. 이 논문은 필터가 장기 고정점을 바꾸므로(θ_c로 수렴) 외부 정보가 있을 때만 필터가 이긴다는 점에서 이어지지만, 설정(사전학습 데이터 풀 대 합성 재학습)이 다름 |

## 자료 표

| 항목 | 값 |
|---|---|
| arXiv | 2510.16657, v1 2025-10-18, v2 2026-03-05, v3 2026-07-16, stat.ML(cs.LG 교차), 29쪽 |
| 라이선스 | CC BY 4.0(abs 페이지, 2026-12-28 확인). PDF에 © 고지 없음 |
| 학회 | ICLR 2026 포스터(`iclr.cc/static/virtual/data/iclr-2026-orals-posters.json`, 2026-12-28) |
| 공식 코드 | `github.com/liuqiyuanhhh/Verified-Synthetic-Data`(`gh api`, 2026-12-28): 라이선스 파일 없음, 별 1, 마지막 push 2026-07-13, `main` 커밋 847c90e, 파일은 MNIST(스크립트 4, src 5)와 XSUM(2), `requirements.txt`뿐 |
| 코드가 없는 것 | 선형 회귀 모의(그림 3, 7, 8) |
| 데이터 | MNIST(공개), XSUM(공개), SmolLM2-135M(Allal 외 2025) |
| 저자 | Bingji Yi(독립 연구자, UChicago 방문), Qiyuan Liu, Yuwei Cheng(UChicago 통계), Haifeng Xu(UChicago CS). 지원: AI2050 Schmidt Sciences, ARO |
