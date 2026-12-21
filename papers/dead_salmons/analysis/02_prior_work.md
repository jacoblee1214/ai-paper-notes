# 02. 선행 연구와 계보: The Dead Salmons of AI Interpretability

이 문서의 선행 목록은 (a) 논문이 인용한 것과 (b) 우리가 내려받아 본문을 확인한 것(arXiv API와 PDF, 2026-12-21)에 한정합니다. **이후 문헌(2026-11 이후)의 확인·반박은 조사하지 않았습니다**(웹 검색 0회). 판정은 `04`에 있습니다.

## 1. 계보

```
Bennett 외 2009 (죽은 연어 fMRI, 다중 비교 보정 누락)
  └─ 신경과학의 재현성 개혁: Vul 2009, Button 2013, Eklund 2016, Botvinik-Nezer 2020 (논문 §1이 인용, 우리는 확인 안 함)

무작위 네트워크·널로 해석 방법을 점검하는 계열
  ├─ Conneau 외 2018: "Untrained" 인코더(무작위 가중치, 사전학습 단어 임베딩 위)가 탐측 과제에서 높은 점수 (§3.2, 표 2)
  ├─ Adebayo 외 2018 (Sanity Checks): 모델 모수 무작위화·자료 무작위화 검정을 제안. 통계적 무작위화 검정에서 유래한다고 명시 (§1, §3)
  ├─ Hewitt·Manning 2019: PROJ0 = 무작위 BiLSTM 위 ELMo0 임베딩, "surprisingly strong baseline" (§3)
  ├─ Hewitt·Liang 2019 (control tasks): 단어 유형에 무작위 출력을 붙인 통제 과제로 프로브의 선택도 측정 (arXiv:1909.03368, 이 논문은 인용하지 않음)
  ├─ Ravichander 외 2021: 탐측 정확도는 과제 관련성을 함의하지 않음 (인코딩 대 사용)
  ├─ Heap 외 2025 (arXiv:2501.17727): 무작위 변환기의 SAE도 자동 해석 점수·재구성 지표가 비슷. v2에서 제목이 "Automated Interpretability Metrics Do Not Distinguish Trained and Random Transformers"로 바뀜
  ├─ Méloux 외 2025 (ICLR, arXiv:2502.20914): 같은 행동에 양립 불가한 회로·해석이 여럿 (논문의 저자 본인 연구)
  ├─ Sutter 외 2025 (arXiv:2507.08802): 임의로 강력한 정렬 지도를 허용하면 무작위 초기화 모델도 IOI에서 100% 교환 개입 정확도 (초록)
  └─ **이 논문**: 위를 "dead salmon"으로 묶고 통계·인과 추론 틀 (μ, E, D)과 몬테카를로 널 검정(식 2)을 제안

통계 틀로 해석 가능성을 다루는 이웃
  ├─ Shi 외 2024 (arXiv:2410.13032): 회로 가설의 가설 검정 묶음 (보존·국소화·최소성). 논문이 "가장 가까운 구현"으로 인용
  ├─ Bordt 외 2025 (ICML 포지션, arXiv:2402.02870 "Rethinking Explainable Machine Learning as Applied Statistics"): 설명을 함수의 기술 통계로 보자. 논문 §6에서 "인과 없는 응용 통계"로 구별
  ├─ Méloux 외 2025 (arXiv:2510.00845): 회로 발견을 통계 추정 문제로 보고 분산 분석 (저자 본인 연구)
  └─ 같은 연구 그룹의 후속: Aswal 외 2026 (arXiv:2606.12689, 잠재 추론 모델의 관찰 패턴 대 설명), 논문이 인용
```

## 2. 논문이 새로 한 것과 하지 않은 것 (우리 판단)

- **새롭다고 볼 수 있는 것:** (i) 흩어진 무작위 네트워크 관찰을 하나의 어휘("dead salmon")와 F1–F4 분류로 묶음, (ii) 해석 방법을 (μ, E, D)로 통일해 식별성을 물음, (iii) 식 (2)를 어떤 해석 방법에도 붙일 수 있는 널 검정 틀로 제시, (iv) 부록 B의 닫힌 두 경로 예시.
- **새롭지 않은 것:** "무작위로 초기화한 같은 구조를 널로 쓴다"는 생각 자체. Adebayo 외(2018)가 **통계적 무작위화 검정**이라고 부르며 모수 무작위화와 라벨 무작위화 두 검정으로 이미 제안했고(§1 "Our methodology derives from the idea of a statistical randomization test"), Hewitt·Liang(2019)의 통제 과제는 프로브에 대한 라벨 무작위화 널입니다. 논문 §4는 이 생각을 프로빙 논문들(Conneau, Hewitt·Manning, Ravichander)이 "foreshadowed"했다고 쓰고 Shi 외를 "가장 가까운 구현"으로 두지만, **Adebayo 외를 계보의 출발점으로 두지 않고(속성 귀속의 실패 사례로만 인용) Hewitt·Liang을 인용하지 않습니다.** 인용할 때 "널 대비 검정 제안"의 최초 주장으로 쓰면 안 됩니다(`04` C13).
- **같은 그룹의 선행:** 인용한 dead salmon 사례 5개 중 둘(Méloux 외 2025 ICLR)과 보조 근거 둘(Méloux 외 2025 분산 분석, Aswal 외 2026)이 저자 본인의 연구입니다. 이 사실이 판정을 바꾸지는 않지만 독립 재현이 아닙니다.

## 3. 구성 요소별 출처

| 요소 | 출처 | 비고 |
|---|---|---|
| 몬테카를로 p값 (1 + Σ)/(B + 1) | North 외 2002, Phipson·Smyth 2010 | 통계 표준. 우리는 순위 전수 계산으로 크기를 확인(`03` §1) |
| 구조적 인과 모형으로서의 네트워크 | Olah 외 2018, Geiger 외 2022·2025, Beckers·Halpern 2019 | 기계론적 해석 가능성의 표준 가정 |
| 식별성 | Casella·Berger, Locatello 외 2019, Khemakhem 외 2020, Shpitser·Pearl 2008 | 논문 자신이 "현재는 개념적 유추일 뿐"이라고 씀(§3) |
| 과소 지정 | D'Amour 외 2022, Teney 외 2022 | 프로브·SAE 쪽 |
| 과결정 | Schaffer 2003, McGrath 외 2023(Hydra effect) | 인과 방법 쪽 |
| 재현성 개혁(사전 등록, 등록 보고) | Munafò 외 2017, Korbmacher 외 2023 | 이 저장소의 `preregistering_nlp/`와 같은 논거 |

## 4. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `sparse_autoencoders/` (arXiv:2309.08600) | 이 논문 §2가 말하는 SAE 쪽 비판의 대상. **그 폴더의 `03` §7.1이 이미 우리 측정으로 같은 현상을 봤습니다**: 무작위 초기화 모델의 SAE 대용 지표가 0.48로 학습 모델 0.52와 구별되지 않음(시드 1개). 정리: 자동 해석 점수나 대용 점수만으로는 "학습된 계산"을 가리지 못한다는 점에서 일치 |
| `toy_superposition/` | 설명의 정답을 아는 장난감. 이 논문의 식별성 논의에서 "정답이 있는 시스템에서 해석 방법을 시험하라"는 대조군 역할(논문은 이 점을 직접 주장하지 않음, 우리 해석) |
| `rome/` | 인과 추적(활성 패칭)의 원류. 이 논문 §2·부록 C는 "매개 추정량은 식별되지만 '이 성분이 메커니즘의 자리'라는 주장은 과결정 때문에 식별되지 않는다"고 구별. ROME의 서지가 논문 참고문헌에서 NeurIPS 36권으로 적혔으나 NeurIPS 2022는 35권(작은 서지 오류, 제가 아는 범위의 확인) |
| `induction_heads/` | 통제 개입의 좋은 사례: 같은 수의 무작위 head를 끈 대조가 `03` §7에 있습니다. 이 논문의 "계산적 널" 요구가 이미 충족된 예 |
| `preregistering_nlp/` | 같은 입장 논문 계열. 사전 등록을 NLP 일반에 제안했고 이 논문은 해석 가능성에 같은 개혁(메타 분석·사전 등록)을 §7.2에서 제안 |
| `neural_chameleons/` | 활성 프로브가 감시기로 쓰일 때의 반례. 이 논문의 "프로브 정확도는 계산 증거가 아님(F4)"과 다른 층위(적대적 회피)이나 "프로브 신호를 오라클로 믿지 말라"는 결론이 겹침 |
| `eval_error_bars/`, `construct_validity/` | 평가 지표의 통계(표준오차)와 구성 타당도. 이 논문의 F1(추정 오차)과 F4(추정 대상과 주장 불일치)에 대응하는 벤치마크 쪽 문헌 |
| `judge_reporting/`, `judge_irt/`, `ppi_evaluation/` | 측정 도구(판정자)를 통계 추정량으로 다루는 같은 정신. 우리가 쓰는 "상수 바닥" 점검이 판정자 쪽의 dead salmon 점검 |
| `trace_reward_hacking/`, `cot_faithfulness/`, `unfaithful_cot_explanations/` | 자연어 설명의 불충실(이 논문 §2 마지막 문단)에 대응. 이 논문은 자연어 설명에 널을 어떻게 적용하는지 구체화하지 않음 |

## 5. 자료 표

공식 코드·프로젝트 페이지·데이터는 없습니다(arXiv 초록 페이지와 본문 확인). OpenReview 포럼은 `openreview.net/forum?id=w0wOa4UDHv`(NeurIPS 공식 목록의 paper_url)이고 이번 분석에서 열지 않았습니다.

| 항목 | 값 |
|---|---|
| arXiv | 2512.18792 v2 (2026-11-23), cs.AI, 라이선스 CC BY 4.0 |
| NeurIPS 목록 | 제목·저자 4명 일치, Accept (Oral), Position Paper Track(sourceurl), 구두 세션 Paris Oral Session 1(2026-12-09) |
| 공식 코드 | 없음 |
