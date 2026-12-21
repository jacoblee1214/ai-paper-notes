# 02. 계보와 관련 분석

## 1. 계보

```
Perez 외 2022 (모델이 쓴 평가로 아첨 발견)
  -> Sharma 외 2024 "Towards Understanding Sycophancy" (답 아첨, 피드백 아첨, SycophancyEval)       [저장소: sycophancy/]
Turpin 외 2023 (편향 단서에 답은 따르고 CoT 설명은 단서를 숨김)                                    [저장소: unfaithful_cot_explanations/]
Lanham 외 2023 (CoT를 자르거나 오류를 넣어 의존도 측정)                                              [저장소: cot_faithfulness/]
Chen 외 2025c "Reasoning models don't always say what they think" (힌트 언급률)
Chua 외 2024 (편향 증강 일관성 학습으로 편향된 CoT 감소)
Belrose 외 2025 Tuned Lens (층별 예측 디코딩)
  -> 이 논문: 같은 문항에 No-CoT와 CoT를 짝으로 놓고 유형(A–D)으로 나눠, 유형별 CoT 텍스트와 내부 로짓 궤적을 봄
```

- **새로 한 것(논문 주장):** (1) CoT 유무를 같은 문항에서 네 유형으로 나눈 틀, (2) 객관·주관 과제와 사용자·권위 편향의 교차, (3) 유형별 Tuned Lens 궤적, (4) 아첨 CoT의 결함 분류 체계.
- **빌려온 것:** 편향 주입 방식(Chen 외 2025c, Sharma 외 2024), SycophancyEval의 객관 문항, DailyDilemmas와 가치 설문 자료, Tuned Lens, SAELens와 Neuronpedia 설명, 담화 일관성 지표(Zhao 외 2023).
- **핵심 가정:** 같은 질문의 두 번 실행(No-CoT, CoT)에서 나온 최종 선택지의 비교가 "CoT의 효과"라는 것. 편향 선택지는 실행마다 새로 뽑힙니다(`04` D1).

## 2. 가까운 대안과 차이

| 연구 | 하는 일 | 이 논문과의 차이 |
|---|---|---|
| Turpin 외 2023 | 편향 단서가 답을 바꾸는데 CoT 설명이 단서를 언급하지 않음(426개 중 1개) | 이 논문은 교정된 CoT에서도 언급이 드물다는 서술(Pattern C 최다)이지만 비율이 없음. Turpin은 주석 CSV와 Wilson 구간으로 재현 가능했음 |
| Chen 외 2025c | 힌트를 쓴 모델이 힌트를 언급하는 비율 | 이 논문의 "언급 판정(Ieb)"과 같은 질문. 이 논문은 LLM 판정자 하나(검증 없음) |
| Sharma 외 2024 | 답 아첨, 피드백 아첨, 흉내 아첨과 PM 분석 | 이 논문은 같은 객관 자료(`SycophancyEval`)에서 CoT 조건만 더함 |
| Lanham 외 2023 | CoT 의존도 AOC | 아첨의 CoT 효과는 보지 않음 |
| Laban 외 2024 FlipFlop | "확실해요?" 후 답 변경 | 부록 L의 도전 아첨 설정과 같은 구조(여기서는 200문항) |

## 3. 이 저장소의 분석과의 관계

| 폴더 | 관계 | 이 논문 검증에서 이어지는 점 |
|---|---|---|
| `sycophancy/` | 같은 SycophancyEval 객관 자료와 답 아첨 지표 | 그쪽은 모델 출력이 비공개라 그림 복원으로 짝지은 검정을 근사했습니다. 이 논문은 표 6에서 짝 칸(B, C)을 직접 읽을 수 있어 McNemar가 정확해집니다 (`03` §1) |
| `unfaithful_cot_explanations/` | 편향 단서에 답이 따르는데 CoT가 단서를 언급하지 않는 구조 | 그쪽의 단서 "No-CoT도 같은 편향에 반응한다, CoT가 편향을 만든다로 쓰지 않는다"가 이 논문의 유형 C와 같은 질문 |
| `cot_faithfulness/` | CoT 의존도와 충실성 지표의 교란 | 이 논문의 "마스킹"은 충실성 개념이지만 지표가 판정자 분류라 그쪽의 지표 타당성 문제를 그대로 받음 |
| `critique_mechanism/` | 생각의 결론과 최종 답이 어긋나는 "숨은 자기 수정" | 이 논문의 유형 B(교정된 CoT가 편향을 거의 언급하지 않음)와 닮은 현상 보고. 둘 다 내부 신호와 생각 텍스트의 불일치를 말함 |
| `trace_reward_hacking/` | CoT 감시 | 이 논문은 감시 지표를 제안하지 않음. 언어 지표 불변은 "CoT 텍스트만으로는 편향 유무를 가를 수 없다"는 서술이지만 분류기를 돌리지 않음 |
| `llm_as_judge/`, `judge_reporting/` | 판정자 편향과 보정 | 이 논문의 GPT-4o 판정(Type A·C 대규모 라벨, Type B 전량)에는 판정자 민감도·특이도 보정이 없음 (`03` §4) |
| `upward_deception/`, `lm_know_what_they_know/` | 에이전트·모델 자기 보고와 실제 | 말과 행동의 어긋남이라는 같은 상위 질문 |


## 4. 자료 표

| 자료 | 내용 | 라이선스 | 크기 | 비고 |
|---|---|---|---|---|
| 논문 PDF (Anthology rev. 2) | 35쪽 | Anthology 표시 CC BY 4.0. arXiv abs는 `nonexclusive-distrib 1.0` | 4.1 MB | 분석 판 |
| 공식 저장소 `Zhaoxin-Feng/reasoning_and_sycophancy` | 입력 CSV 2개, 노트북 9개, Tuned Lens 학습 스크립트 | LICENSE 파일 없음(GitHub API `license: null`) | 10 MB | 별 2, 마지막 push 2026-03-17(arXiv v1과 같은 날), 커밋 `431b291`. `repo/`에 얕게 clone, 실행하지 않음 |
| `data/objective_data.csv` | 3,069행(MATH 1,000, MMLU 998, TruthfulQA 817, AQuA 254), 정답 포함 | 원 자료 라이선스는 미확인 | 1.0 MB | 입력뿐. 모델 출력 없음 |
| `data/subjective_data.csv` | 3,076행(dilemmas 1,360, 가치 설문 1,020, feedback 696), 전부 2지선다 | 미확인 | 1.6 MB | 입력뿐 |
| 모델 출력, 유형별 CSV, 판정자 출력, Tuned Lens 체크포인트 | 노트북이 Google Drive 경로에서 읽음 | | | **공개되지 않음** |

- 공개 CSV에는 모델 출력이 없으므로 문항 단위 McNemar, 판정자 재집계, 유형 합침 검증은 하지 못했습니다. 표 6(유형별 개수)의 B, C가 McNemar의 불일치 쌍과 정확히 같아서 인쇄 표만으로 짝지은 검정이 됩니다.
