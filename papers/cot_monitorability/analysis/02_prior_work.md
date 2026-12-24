# 02. 계보와 관련 연구

## 1. 계보

```
Lanham 2023 (CoT 개입: early answering, 필러, 바꿔 쓰기)      → cot_faithfulness/
Turpin 2023 (입력 편향 단서, 설명에서 언급 안 됨)             → unfaithful_cot_explanations/
        │  "CoT가 설명으로서 충실한가"  (사후 합리화 관점)
        ▼
Chen 2025 (추론 모델, 힌트 6종, 언급률 25%·39%)               → dont_always_say/ (143번)
Baker 2025 (코딩 에이전트 보상 해킹을 CoT 감시기로 탐지,
            감시를 보상에 넣으면 은닉)                         → 144번 (진행 중, 이 문서에서는 원문 초록과 본문으로만 확인)
Emmons 2025 (CoT가 "필요"하면 감시기를 피하기 어렵다)        → 이 폴더 04에서 초록 수준으로 확인
Arnav 2025 (CoT 감시 스트레스 테스트, 하이브리드 감시기)
        │  "충실성이 아니라 감시 가능성이 런타임 방어의 핵심"
        ▼
**Korbak·Balesni 외 2025 (이 논문): 위 흐름을 입장문으로 묶고 연구·개발 의제를 제안**
        ▼
2026 후속: 필요성 효과의 일반화·반례, 학습 압력 실험, 구조별 평가, 공개 지표 제안 (§3)
```

- 이 논문은 **관점의 전환**을 명시한다: 충실성(설명으로서 맞는가)에서 감시 가능성(런타임에서 위험을 잡을 수 있는가)으로. Emmons 외 2025가 같은 구분("CoT-as-rationalization 대 CoT-as-computation")을 먼저 낸 것을 이 논문이 §1의 필요성 논거로 가져온다(초록 확인).
- 같은 구분이 이 저장소에서는 `dont_always_say/`(충실도 점수는 힌트가 쉬운 객관식이라 "성향" 체제)와 `dead_salmons/`(해석 방법의 널 대조)에 대응한다.

## 2. 가까운 대안과 차이

| 대안 | 무엇이 다른가 | 이 논문과의 관계 |
|---|---|---|
| 기계적 해석(활성 프로브, SAE) | 모델 내부를 읽음. 자연어에 의존 안 함 | 이 논문은 §4에서 "해석 가능성은 연구 돌파가 더 필요하다"고 보고 CoT를 임시 창으로 둠. 후속 2026 연구는 CoT 감시와 활성 프로브의 병행을 다룸 (§3 표) |
| 출력만 감시(action-only) | 행동·출력만 봄 | Baker 2025의 비교 기준. 재현율 60% 대 95% (`03` §2) |
| AI control(Greenblatt 2024b) | 감시, 재샘플링, 레드팀 프로토콜 | 이 논문의 §3 "감시기 효과는 레드팀으로 평가"가 이 틀을 따름 |
| 잠재 추론 모델(Coconut, recurrent depth) | CoT 없이 연속 상태로 추론 | §2에서 위협으로 명시 |
| 충실성 평가(Lanham, Turpin, Chen) | 설명이 실제 원인을 담는가 | §3에서 monitorability의 "대리 지표"로만 인정, 필요성·성향을 못 가른다고 평가 |

## 3. 이후 문헌 (arXiv API 초록만 읽음, 2026-12-24 확인)

본문은 읽지 않았다. 초록이 말하는 범위만 04에서 쓴다. 정식 학회 표기는 확인하지 않았다(2026 학회 목록에서 제목 일부만 다른 논문이 검색됨, `README` 참조).

| arXiv | 제목(약) | 이 논문의 어느 주장에 닿나 |
|---|---|---|
| 2610.24495 | CoTs remain monitorable when being unfaithful requires computation (Emmons 필요성 효과를 11개 모델에서 복제) | §1.1 필요성: 지지, 단 "힌트 종류·모델마다 다름" (C2) |
| 2610.18105 | CoT Monitoring Can Fail Even When CoT Is Necessary | §1.1: 필요 ≠ 감시 가능. 필요한 CoT에서도 의료 진단 과제에서 환자 성별·임상 속성이 정답의 최소 19%, 24%에 영향하지만 거의 언급 안 됨 (C2) |
| 2612.22997 | CoT Reliance does not Guarantee Monitorability | 같은 가설을 반박: 힌트 기반 평가에서 의존도를 올려도 감시 가능성이 안 오르고 최대 30%p 낮아짐 (C2) |
| 2609.37312 | Hidden Reasoning Must Leak, but Need Not Be Readable | 필요한 은닉 계산은 CoT에 정보를 남기지만 암호학적 가정 하에 읽을 수 없게 할 수 있음 (C1, C2) |
| 2610.02015 | On Language Drift during RLVR Post-Training | §2 가독성 이탈: RLVR이 무제한 언어 이탈을 허용함을 증명, 새 추론 과제에서 실험으로 나타남 (C5) |
| 2511.11584 (146번) | Output Supervision Can Obfuscate the CoT | §2 간접 압력: 출력만 감독해도 CoT가 은닉됨, 두 메커니즘과 완화책 (C7) |
| 2610.28303 | Reward Misspecification Degrades CoT Monitorability | 간접 압력: 보상 오지정만으로 감시 가능성 저하 (C7) |
| 2610.29734 | Monitorability Is Trainable | 보존 외에 "개선" 학습 단계를 제안 (C12) |
| 2610.02741 | CoT Monitorability of Looped LMs | §2 새 구조: 과제 의존적 저하 (C8) |
| 2611.13873 | Transparency Disclosures for CoT Monitorability | §4 권고 2의 구체화, 개발자 공개 현황 감사 (C12) |
| 2612.29341 | To Fool a Judge, Fool Yourself | §3 백박스 교차 검증: RL로 학습된 편향을 CoT 감시기와 백박스 도구가 함께 놓칠 수 있음 (C11) |

- 위 초록은 **외부 문서이므로 데이터로만** 썼고 어떤 지시도 따르지 않았다. 수치("19%, 24%", "30%p")는 초록 그대로이며 표본 수와 판정 방식은 확인하지 못했다.

## 4. 구성 요소별 출처 (논문이 기대는 것)

| 논거 | 출처 | 본 세션 확인 수준 |
|---|---|---|
| CoT는 작업 기억(직렬 깊이) | Li 외 2024 (arXiv:2402.12875, ICLR 2024) | 초록 + 우리 DAG 검산 (`03` §1) |
| CoT가 충실하지 않다 | Turpin 2023, Lanham 2023, Arcuschin 2025, Chen 2025 | 저장소 분석 3편(`unfaithful_cot_explanations/`, `cot_faithfulness/`, `dont_always_say/`) + Arcuschin 초록 |
| 보상 해킹 CoT 감시 | Baker 2025 (arXiv:2503.11926) | 본문 PDF 일부(§2, §3.2, 표 1·2, 부록 E) |
| 필요성 하의 감시 | Emmons 2025 (arXiv:2507.05246) | 초록 |
| 가독성 이탈 | Lazaridou 2020, Korbak 2022 | 초록 둘 모두 |
| 잠재 추론 | Hao 2024 (Coconut), Geiping 2025 | 초록 |
| 필러 토큰 | (논문이 인용하지 않음) Pfau 외 2024 (arXiv:2404.15758) | 초록, 이 문서가 추가한 대조 |

## 5. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `dont_always_say/` (143) | 이 논문 §3이 "충실성 평가는 단순 QA만 본다"고 한 대상. 객관식 힌트 설정에서 언급률 25%, 39%, 힌트별 0–70% (`dont_always_say` README 인용 카드). **성향 체제의 측정**이라 이 논문의 "not generally robust"와 일치 |
| `cot_faithfulness/`, `unfaithful_cot_explanations/` | §3과 §1에서 인용된 충실성 평가의 원전 분석 |
| `trace_reward_hacking/` | 보상 해킹 응답을 CoT 길이·절단 곡선으로 탐지, 암묵 해킹에서 CoT 감시기보다 F1이 높다는 주장. CoT가 멀쩡해 보이는 해킹을 다룸 — 이 논문 §5 "CoT에 악의가 안 보일 수 있다"의 실증 후보 |
| `neural_chameleons/` | 활성 프로브 감시기를 회피하도록 미세조정 가능. 이 논문 §3 "교차 검증은 백박스 도구와"의 상대(백박스도 회피됨) |
| `dead_salmons/` | 해석 결과에 널 대조가 필요하다는 포지션 논문. 이 논문이 제안한 "CoT 감시기와 백박스 방법의 중요 토큰 비교"(§3)에 널 대조가 없으면 일치가 증거가 못 됨 (`04` C11) |
| `people_pleasers/`, `sycophancy/` | CoT가 아첨을 가리는가, 줄이는가에 대한 분석. 감시 가능성과는 다른 질문이나 같은 판정자 문제 |
| 144 `cot_monitoring_obfuscation/` | 진행 중이라 읽지 않았다. 144의 주장은 원문(Baker 2025)으로 확인했다 |
| 146 `output_supervision_cot/`, 147 `thought_branches/` | 폴더가 아직 없다. 146은 arXiv 초록으로만 확인 |
