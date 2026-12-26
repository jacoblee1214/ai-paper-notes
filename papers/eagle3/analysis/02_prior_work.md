# 02. 선행 연구, 계보, 관련 분석 (EAGLE-3, arXiv:2503.01840)

## 1. 계보

```
Blockwise decoding(2018) → Speculative sampling(Leviathan 2023, Chen 2023)
   → 초안 모델 대신 목표 모델의 특징을 재사용: Medusa(헤드), Hydra, EAGLE(특징 수준 자기회귀, ICML 2024)
   → EAGLE-2(문맥 의존 동적 트리, EMNLP 2024)
   → HASS(훈련 중 다단계 모사, 2024-08), FR-Spec(주파수 순위 초안 어휘, 2025-02)
   → EAGLE-3(특징 손실 제거 + 학습 중 테스트 + 다층 융합, 2025-03, NeurIPS 2025)
   → 이후: SpecForge(훈련 틀, 2026-03), P-EAGLE(병렬 초안, 2026-02), SpecVocab, ConFu, FastEagle 등
```

- 논문 §2.2는 "EAGLE이 DeepSeek-V3의 multi-token prediction 사전학습에 영감을 줬고, 이것이 다시 EAGLE-3의 새 구조에 영감을 줬다"고 적습니다. 이 순환 영향은 저자 서술이고 우리는 검증하지 못했습니다.
- 이 저장소의 정리: `../speculative_decoding/`(Leviathan 외, 분포 보존의 증명과 α, γ, c 식)이 이 계보의 뿌리이고, `../specdec_illusion/`은 EAGLE-3를 포함한 변형을 vLLM에서 배치 1–128로 잰 측정 논문입니다. EAGLE-3의 성능 주장은 이 둘 사이에서 읽어야 합니다(`03` §8).

## 2. 구성 요소별 출처

| 구성 요소 | 새로움 | 출처와 근거 |
|---|---|---|
| 초안 = 디코더 층 1개 + 임베딩 연결 입력 | 아님 | EAGLE(Li 2024c). EAGLE-3 코드에서 어텐션 q/k/v의 입력이 `2·hidden`(임베딩과 은닉 연결) |
| 문맥 의존 동적 초안 트리, 재순위 | 아님 | EAGLE-2(arXiv:2406.16858). §2.2, 부록 A |
| 학습 중 자기 출력을 입력으로 쓰는 다단계 학습 | **HASS와 동시기·유사** | HASS(arXiv:2408.15766)는 "훈련과 디코딩의 문맥 불일치"를 같은 방향으로 다룸(초록). EAGLE-3은 §3.2 끝에서 차이를 서술(특징 손실 유지 여부, 입력 제약). 가까운 일반 아이디어는 scheduled sampling·노출 편향 완화(우리 유추, 논문은 인용하지 않음) |
| 특징 예측 손실 `l_fea` 제거 | 새로움(저자 주장) | 그림 3, 4. 제거의 순수 효과는 표 2의 "+ remove fea con"이지만 데이터 규모가 불명확(`03` §5.4) |
| 저·중·고층 특징을 연결해 FC로 융합 | 새로움(저자 주장) | 어느 층인지 논문에 없고 코드는 층 2, L/2, L−3(`04` D4). 선행 다층 융합 연구는 논문이 인용하지 않음 |
| 초안 어휘 축소(Llama 3 계열 128,256 → 32,000, 빈도 순) | 논문에 없음 | 코드(`04` D1). 같은 취지의 선행: FR-Spec(arXiv:2502.14856, 초록: 단일 층 초안은 Llama-3-8B 같은 대형 어휘 LLM에서 효율 이득이 줄어든다). 논문은 인용하지 않음 |
| 데이터 규모 스케일링 | 관찰 | 그림 1. 점 4개(`03` §4) |
| 학습 데이터를 목표 모델이 다시 생성 | 아님 | Medusa 계열의 자기 증류 관행. §4 Implementation |

## 3. 가까운 대안

| 방법 | 무엇이 다른가 | 이 논문과의 비교 |
|---|---|---|
| **HASS** | 훈련 중 다단계 모사, 특징 손실 유지 | 그림 2에서만(L31 8B MT-bench 3.6배 대 EAGLE-3 4.4배, EAGLE-2 3.2배). 표 1에는 없음(`03` §2.5) |
| **Medusa, Hydra** | 목표 모델 위의 다중 디코딩 헤드 | 표 1(V13B, T=0): Medusa 2.12배, Hydra 2.80배. T=1은 완화된 수락이라 제외 |
| **FR-Spec** | 초안 LM head의 어휘를 빈도로 줄임 | 비교 없음. EAGLE-3의 32K 어휘와 같은 계열이지만 논문은 어휘 축소 자체를 서술하지 않음 |
| **레이어 스킵·조기 종료**(Layer Skip, Kangaroo, Draft & Verify) | 목표 모델 일부를 초안으로 | 관련 연구에서만 언급(§5) |
| **Lookahead, PLD(n-gram)** | 초안 모델 없음 | 표 1(V13B): 1.62배, 1.74배 |
| **MTP(DeepSeek-V3)** | 사전학습 단계에서 다음 여러 토큰 예측 | §2.2에서 영감 관계만 언급 |

## 4. 이후 문헌(초록 수준으로만 읽음, 본문은 읽지 않음)

| 논문 | 관계 | 초록이 말하는 것 |
|---|---|---|
| SpecForge (arXiv:2603.18567) | EAGLE-3 훈련을 프레임워크로 구현 | EAGLE-3 훈련 최대 9.9배 가속, SpecBundle 공개, "훈련 레시피의 체계적 연구", SGLang에서 최대 4.48배 |
| P-EAGLE (arXiv:2602.01469) | 병렬 초안 | vLLM에서 자기회귀 EAGLE-3 대비 1.10–1.36배 |
| SpecVocab (arXiv:2602.13836) | 어휘 축소 대안 | 축소 어휘는 목표 토큰이 어휘 밖이면 효과가 떨어진다고 서술, EAGLE-3 대비 처리량 최대 +8.1% |
| FastEagle (arXiv:2509.20416) | 비자기회귀 초안 | 같은 5과제와 같은 계열 모델(Vicuna-13B, LLaMA-Instruct 3.x, DeepSeek-R1-Distill-LLaMA)에서 EAGLE-3보다 빠르다고 주장 |
| Hidden State Mixing (arXiv:2611.34092) | TTT의 대안 | TTT가 추가 메모리와 특수 마스크를 요구하며 4단계 Qwen3-8B 비교에서 HSM이 피크 학습 메모리 48% 낮다고 주장 |
| ConFu (arXiv:2603.08899) | 오류 누적 | EAGLE 계열의 초안이 오류 누적으로 표류한다고 서술 |
| NarrowSpec (arXiv:2611.23835) | 초안 폭 | 초안 은닉 폭을 1/2–1/4로 줄여도 수락이 대체로 유지(EAGLE-3 포함), SGLang bs=1에서 1.06–1.44배 |

- 위 표는 arXiv API의 초록으로 만들었고 본문 수치는 확인하지 않았습니다. 인용할 때는 본문을 읽어야 합니다.
- **같은 이름 주의:** 이 저장소의 `../eagle2/`는 NVIDIA의 시각-언어 모델 Eagle 2(arXiv:2501.14818)이며 이 논문의 EAGLE-2(동적 트리 투기적 디코딩)와 무관합니다.

## 5. 이 저장소·이웃 저장소의 관련 분석

| 폴더 | 읽을 점 |
|---|---|
| `../speculative_decoding/` | 분포 보존 증명, α = 1 − TV, 식 (1), 병렬 검증 비용 가정. EAGLE-3의 "strict speculative sampling"이 무엇인지는 `04` D7 |
| `../specdec_illusion/` | vLLM H100, EAGLE-3 배치 1–128 평균 1.80 → 1.22배, 70B EAGLE bs=128 1.006–1.063배. EAGLE-3 논문의 배치 결과(표 3, 5)와 비교(`03` §8) |
| `../twentytwo_tts_latency/` | 지연 주장의 정의(어느 시점부터 어느 시점까지)를 따지는 같은 방식. 이 논문은 "latency speedup"과 "throughput" 용어를 섞어 쓰므로 비교 참고 |
| `../llm_nondeterminism/` | "손실 없음"이 비트 동일이 아님. fp16 배치·트리 검증에서 출력이 갈릴 수 있다는 단서(`04` C3) |
| `../flashattention/`, `../pagedattention/` | 서빙 프레임워크의 기준선이 얼마나 최적화됐는지 읽을 때 참고 |

## 6. GitHub·자료

| 항목 | 내용 |
|---|---|
| 공식 코드 | `SafeAILab/EAGLE`(EAGLE-1, 2, 3 구현을 한 저장소에) |
| 라이선스 | LICENSE는 Apache 2.0 고지의 13줄 머리말(전문 없음, GitHub 판별 NOASSERTION), README 배지는 Apache-2.0 |
| 별 / 포크 / 열린 이슈 | 2,598 / 300 / 105 (2026-12-26, `gh api`) |
| 마지막 push | 2026-02-20, 커밋 `cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b` |
| 받은 범위 | 얕은 sparse clone 1.6 MB(코드 `eagle/` 일부와 평가 문항 파일 5개). GIF·데모 이미지(최대 20 MB)와 모델 가중치는 받지 않음 |
| 공식 EAGLE-3 가중치 | README 표에 `yuhuili/EAGLE3-LLaMA3.1-Instruct-8B` 등. 비공식 가중치는 "Official: No"로 표시하고 "공식 가중치만 비교하라"고 적음 |
| 훈련 권장 | README 2025-07-23: 상자 밖 훈련은 SpecForge를 권장(sgl-project/SpecForge, 별 1,342) |
| 평가 문항 | `eagle/data/{mt_bench, humaneval, gsm8k, alpaca, sum}/question.jsonl` 각 80개(sum 79개) |
