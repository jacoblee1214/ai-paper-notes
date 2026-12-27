# 02. 계보와 관련 연구

## 계보: 이 논문이 서 있는 자리

| 갈래 | 대표 논문(이 논문 §2의 서술) | 이 논문이 한 일 |
|---|---|---|
| 적응형 학습률 | Adam(1412.6980), AdamW(1711.05101), Nesterov Adam | AdamW를 기준선으로 잡고 학습률·weight decay·warmup·β·ε·클리핑·배치를 모두 조정 |
| 분산 감소·부호 갱신 | Mars, Cautious, Lion, Adam-mini | 같은 조정 아래 AdamW와 비교, 대부분 1.0–1.2배 |
| 행렬 전처리 | Shampoo → Soap, Kron(PSGD), Muon, Scion | 이 논문의 결론에서 가장 빠른 갈래(1.3–1.4배, 큰 모델에서 1.1배) |
| 2차 근사 | Sophia | 부록 B.2: 작은 연산량에서 AdamW보다 나쁘고 크기·데이터가 커지면 약간 앞섬 |
| 재평가 방법론 | Schmidt et al. 2021, Kaddour et al. 2023(BERT·T5 규모), AlgoPerf(Kasimbeg et al. 2025) | LLM 사전학습, 현대 옵티마이저, 크기·데이터 비율 축으로 확장 |

가까운 대안이 아니라 **판정 기준을 바꾸는 논문**입니다. 이 논문 이전의 속도 향상 주장(Sophia 2배, Muon 2배, Mars 2배, Cautious 2배, Soap 1.4배, DION 3배 등)을 읽을 때, 기준선이 어떻게 조정됐는지를 먼저 보게 만듭니다. 부록 G가 주장별 원인을 나열합니다(아래 표의 오른쪽 열이 우리가 확인한 범위).

| 주장 | 이 논문의 설명(부록 G) | 우리가 확인한 것 |
|---|---|---|
| Sophia 2배 | 작은 학습률(< 6e-4)과 Levanter의 상관된 데이터 셔플링 | 설명은 코드 접근 없이 서술. 우리는 확인 못 함 |
| Mars 2배 | Sophia와 비슷한 기준선. Mars v1 논문이 AdamW 학습률 3e-3이 크게 개선함을 보고 | 이 논문 표에서 Mars는 NAdamW와 비슷(1.0–1.2배, `03` V8) |
| Soap 1.4배 | 실제는 300M·520M에서 1.2–1.3배 | 우리 재계산 1.2–1.3배(1x–8x, `03` V3), 일치 |
| Muon 2배 | Kimi의 AdamW 학습률이 낮음(8e-4–9e-4), MoE 비교는 학습률을 끝까지 줄이지 않은 모델 비교 | 79번 분석의 Moonlight 논문 원문에서 학습률 8.3e-4–9.5e-4 확인(표 2). 아래 절 참고 |
| Cautious·Block-wise LR Adam·FOCUS 2배 | Sophia와 비슷한 기준선 | 확인 못 함 |
| SWAN·DION 2–3배 | 1x Chinchilla 미만에서의 비교, DION은 통신 비용이 초점 | 확인 못 함 |
| SPlus 2배 | 일정한 학습률로 학습한 특이한 설정 | 확인 못 함 |

## 79번 "Muon is Scalable"(arXiv:2502.16982)과의 비교: 약 2배 대 1.1–1.4배

두 논문의 원문을 나란히 놓고 봤습니다. 아래 79번 쪽 수치는 **Moonlight 원문(arXiv:2502.16982 v1, §3.2, 표 2, 부록 B 표 9)** 에서 직접 읽은 것이고, 이 저장소의 Muon is Scalable 분석(`muon_scalable/`)의 검증 결과(`03` §5, §6)는 "79번 `03`"으로 인용합니다.

| 항목 | Muon is Scalable (79번) | 이 논문 (80번) |
|---|---|---|
| 주장 | Muon이 compute-optimal 설정에서 AdamW FLOPs의 약 52%로 같은 손실에 도달(약 2배) | 최대 1.4배, 1.2B에서 1.1배. 1x에서 520M 1.30배, 1.2B 1.18배(`03` V4) |
| 크기·토큰 | 비임베딩 399M–1.5B, 8.9B–38.9B 토큰(D/N ≈ 22–26, 대략 1.1–1.3x Chinchilla), 길이 8K | 130M–1.2B, 1x–8x(16x), 길이 4K |
| AdamW 기준선 | N–D·학습률·배치 격자 탐색 → 표 9의 거듭제곱 법칙. 학습률 9.5e-4(399M) → 8.3e-4(1.5B), 배치 96–256(8K 길이) | 좌표 하강 → 학습률 2e-3–8e-3(1.2B는 2e-3, 520M은 4e-3, 130M·300M은 8e-3), 배치 128–256(4K 길이) |
| Muon 설정 | 갱신 RMS를 0.2·√max(A,B)로 맞춰 **AdamW 하이퍼파라미터를 그대로 재사용**(조정 없음) | Jordan식 배율 max(1,√(rows/cols)) 사용, Muon 학습률과 AdamW 부분 학습률(η_Adam, 비율 0.2–0.3)을 **따로 조정**(`04` D5) |
| 지표 | 같은 손실에 필요한 학습 FLOPs 비. 0.519는 가장 큰 Muon 점을 AdamW 적합선의 외삽과 비교한 값(79번 `03` §5) | 같은 손실에 필요한 토큰 수 비. AdamW 적합선을 크기마다 따로 둠 |
| 시드·표본 | 점 5+5개, 크기당 한 번 실행 | 설정당 한 번 실행 |

**차이의 원인으로 가능한 것(근거가 있는 정도를 같이 적습니다).**

1. **AdamW 학습률(수치 근거 있음).** 79번 논문의 AdamW 학습률 8.3e-4–9.5e-4는 이 논문이 찾은 AdamW 최적값(2e-3–8e-3)의 약 1/2–1/10입니다. 이 논문의 그림 1 좌상은 GPT-3 레시피의 6e-4를 8e-3으로 바꾸는 것만으로 130M에서 2배가 생김을 보여 줍니다. 단, 두 설정은 길이·배치·데이터·모델 폭이 달라 학습률 값을 직접 비교할 수는 없고, "기준선 학습률이 낮으면 이 정도 배수가 만들어질 수 있다"는 정도의 근거입니다.
2. **Muon 설정(구조적 차이).** 79번은 AdamW 최적값 재사용(Muon 비조정), 80번은 Muon을 별도로 조정합니다. 이 차이는 80번 결과를 79번보다 Muon에 유리하게 만드는 방향인데도 80번의 배수가 더 작습니다. 따라서 Muon 쪽 조정 부족이 2배의 원인이라는 설명은 맞지 않고, 기준선 쪽 차이가 더 큰 쪽입니다.
3. **지표.** FLOPs 비(79번)와 토큰 비(80번)는 Muon 스텝 비용(79번 `03` §6: 순전파·역전파의 0.13–0.26%)이 작아 크게 다르지 않을 것으로 보입니다. 다만 79번의 0.519는 AdamW 점 범위 밖의 외삽이고, 점별 비는 0.41–0.51(79번 `03` §5)이라 지표 정의의 차이가 일부 기여할 수 있습니다.
4. **규모·데이터 비율.** 이 논문의 겹치는 구간(520M–1.2B, 1x)에서 Muon 속도 향상은 1.18–1.30배이므로 규모 차이가 2배를 설명하지는 못합니다. 데이터 비율은 79번이 약 1.1–1.3x Chinchilla라 이 논문의 1x와 가깝습니다.
5. **데이터·길이·배치·MoE 대 밀집.** 두 논문은 데이터 혼합, 길이 8K 대 4K, 배치 토큰 수가 다릅니다. 분해 실험이 어느 쪽에도 없어 각각의 기여는 모릅니다.

결론: 약 2배(79번)와 1.1–1.4배(80번)의 차이는 **기준선 조정**이 가장 큰 후보지만, 이 분석은 어느 쪽 설정도 다시 돌리지 않았으므로 원인을 정량으로 분해하지 못했습니다. 인용할 때는 "Muon 2배"를 단독으로 쓰지 않고 "AdamW를 compute-optimal 격자로 조정한 설정에서 약 2배(Liu et al. 2025), 조정 공정성을 높인 재평가에서 1.1–1.4배(Wen et al. 2026)"처럼 둘을 함께 적습니다.

## 이 저장소·이웃 저장소의 다른 분석과의 관계

- **Muon is Scalable 분석(79번, `muon_scalable/`)**: 위 비교. 같은 옵티마이저(Muon)의 상반된 주장입니다.

## reading_list의 관련 논문 (초록 수준)

| 논문 | arXiv | 발표 | 이 논문과의 관계(초록으로 확인) |
|---|---|---|---|
| Benchmarking Optimizers for Large Language Model Pretraining (Semenov, Pagliardini, Jaggi) | 2509.01440 | NeurIPS 2026 E&D 포스터 (reading_list 268번) | 같은 주제의 동시 연구. 초록: 크기·배치·학습 기간을 바꿔 표준화된 비교, 각 방법을 조정, 코드 공개. 이 논문 §2는 두 논문이 weight decay 필요·학습률 끝까지 감쇠·Mars 등 분산 감소의 이득에는 동의하지만 **행렬 기반 순위가 다르다**고 적음(그쪽은 AdEMAMix·Mars가 Muon보다 좋음). 원인으로 배치 크기(그쪽 130M 실험 0.02M–0.1M 토큰, 이쪽 ≥ 0.4M)와 학습률 조정 방식을 제시. 이 서술은 이쪽 저자의 해석입니다. 그 논문 본문은 [`optimizer_benchmark/`](../../optimizer_benchmark/analysis/03_analysis.md) 03 §5.1, §6에서 읽었고, 124M 16.8B 토큰에서 AdamW 대비 격차가 SOAP은 배치 16k −0.0066, 131k +0.0083, 262k +0.0040, D-Muon은 −0.0027, +0.0058, +0.0019(그림에서 읽은 값, 단일 실행)로 배치에 따라 부호가 바뀌고 131k에서 최대입니다. "행렬 기반 이득 차이의 원인 후보는 배치 토큰 수"이나 길이·데이터·기준선 조정도 다르므로 분해된 것은 아닙니다 |
| Deconstructing What Makes a Good Optimizer for Language Models | 2407.07972 | ICLR 2025 포스터 | 초록: SGD를 빼면 Adafactor·Adam·Lion·Sophia가 최적 성능·하이퍼파라미터 안정성에서 비슷하다. 이 논문 §2는 옵티마이저 비교 연구로 "Zhao et al. [2025]"를 따로 언급하고, 이 논문의 참고문헌에 2025년 Zhao 항목이 하나뿐이며 그 항목이 "Deconstructing what makes a good optimizer for language models"(R. Zhao, D. Morwani, D. Brandfonbrener, N. Vyas, S. Kakade, arXiv:2407.07972)라 이 논문과 같은 논문으로 확인함(Fantastic 본문 §2와 참고문헌 목록 대조). Zhao et al. [2025]에 대한 서술("손실 구조 이해가 초점이고 시험한 옵티마이저가 AdamW보다 느린 수렴")이 그 논문의 그림과 맞는지는 [`optimizer_comparison/`](../../optimizer_comparison/analysis/02_prior_work.md) 02에서 검토했고 확인되지 않음. 행렬 기반(Muon, Soap, Kron)은 그 논문 비교 대상이 아님. 결론의 방향(조정하면 차이가 작다)은 스칼라 계열에서 일치 |
| Weight Decay may matter more than muP for Learning Rate Transfer in Practice | 2510.19093 | ICLR 2026 포스터 | 초록: muP의 가정은 학습 초반에만 성립하고 이후 학습률 전이를 안정시키는 것은 weight decay. 이 논문은 muP를 쓰지 않고 거듭제곱 법칙으로 하이퍼파라미터를 외삽(§3.4)하며 weight decay를 **규모 민감 하이퍼파라미터**로 분류(표 4, AdamW·Adam-mini). 두 논문 모두 weight decay가 규모 이동에서 핵심 변수라는 점에서 맞물림 |

초록 수준의 연결입니다. 3편의 본문은 읽지 않았습니다(268번, 210번, 207번은 reading_list에서 각각 검증 모드 예정).

## 자료 표

| 자료 | 위치 | 라이선스 | 비고 |
|---|---|---|---|
| 논문 | arXiv 2509.02046 v3 | CC BY 4.0 (abs 페이지, 2026-12-03) | 108쪽 |
| 실험 코드 | github.com/marin-community/marin PR #1293(`kaiyue/optimizers` 브랜치, 현재 삭제됨), 병합 커밋 f464fee2b6b8, `experiments/optimizer_sweep/` | Apache-2.0 | 저장소 별 4203, 마지막 push 2026-12-03. 논문의 링크(`tree/kaiyue/optimizers`)는 지금 열리지 않음 |
| 옵티마이저 구현 | github.com/stanford-crfm/levanter PR #955 병합 커밋 f755246a2714(2026-12-03 기준 `main`은 982cef7f1d8d) | Apache-2.0 | 별 722, 마지막 push 2026-01-26 |
| 학습 기록 | wandb.ai/marin-community/optimizer-scaling | 확인 안 함 | 접근하지 않음 |
| 학회 | ICLR 2026 포스터, `iclr.cc/virtual/2026/poster/10011758`, OpenReview `2J51qUZ0iG` | - | 공식 채택 목록(JSON) 제목 일치 |
