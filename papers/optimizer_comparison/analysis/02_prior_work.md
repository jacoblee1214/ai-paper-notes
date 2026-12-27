# 02. 계보와 관련 분석

## 1. 계보

| 줄기 | 논문 | 이 논문과의 관계 |
|---|---|---|
| 적응형 옵티마이저 | Adam(Kingma & Ba 2015, `../adam/`), Adafactor(Shazeer & Stern 2018), ViT의 모멘텀 Adafactor(Zhai 외 2022) | 비교 대상. 이 논문의 "Adafactor"는 Zhai 외처럼 모멘텀을 되살린 것이라 사실상 **분해된 2차 모멘트를 쓰는 Adam**(코드 확인, `04` D5) |
| 부호 기반 | signSGD·Signum(Bernstein 외 2018, 2019), Lion(Chen 외 2023) | Signum = Lion(β1 = β2). 코드에서 Signum은 `LionW(betas=(β0, β0))`(`04` D6) |
| Adam의 부호 해석 | Dissecting Adam(Balles & Hennig 2018, 보조정리 1), Kunstner 외 2023(Adam–SGD 격차의 주원인은 잡음이 아니라 부호 갱신), Balles 외 2020 | §2.6의 이론적 배경. 보조정리 1은 항등식이고 우리 검산에서 정확히 일치(`03` §3) |
| 층별·블록별 적응성 | BAGM(Zheng & Kwok 2019), NovoGrad(Ginsburg 외 2019), Agarwal 외 2020, **Adam-mini**(Zhang 외 2406.16793, 동시기) | Adalayer는 BAGM의 특수형. 저자도 Adam-mini가 Adalayer*와 가깝다고 인정(부록 A). 코드의 QKV 3분할(`04` D2)은 Adam-mini의 분할 방식과 비슷한 방향 |
| Transformer와 Adam | Why Transformers Need Adam(Zhang 외 2402.16788, 진행 순서 209, 같은 묶음) | 부록 A: Hessian 이질성 논거에 대해 이 논문은 "특히 마지막 층과 LayerNorm"이라는 더 좁은 답을 냄. 두 논문을 같은 열로 대조한 표는 [`why_adam_hessian/`](../../why_adam_hessian/analysis/04_code_verification.md)의 "어느 층에 적응성이 필요한가"(209는 LayerNorm·출력 층을 측정에서 뺐고 규모가 약 150M 근처에서만 겹침) |
| 안정성 측정 | Small-scale proxies(Wortsman 외 2309.14322, `../small_scale_proxies/`) | 설정(150m 학습률 스윕, QK norm·z-loss, 배치 256 x 512, 편향 없음, ε = 1e-15, β2 = 0.95)을 가져옴. "학습률 안정성"은 이 논문의 표현 |
| 이전 옵티마이저 비교 | Kaddour 외 2024(마스크 LM, 한 크기), Schmidt 외 2021(비전), Sivaprasad 외 2020 | 이 논문은 자기회귀 LM, 네 크기, 조정 포함. 단 시드는 없음 |
| 2차·전처리 | Shampoo(Gupta 외 2018), Sophia(Liu 외 2024) | Sophia는 부록 G에서 Signum과 비교(ρ = 0이 Signum). 논의에서 "비대각 방법이 필요" |

## 2. 구성 요소별 출처

| 요소 | 출처 |
|---|---|
| 설정(데이터, 모델, 토큰 ≈ 20배) | OLMo(Groeneveld 외 2024), Wortsman 외 2024, Chinchilla |
| 학습률 스윕 → 모멘텀 → 나머지 1차원 | 이 논문(고차원 상호작용은 한계로 명시) |
| Adalayer(층별 스칼라 2차 모멘트) | BAGM B.1, NovoGrad. 마지막 층 행별 보정과 "SGD + Adalayer* 하이브리드", "동결 Adalayer*"는 이 논문 |
| 보조정리 1 | Balles & Hennig 2018 |
| 유효 학습률 분위수(그림 7) | 이 논문(η/(√v + ε)를 층 블록별로 분위수) |

## 3. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `../fantastic_optimizers/` (Wen 외 2025, ICLR 2026) | 이 논문을 "Zhao et al. [2025]"로 인용(참고문헌에서 제목 확인): "손실 구조 이해가 초점이고 시험한 옵티마이저가 AdamW보다 느린 수렴으로 나타난다"고 서술. **그 서술은 이 논문 그림에서 확인되지 않습니다**: 그림 1의 학습률 조정 최적에서 Adam은 네 옵티마이저 중 꼴찌이거나 공동 꼴찌이고(`03` §3), Sophia는 Signum과 비교됐을 뿐 AdamW 대비가 아닙니다. Fantastic은 학습률·가중치 감쇠·β 등을 좌표 하강으로 함께 조정(이 논문은 1차원 스윕)하고 시드가 없는 점은 같습니다 |
| `../adam/` | 보조정리 1의 Adam 갱신 크기. adam/ 분석의 정확한 상한 √(Σa_i²/b_i)를 β1 = β2에 쓰면 1이고 (0.9, 0.95)에서 1.165, (0.9, 0.99)에서 2.35(`03` §3) |
| `../muon_scalable/`, `../soap/` | 이 논문이 "비대각 방법이 필요"라고 한 방향. SOAP는 같은 저자군(Vyas, Morwani), 같은 코드 계열(OLMo)이고 설정(β1, z-loss 등)을 공유. Muon 계열의 조정된 이득은 Fantastic에서 130M 1.4배에서 1.2B 1.1배 안팎 |
| `../schedule_free/`, `../wsd_scaling/` | 이 논문은 코사인 일정 하나(워밍업 10%, 최소 10%)만 쓰고 일정은 스윕하지 않음. 워밍업은 그림 5에서 40%까지 올려 0.02 이득이 보임(`04` C3) |
| `../scaling_exponents/`, `../wd_lr_transfer/` | 학습률 최적이 크기에 따라 어떻게 움직이는지(표 1의 Adam 3.16e-3 → 1e-3 → 1e-3 → 1e-3). 이 논문은 전이를 다루지 않고 크기별로 따로 스윕 |
| `../small_scale_proxies/` | 같은 설정, 학습률 민감도 정의를 공유 |
| `../optimizer_benchmark/` (Semenov 외 2025, 268번) | 같은 주제의 11종 비교. 131k 토큰 배치 124M에서 Lion·Signum의 AdamW 대비 격차는 1B +0.0017·+0.0136, 2.1B +0.0009·−0.0003, 4.2B −0.0022·−0.0086, 16.8B −0.0080·−0.0201로(그림에서 읽은 값, `optimizer_benchmark/analysis/03_analysis.md` §6), Chinchilla 1배 부근에서는 이 논문처럼 "비슷"하고 길수록 AdamW가 앞섭니다. 행렬 기반 이득이 연구마다 다른 원인 후보로 **배치 토큰 수**가 있습니다(같은 문서 §5.1, 분해되지 않음). 이 논문의 결론("Adam류와 부호류가 비슷")은 학습 길이와 배치를 붙여 인용해야 합니다 |

## 4. 코드와 자료

| 자료 | 라이선스 | 별 | 마지막 push | 비고 |
|---|---|---|---|---|
| `rosieyzh/optimizers-llm` (논문 본문에는 링크 없음, GitHub 검색으로 확인) | Apache-2.0 | 3 | 2024-08-13 | 커밋 `a1f8a3f58f4b6e805e2725cc249f859f7a8e18bd`(첫 커밋 하나). OLMo 포크 + `configs/`(모델 5종, 스윕 12개) + `scripts/run_sweep.py`. 클론 70 MB(`repo/`, 정적 읽기만). 결과 파일(곡선 CSV·JSON)은 없음 |
| arXiv v1 → v2 | arXiv 비독점 배포 라이선스 | | v2 2025-02-28 | 저장소 README 제목은 "for Language Models", PDF v2는 "for Autoregressive Language Models". 저장소는 2024-08 상태라 v2에서 바뀐 실험(예: 그림 3, 9, 11의 일부)이 포함됐는지는 확인하지 못했음 |

결과 파일이 공개되지 않아 `03`·`04`의 수치는 논문 그림에서 읽은 값입니다.

## 5. 이후 문헌이 이 논문의 주장에 대해 한 말 (이 저장소 분석 기준)

- **확인:** 1B 근처에서 옵티마이저 사이 차이가 작다는 방향(Fantastic: 조정된 AdamW 대비 최대 1.4배, 1.2B에서 1.1배 안팎). 이 논문의 Adam 대 최고 격차 0.012–0.018은 토큰 환산 1.12–1.19배(`03` §5)로 Fantastic 1.2B의 1.1배와 같은 규모입니다.
- **방향이 같음:** 대각 전처리 밖(행렬 기반)이 필요하다는 결론. Fantastic에서 행렬 기반(Muon, SOAP, Kron)이 130M–520M에서 스칼라 기반보다 일관되게 낫습니다.
- **미확인:** Sophia ≈ Signum(그림 20, 150m 하나, Sophia 하이퍼파라미터는 Liu 외 값을 그대로 이식). 이 저장소에 Sophia를 정면으로 조정한 분석은 없습니다.
