# 02. 계보와 관련 연구

## 1. 계보

- **옵티마이저 제안 논문의 비교 규약이 제각각이라는 문제.** 이 논문이 비교하는 방법은 각자 다른 설정에서 속도 향상을 보고했습니다. AdEMAMix(Pagliardini, Ablin, Grangier, arXiv:2409.03137), SOAP(Vyas 외, arXiv:2409.11321, 이 저장소 `soap/`), Muon의 확장인 D-Muon(Liu 외, Moonlight, arXiv:2502.16982, `muon_scalable/`), MARS(Yuan 외, arXiv:2411.10438), Sophia(Liu 외, arXiv:2305.14342), Schedule-Free AdamW(Defazio 외, arXiv:2405.15682, `schedule_free/`), Prodigy(Mishchenko·Defazio, arXiv:2306.06101), ADOPT(Taniguchi 외, arXiv:2411.02853), Lion(Chen 외, arXiv:2302.06675).
- **같은 목표의 이전 비교.** Zhao 외 arXiv:2407.07972(`optimizer_comparison/`)는 Adam·Adafactor·Lion·Signum·SGD를 1차원 스윕으로 비교했고 weight decay 기본값이 0이었습니다. Kunstner 외와 Zhang 외(`why_adam_hessian/`)는 Adam이 SGD보다 나은 이유를 분석합니다.
- **학습 일정과 하이퍼파라미터 규칙.** 이 논문은 WSD(Hägele 외, arXiv:2405.18392, `wsd_scaling/`)의 규칙(코사인 최적 학습률의 절반, 냉각 20%, 제곱근 감쇠)을 따르고, "학습률을 0까지 가깝게 감쇠하라"(Bergsma 외, arXiv:2502.15938)와 "weight decay가 필요하다"는 선행 결과를 다시 확인합니다(그림 15, 7).
- **동시 연구.** Wen 외 *Fantastic Pretraining Optimizers and Where to Find Them*(arXiv:2509.02046, 2025-09-02, ICLR 2026 포스터, 이 저장소 `fantastic_optimizers/`)가 하루 뒤에 올라왔습니다. 두 논문 모두 "새 방법의 속도 향상이 기준선 조정 부족에서 나왔다"는 문제의식을 공유합니다. 그래서 C1의 "첫" 주장은 동시 연구와 함께 읽어야 합니다.
- **저자 관계(사실).** AdEMAMix 논문의 1저자 Pagliardini는 이 논문의 저자이고, 이 논문에서 가장 앞선 방법이 AdEMAMix입니다. arXiv API로 확인한 저자 목록 기준입니다. 이해 충돌로 단정하지는 않으며, 코드베이스도 같은 그룹(EPFL)의 것이라는 점을 인용할 때 밝히는 것이 좋습니다.

## 2. 구성 요소별 출처

| 구성 | 출처 |
|---|---|
| 코드 기반 | nanoGPT 확장(Karpathy), FlashAttention, bf16 혼합 정밀도, 옵티마이저 상태 fp32 |
| 모델 | Llama형(Touvron 외), SwiGLU, RMSNorm, RoPE, 가중치 공유. MoE는 Switch Transformer 구현(top-2, 8 전문가) |
| 데이터 | FineWeb(Penedo 외) 100BT 샘플, 검증 분할 test_size 0.0001(코드) |
| 학습률 일정 | PyTorch OneCycleLR(코사인·선형), 자체 WSD(Hägele 외 규칙) |
| D-Muon | Moonlight 구현을 분산화(코드 주석에 출처). 행렬 갱신 RMS를 0.2·√max(행, 열)로 맞춤 |
| 비교 규칙 | Chinchilla 20 토큰/파라미터(Hoffmann 외) 기준 길이 |

## 3. 이웃 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `fantastic_optimizers/` | 같은 질문, 다른 결론의 짝. Wen 외는 행렬 기반(Muon, SOAP)이 가장 빠르다(130M 8x에서 1.41배, 1.2B에서 1.1배)고 하고, 이 논문은 AdEMAMix와 MARS가 앞서고 D-Muon·SOAP은 AdamW보다 조금 낫다(124M에서 1.07–1.10배)고 합니다. 03 §6에서 같은 열로 놓고 원인 후보를 따집니다 |
| `optimizer_comparison/` | Zhao 외는 조정하면 Adam·Lion·Signum이 비슷하다고 했습니다. 이 논문에서도 약 1x 길이에서는 Lion·Signum이 AdamW와 비슷하고(131k 배치 2.1B 토큰 격차 +0.0009, -0.0003), 길수록 격차가 벌어집니다(03 §6) |
| `soap/` | SOAP 원논문의 이득 주장은 이 논문 583M 실험(그림 16)에서 설정 의존으로 나타납니다. 갱신식 검산은 `soap/` 참조 |
| `muon_scalable/` | D-Muon의 갱신 RMS 맞춤과 weight decay 주장의 출처. 이 논문의 Muon 대 D-Muon 비교는 두 구현의 차이가 weight decay 하나가 아닙니다(`04` D5) |
| `schedule_free/` | SF-AdamW는 이 논문에서 모든 설정에서 AdamW보다 나쁩니다(격차 -0.023–-0.040) |
| `wsd_scaling/` | WSD 규칙을 빌려 쓰고, 코사인이 대부분의 옵티마이저에서 낫다고 보고합니다(그림 11, 25, 26) |
| `rlvr_sgd/` | 다른 단계(RL)이지만 같은 점검 틀(조정 비대칭, 시드 없음, 동등성)을 씁니다 |

## 4. 이후 문헌

이 분석에서는 후속 문헌을 체계적으로 찾지 않았습니다(웹 검색 1회, arXiv API 확인). 검색에서 후속 논문은 나오지 않았고 NeurIPS 2026 포스터 페이지(neurips.cc/virtual/2026/poster/139793)와 저자의 W&B 보고서가 확인됩니다.

## 5. 자료 표

| 자료 | 주소 | 라이선스 | 비고 |
|---|---|---|---|
| 논문 | arxiv.org/abs/2509.01440 | CC BY-SA 4.0 | v1만 있음 |
| 공식 코드 | github.com/epfml/llm-optimizer-benchmark | Apache-2.0 | 별 63, 마지막 push 2026-05-03, HEAD `fdecd5d`(2025-12-30), 519 KB. 학습 스크립트 4크기×12종과 PNG 6장. 결과 파일 없음 |
| 학회 | openreview.net/forum?id=4UJ2czKgS4 | - | NeurIPS 2026 E&D 트랙 포스터 |
| 실행 기록 | wandb.ai/semenov-andrei-v/llm-optimizer-benchmark | 불명 | 이 분석에서는 받지 않음(전체 wandb 기록은 받지 않는 규칙) |
