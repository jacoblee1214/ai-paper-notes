---
title: "Jamba의 52B·4GB·3배를 다시 계산했습니다: 설정값 산술과 표 재계산"
date: 2026-12-27
venue: "ICLR 2025 포스터"
venue_note: "ICLR 2025 공식 목록(iclr.cc/static/virtual/data/iclr-2025-orals-posters.json, 2026-12-27 확인)에서 제목(\"Jamba: Hybrid Transformer-Mamba Language Models\")과 Accept (Poster), iclr.cc/virtual/2025/poster/30115가 확인됩니다."
tags: [하이브리드, Mamba, MoE, KV 캐시, 검증 모드]
paper: "Jamba: A Hybrid Transformer-Mamba Language Model (arXiv:2403.19887)"
project: "https://arxiv.org/abs/2403.19887"
summary: "Jamba는 Mamba 층과 attention 층을 1:7로 섞고 격층 MoE를 얹어 총 52B, 활성 12B, 256K 문맥을 80GB GPU 하나에 넣은 공개 하이브리드 모델입니다. 공개 설정값으로 센 파라미터는 공개 가중치의 총수와 정확히 같고 표 1의 KV 캐시도 맞습니다. 그러나 그림에서 읽은 처리량은 Mixtral의 3배가 아니라 2.5배 안팎이고, 문맥 7배는 8.7배이며, 절제는 모두 단일 실행에 파라미터 맞춤이 공개되지 않았습니다. 공식 학습 코드는 없습니다."
---

# Jamba의 52B·4GB·3배를 다시 계산했습니다

*Jamba: A Hybrid Transformer-Mamba Language Model*(Lieber 외, AI21 Labs, ICLR 2025)은 Mamba 층과 attention 층을 섞은 하이브리드를 대형으로 처음 공개한 논문입니다. 공식 학습 코드가 없어, 공개 모델의 설정 파일(`config.json`, 1.3 KB)과 논문의 표·그림에서 읽은 값으로 **산술과 표 재계산**만 했습니다. 모델 추론, 학습, 합성 시뮬레이션, 가중치 다운로드는 하지 않았습니다. 논문이 CC BY-SA 4.0이라 도식과 차트인 논문 그림 1–3은 출처와 라이선스를 적어 넣었고, 나머지 그림은 직접 그린 것입니다.

## 논문이 주장하는 것

1. 32층 중 attention 4층, Mamba 28층(1:7), MoE 16층(16 전문가, top-2)으로 총 52B, 활성 12B이고 256K 문맥의 KV 캐시가 4GB라서 같은 층 수의 Transformer보다 8배 작습니다(표 1).
2. 8비트 가중치로 80GB GPU 하나에 Mixtral의 2배, Llama-2 70B의 7배 문맥이 들어가고(그림 2) 처리량이 Mixtral의 3배입니다(그림 3).
3. Mixtral과 Llama-2 70B에 견줄 성능을 냅니다(표 2). 1.3B·7B 절제에서 하이브리드가 순수 Attention·Mamba보다 낫고, 1:3과 1:7은 차이가 없으며, MoE가 도움이 되고, 위치 정보가 필요 없습니다(표 4–8).

## 구조와 파라미터는 정확히 맞습니다

공개 `config.json`에서 attention 층은 4, 12, 20, 28번(8층마다 5번째)이고 MoE는 홀수 층입니다. 층 종류별로 파라미터를 세면 attention 41,943,040개, Mamba-1 층 105,308,448개, 밀집 MLP 176,160,768개, MoE 층 2,818,637,824개이고 임베딩과 출력층(묶지 않음)을 더한 총합이 **51,570,323,328개로, Hugging Face가 가중치 메타데이터에 적은 총수와 차이 0**입니다. 활성은 12.11B(논문 12B)입니다. 눈여겨볼 점은 총 파라미터의 87.4%가 MoE 전문가이고 attention 층은 0.33%라는 것입니다. 하이브리드의 이득과 MoE의 이득은 분리해서 봐야 합니다.

![Jamba 블록과 층 종류](images/paper_fig1.png)

*출처: Jamba (arXiv:2403.19887 v2) 그림 1, CC BY-SA 4.0. 왼쪽이 Jamba 블록(attention 1층, Mamba 7층, 격층 MoE), 오른쪽이 층 종류입니다.*

KV 캐시는 토큰당 `2 × attention 층 × KV head × head 차원 × 2바이트`입니다. 256K(2^18) 토큰에서 Llama-2 7B 128 GiB, Mistral 32, Mixtral 32, **Jamba 4 GiB로 표 1이 모두 맞습니다.** 단서가 셋 있습니다. "8배"는 KV head가 8개인 모델과의 비교이고 MHA인 Llama-2 7B와는 32배입니다. 표의 Mistral 32GB는 슬라이딩 윈도 4096을 무시한 값입니다(윈도 구현이면 0.5 GiB). 그리고 Mamba 상태(bf16 8.3 MiB)는 표에 포함되지 않았습니다.

![KV 캐시 재계산](images/own_kv.png)

## 서술과 그림이 어긋나는 곳

그림 2와 3에는 숫자가 없어 PDF의 벡터 그래픽에서 막대와 선의 좌표를 읽어 환산했습니다.

- **그림 2**: Llama-2 70B 막대는 16.2K, Mixtral 64.2K, Jamba 140.3K입니다. Jamba는 Mixtral의 2.19배(본문 2배)이지만 **Llama-2 70B의 8.7배로, 본문의 7배와 맞지 않습니다.** 또 가중치(int8)와 bf16 KV만 세면 한계가 Jamba 약 210만, Mixtral 약 30만 토큰이라 그림의 값은 KV가 아닌 다른 메모리가 정하는 것으로 보이고 논문은 이를 설명하지 않습니다. 52B를 bf16으로 두면 103 GB라 int8이어야 80GB에 들어갑니다.
- **그림 3의 3배**: 그림 3b에서 128K 처리량 비는 **2.49배**입니다(1K 1.04배, 8K 1.08배, 32K 1.40배, 64K 1.89배). 그림 3a의 3배는 Jamba 배치 16(약 1,700 토큰/초)을 Mixtral이 낼 수 있는 가장 큰 배치 8(약 636)과 비교한 **2.67배**이고 같은 배치끼리는 배치 8에서 1.72배입니다. 128K 입력 + 512 출력의 FLOPs와 메모리 읽기로 세면 같은 효율에서의 상한은 약 2.05배입니다. 읽은 2.49배는 Mixtral의 attention이 1.5배 비효율일 때 나옵니다. 또 Mixtral의 학습 문맥은 32K라 128K 비교는 속도만의 비교입니다.

![80GB GPU에 들어가는 문맥 길이](images/paper_fig2.png)

*출처: Jamba (arXiv:2403.19887 v2) 그림 2, CC BY-SA 4.0.*

![처리량 (a: 한 GPU, b: A100 네 장)](images/paper_fig3.png)

*출처: Jamba (arXiv:2403.19887 v2) 그림 3, CC BY-SA 4.0. 값이 적혀 있지 않아 이 글의 수치는 벡터 좌표에서 읽은 것입니다.*

![처리량](images/own_throughput.png)

## 표 2는 같은 설정으로 새로 잰 표가 아닙니다

평가셋 크기로 표본 오차를 구하면, Mixtral 대비 12칸 중 9칸은 표본 오차 안이고 ARC-E -4.1%p(z -3.3), MMLU -3.2(z -5.8), BBH -4.9(z -5.6)은 유의하게 낮으며 높은 칸은 없습니다. "견줄 만하다"는 대부분의 칸에서 맞고 집계 과제에서는 아닙니다. 또 기준선 값을 원 논문(Mixtral, Gemma, Llama 2)의 표와 대조하면 Mixtral의 MMLU 70.6, HellaSwag 86.7, WinoGrande 81.2와 Llama-2 13B·Gemma 7B의 여러 칸은 소수 첫째 자리까지 같아 옮겨 온 값으로 보이고, 나머지(Mixtral의 ARC-E 77.6 대 83.1, NQ 44.8 대 30.6 등)는 달라 재평가로 보입니다. Llama-2 70B의 MMLU 69.8은 Llama 2 논문의 68.9와 한 자리가 바뀐 꼴입니다. 어느 칸이 같은 harness와 shot 설정인지 논문에 없습니다.

## 절제는 모두 단일 실행입니다

표 4–8의 칸은 한 번의 학습 실행이고 모델의 폭·깊이·파라미터 수가 없습니다. 평가셋 표본 오차만 보면 하이브리드의 HellaSwag +2.1–2.7%p(z 3.1–4.0)와 로그확률 +0.007–0.010은 일관되고, MoE의 HellaSwag +3.5%p(z 5.2)가 가장 큽니다. 그러나 출시 모델의 폭·깊이로 같은 모델을 세면 Mamba 층이 attention 층의 2.5배라서 순수 Mamba가 순수 Attention보다 29%, 하이브리드가 25% 큽니다. "1.3B", "7B" 표기가 같은 파라미터·FLOPs를 뜻하는지 확인할 수 없습니다. 표 4의 1:3과 1:7은 7개 열 중 5개(HellaSwag 65.1, WinoGrande 61.7, OLLM, C4, Code)가 소수점까지 같습니다. 서로 다른 두 모델이 문항의 10%에서 다르게 답한다고 가정하면 앞의 두 칸이 함께 같을 확률이 약 0.6%라서, "차이 없음"의 증거로는 약하고 복사 오류 가능성을 확인해야 합니다.

![절제 표의 차이와 표본 오차](images/own_ablation.png)

순수 Mamba의 문맥 내 학습 실패(표 6)는 IMDB 48.8%로, 이진 분류에서 무작위(50%)보다 낮습니다. 형식("Positive"/"Negative")을 지키지 않은 출력이 오답이 된 결과입니다. 하이브리드는 90.9%로 Attention(84.1%)보다 6.8%p 높고 QuAC·NarrativeQA(F1)는 1–2 낮아서, "하이브리드가 Attention과 같다"는 혼합 결과입니다. 그림 4(바늘 검색, 11 깊이 × 6 길이)를 칸 색에서 되돌리면 128K까지 최솟값이 0.86 이상이지만 256K에서는 평균 0.87, 깊이 0–10%에서 0.66–0.68로 떨어집니다.

![바늘 검색을 색에서 되돌린 추정값](images/own_niah.png)

## 공개 구현과 대조하면

공식 학습 코드가 없어 Hugging Face `transformers`의 구현(공식 아님)을 정적으로 읽었습니다. 위치 정보가 없다는 서술은 맞습니다(attention에 RoPE 호출 없음). 논문이 적지 않은 두 가지가 눈에 띕니다. 라우터는 16개 로짓 전체에 softmax를 한 뒤 top-2를 고르고 **재정규화하지 않아** 선택 가중치의 합이 1보다 작습니다(표준정규 로짓에서 평균 0.39). Mixtral은 top-K 로짓에 softmax(합 1)입니다. 또 Mamba 내부 RMSNorm은 dt, B, C 세 곳에 있습니다. 재현하려면 이 위치를 알아야 합니다.

## 인용할 때

| 인용해도 됨 | 단서가 필요함 | 인용하지 말 것 |
|---|---|---|
| 총 약 52B·활성 약 12B, 32층(attention 4, Mamba 28, MoE 16), 256K에서 KV 4 GiB, attention에 위치 정보 없음 | 처리량은 128K에서 약 2.5배(그림에서 읽은 값), Mixtral·Llama-2 70B에 견줌(MMLU·BBH·ARC-E는 낮음), MoE 이득, 256K 검색은 앞쪽 깊이에서 하락 | Mixtral의 3배 처리량, Llama-2 70B의 7배 문맥, 1:3과 1:7은 차이 없다, 같은 파라미터에서 하이브리드가 낫다, 첫 production-grade 하이브리드 |

## 한계

- 모델 가중치를 받지 않아 표 2, 그림 3, 4는 재현하지 않았습니다. 그림 2–4의 값은 벡터 그래픽에서 읽은 추정(처리량 약 ±7 토큰/초, 바늘 색 ±0.02)입니다.
- 평가셋 크기의 일부(PIQA, BBH)는 알려진 값을 썼고 표본 오차는 독립 근사이며 훈련 시드 분산을 포함하지 않습니다.
- 학회 판(ICLR 2025)과 arXiv v2의 본문 차이는 확인하지 못했습니다(ICLR 목록 제목은 "Hybrid Transformer-Mamba Language Models", 저자 61명). 분석 판은 arXiv v2입니다.

## 자료

- [통합 리포트(HTML)](report/report_public.html)
- [01. 논문 분석: Jamba (arXiv:2403.19887)](analysis/01_paper_analysis.md)
- [02. 계보, 가까운 대안, 자료 (Jamba)](analysis/02_prior_work.md)
- [03. 검산과 표 재계산 (Jamba)](analysis/03_analysis.md)
- [04. 주장 검증 C1–C15와 불일치·코드 대조 D1–D10 (Jamba)](analysis/04_claim_verification.md)
