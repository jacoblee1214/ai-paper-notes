---
title: "RMSNorm이 LayerNorm과 같아지는 조건과 \"7–64% 빠르다\"의 조건: 불변성·기울기를 정확히 확인하고 속도 표를 다시 계산"
date: 2026-12-27
venue: "NeurIPS 2019 포스터"
venue_note: "NeurIPS 2019 포스터. nips.cc 2019 Schedule 목록(type=Poster)에서 제목을 확인하고 같은 목록의 Oral·Spotlight에는 없음을 확인, papers.nips.cc 2019 Abstract 페이지에서 제목·학회(NeurIPS 2019, 32권) 확인(2026-12-27)"
tags: [정규화, LayerNorm, RMSNorm, 불변성, 효율, 구현 모드]
paper: "Root Mean Square Layer Normalization (arXiv:1910.07467)"
code: "https://github.com/bzhangGo/rmsnorm"
summary: "Zhang & Sennrich의 RMSNorm, pRMSNorm, LayerNorm을 PyTorch로 짜서(float64, 학습 없음, pytest 52개) 논문 표 1의 불변성 여섯 칸을 모두 수치로 재현했습니다. LN(a) = RMSNorm(a − mean(a))이 정확한 항등식이고 두 정규화의 차이는 합산 입력의 평균 대 표준편차 비로만 정해집니다. 기울기는 가중치 배율에 정확히 반비례하고 가중치와 직교하며(논문에 없음) 한 스텝 상대 크기가 1/δ²로 변하지만, 논문 실험은 모두 Adam이라 이 \"암묵적 학습률 조정\"의 효과는 확인되지 않았습니다. 초록의 \"7%~64% 빠르다\"는 낮은 끝이 RMSNorm(Transformer)이고 높은 끝이 pRMSNorm(order-embedding)이며 RMSNorm만 보면 6.9–40.8%입니다. 정규화가 더한 시간 중 RMSNorm이 없앤 비율은 구현마다 22–86%로, 연산 수 산술(33%)로는 설명되지 않습니다. pRMSNorm은 가우시안 가정에서 k ≥ 16이면 안전하지만 앞 k개 밖의 큰 값에는 경계가 없고, 공식 PyTorch 코드는 k를 내림하며 eps 위치가 세 구현에서 모두 다릅니다. 학습과 속도 측정은 하지 않았습니다."
---

# RMSNorm이 LayerNorm과 같아지는 조건

Root Mean Square Layer Normalization(Zhang & Sennrich, NeurIPS 2019)은 LayerNorm에서 **평균 빼기를 없애고** RMS로만 나누는 정규화입니다. 지금은 많은 LLM의 기본 부품이라, 논문이 실제로 무엇을 보였고 무엇을 보이지 않았는지 식과 표 수준에서 확인했습니다. 이 글은 RMSNorm, 부분 RMS를 쓰는 pRMSNorm, LayerNorm을 PyTorch로 짜서(`analysis/minimal_impl.py`, CPU, float64, 테스트 52개) **학습 없이** 성질을 확인하고, 논문의 시간 표를 옮겨 다시 계산한 기록입니다. 논문 그림은 쓰지 않았고(arXiv 라이선스가 CC가 아님) 그래프는 직접 그렸습니다. 속도는 **측정하지 않았습니다**.

## 불변성 표를 그대로 재현했다

논문 표 1의 여섯 변환(가중치 행렬 재척도·재중심, 가중치 벡터 재척도, 데이터 재척도·재중심, 한 표본 재척도)을 LayerNorm, RMSNorm, pRMSNorm에서 수치로 확인했습니다. 불변인 칸은 1e-14 이하, 아닌 칸은 0.05 이상 차이가 나서 세 행 여섯 칸이 모두 논문과 일치합니다. 재척도는 **양의 배율**에서만 불변이고 음의 배율은 출력 부호를 뒤집습니다(식 (6)은 α > 0).

## LayerNorm과의 정확한 관계

- 평균이 0이면 같습니다(1e-16, 논문 4절).
- **LN(a) = RMSNorm(a − mean(a))**이고, RMS² = σ² + μ²이므로 RMSNorm(a) = (σ·LN(a) + μ)/sqrt(σ² + μ²)입니다. 곧 두 정규화의 차이는 평균 대 표준편차 비 μ/σ만으로 정해집니다.
- RMSNorm 출력의 평균은 정확히 μ/RMS입니다. μ/σ = 0.1, 1, 10일 때 좌표당 차이는 0.0996, 0.765, 1.342(닫힌 식과 1e-15 일치)입니다. 논문의 "재중심은 불필요"는 합산 입력의 평균이 작은 경우에 대한 서술로 읽는 것이 정확합니다. 학습 중 실제 μ/σ는 확인하지 못했습니다.

## 기울기: 반비례, 직교, 그리고 Adam

식 (8)–(10)은 모두 맞습니다(식 (9)를 autograd와 3e-16에서 일치, ∂L/∂g는 배율에 불변, ∂L/∂W는 입력 배율에 불변이고 가중치 배율 δ에 정확히 1/δ). 논문에 없는 정확한 사실 둘이 따라옵니다.

1. W 전체의 재척도 불변에 오일러 정리를 쓰면 **⟨W, ∂L/∂W⟩ = 0**입니다. SGD 한 스텝은 ‖W‖²을 정확히 η²‖∇‖²만큼 키웁니다(토이에서 366.439 → 366.989, 증가량 0.5498).
2. 가중치 노름이 δ배면 한 스텝의 상대 변화량은 **1/δ²**배입니다. 이것이 논문의 "암묵적 학습률 조정기"입니다.

다만 논문 실험은 모두 **Adam**이고 Adam 한 스텝은 기울기 배율에 불변입니다. 그래서 이 효과가 실제 실험에서 작동했다는 증거는 논문에 없습니다. 야코비안 J = (1/RMS)(I − aaᵀ/‖a‖²)는 입력 방향을 지우지만 1 방향은 지우지 못합니다(LayerNorm은 둘 다 지움). 논문 1절의 "평균 정규화는 기울기의 분산을 줄이지 않는다"는 이 차이를 다루지 않습니다.

## "7–64% 빠르다"를 다시 계산하면

![정규화가 더한 시간 중 없앤 비율](images/own_overhead_removed.png)

*그림 1. 직접 그린 그래프. 논문의 시간 표 2, 3, 6, 8, 10(정규화 없는 기준선이 있는 6칸)에서 옮긴 값으로 (T_LN − T)/(T_LN − T_기준선)을 계산했다. 점선은 우리의 연산 수 산술(n = 1024, LayerNorm(gain) 대비). 표 4(Transformer)는 기준선이 없어 뺐다.*

- 표의 괄호 속 속도 향상 14개는 모두 (T_LN − T)/T_LN으로 재계산해 일치합니다(최대 오차 0.05%p).
- **초록의 범위는 두 방법의 끝입니다.** 낮은 끝 6.9%는 RMSNorm(Transformer, 표 4), 높은 끝 63.9%는 **pRMSNorm**(order-embedding, 표 8)입니다. RMSNorm만 보면 6.9–40.8%입니다.
- 연산 수로는 RMSNorm이 LayerNorm(gain)의 약 2/3(33% 감소), p = 6.25%의 pRMSNorm이 약 35%(65% 감소)입니다. 그러나 정규화가 더한 시간 중 RMSNorm이 없앤 비율은 **22–86%**로 구현마다 크게 다릅니다. 같은 연산 수 감소가 이렇게 다른 시간 감소가 되므로, 속도 향상은 방법의 상수가 아니라 구현(분리 커널, 프레임워크)에 크게 좌우됩니다. 논문도 커널 융합과 "직교하리라 기대"할 뿐 측정하지 않았습니다.
- 표의 ± 를 3회 실행의 표준편차로 읽어 Welch t를 계산하면 RMSNorm 대 LayerNorm은 7칸 모두 유의합니다(p ≤ 0.007). 그러나 **pRMSNorm 대 RMSNorm은 4칸에서 구분되지 않습니다**(|t| < 1). 논문 결론의 "pRMSNorm이 일관되게 빠르지는 않았다"와 맞습니다. 3회 반복은 같은 구현의 반복이라 구현·GPU가 다른 칸 사이의 일반화는 보장하지 않습니다.
- 품질 "comparable": BLEU 8칸의 RMSNorm − LayerNorm은 평균 −0.05, 범위 [−0.6, +0.2]이고 모두 단일 실행입니다. 동등성은 검정되지 않았습니다.
- 본문 오기: 표 10에서 RMSNorm이 기준선을 앞선 폭은 0.13%p인데 본문은 0.013%입니다.

## pRMSNorm

- 앞 k = ⌈n·p⌉개만 쓰므로 j > k인 입력은 통계에 들어가지 않고(야코비안 블록 구조 확인), 뉴런 순서를 바꾸면 출력이 달라집니다.
- 가우시안 iid 가정에서 닫힌 식: E[RMS_k]는 k = 16에서 0.9845, k = 64에서 0.9961이고 E[1/RMS_k]는 1.050, 1.012입니다. k = 1이면 발산합니다. 논문의 "작은 k에서 기울기가 폭주한다"는 서술은 이 가정에서 정량적으로 맞습니다(5절의 "small m"은 정의되지 않은 기호).
- 그러나 RMSNorm의 경계 |출력| ≤ √n이 pRMSNorm에는 없습니다. n = 64에서 앞 4개 밖에 1000인 값이 있으면 RMSNorm 출력은 8.0, pRMSNorm 출력은 725입니다. 큰 활성이 앞 k개 밖에 있는 모델에서는 iid 가정이 위험합니다.

## L2-Norm 대 RMSNorm

논문은 L2-Norm(RMS의 √n배)이 층 정규화로 작동하지 않았다고 쓰고 "구의 크기를 벡터 크기에 맞추는 것이 중요하다"고 가설합니다(표 2). 그런데 g ⊙ a/‖a‖ = RMSNorm(a; g/√n)이 정확한 항등식이라, L2-Norm은 gain을 1/√n으로 둔 RMSNorm과 같은 함수족입니다. 표 2의 실패는 gain의 초기 크기·학습 속도·후속 비선형의 포화 같은 매개변수화의 문제일 수도 있습니다(학습 필요, 확인하지 못함).

## 공식 코드와 구현 세부 (정적으로 읽음, 실행하지 않음)

- **eps**: 논문 식 (4)에 없습니다. Theano는 `sqrt(mean(x²) + 1e-5)`, TensorFlow는 `rsqrt(ms + 1e-8)`(둘 다 안쪽), PyTorch는 `x / (rms + 1e-8)`(**바깥쪽**)입니다. eps를 안쪽에 두면 입력이 δ배일 때 출력이 δ/sqrt(δ² + eps)배가 되어 재척도 불변이 정확하지 않습니다(닫힌 식과 1e-15 일치).
- **k의 올림·내림**: 논문은 ⌈n·p⌉, TF·PyTorch는 `int(d·p)`(내림)입니다(n = 100, p = 6.25%: 7 대 6).
- 공개된 Theano `layers.py`에는 부분 RMS 구현이 없어 Theano 쪽 pRMSNorm 결과(표 3, 6, 8)는 공개 코드만으로 재현할 수 없습니다.
- 현재 HF transformers의 `LlamaRMSNorm`은 float32로 통계를 내고 `rsqrt(mean(x²) + 1e-6)`, 입력 dtype으로 되돌린 뒤 gain을 곱합니다("T5LayerNorm과 같다"고 docstring에 명시). bfloat16 입력에서는 출력 반올림으로 상대 오차 1e-4–1e-1이 납니다.

## 이후 문헌 (T5, Narang 외, Xu 외, Brody 외는 본문, 나머지는 초록까지 읽음)

- Xu 외(1911.07013, 본문 확인): LayerNorm의 이득이 순전파 정규화보다 평균·분산의 도함수에서 온다고 보고하지만, 평균 도함수를 끊어도 성능이 거의 그대로이고 분산 도함수를 끊을 때 크게 나빠집니다(표 3). 논문 1절의 "평균 정규화는 기울기 분산을 줄이지 않는다"는 서술에 대한 직접 반증이 아니며 RMSNorm과도 모순되지 않습니다.
- Brody 외(2305.02582, 본문 확인): LayerNorm의 1 방향 사영이 attention에서 모든 키를 같게 보는 질의를 만들게 한다고 보고해 "재중심은 불필요"를 한정합니다. 다만 합성 과제와 소형 모델에서의 결과이고 저자도 큰 모델에서는 덜 뚜렷하다고 씁니다.
- Zhu 외(2503.10622, DyT): tanh 원소별 연산으로 정규화 층을 대체해 같거나 낫다고 보고해 "정규화가 필수"라는 전제에 도전합니다.
- Narang 외(2102.11972, 본문 확인): 많은 Transformer 수정이 공유 환경에서 의미 있는 개선을 주지 못하고 구현 세부에 좌우된다고 보고합니다. RMS Norm은 개선한 소수 수정에 들어가고(표 1) 사전학습 손실과 속도는 앞서지만, 하류 지표는 한 설정에서 혼재입니다(부록 표 2).

## 하지 않은 것

학습, 속도 측정, 사전정규화 Transformer·LLM 규모에서의 품질 비교, 재중심 제거 대 재척도 제거 절제, Adam 아래의 유효 학습률은 확인하지 않았습니다. 토이는 무작위 초기화, 배치 4 이하, 차원 256 이하이고 갱신은 한 스텝 산술뿐입니다.

## 재실행

```bash
pip install torch numpy scipy matplotlib pytest
python3 -m pytest analysis/test_minimal_impl.py -q   # 52개, 약 1초
cd analysis && python3 run_checks.py && python3 plot_figures.py
```

## 자료

- [최소 구현](analysis/minimal_impl.py)
- [01. 논문 분석: Root Mean Square Layer Normalization (RMSNorm, arXiv:1910.07467)](analysis/01_paper_analysis.md)
- [02. 계보와 관련 연구](analysis/02_prior_work.md)
- [03. 식 유도 검산과 최소 구현 결과 (RMSNorm, arXiv:1910.07467)](analysis/03_analysis.md)
- [04. 이후 문헌의 확인·수정·반박 (C1–C11)과 공식 코드 정적 대조 (D1–D6)](analysis/04_claim_verification.md)
