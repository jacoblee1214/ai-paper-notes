---
title: "Transformer 논문의 식을 학습 없이 다시 확인하기: 각주 4의 분산, 사인 PE의 선형 이동, 그리고 Table 2·3의 숫자"
date: 2026-12-05
venue: "NeurIPS 2017"
venue_note: "NIPS 2017, Advances in Neural Information Processing Systems 30. papers.nips.cc 공식 proceedings 페이지(paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html)에서 제목·저자·권을 확인했습니다(2026-12-05). 구두·포스터 구분은 확인하지 못했습니다. 분석한 본문은 arXiv v7입니다."
tags: [Transformer, attention, 위치 인코딩, 파라미터 수, 구현 모드]
paper: "Attention Is All You Need (arXiv:1706.03762)"
code: "https://github.com/tensorflow/tensor2tensor"
summary: "Transformer를 PyTorch로 짜서(pytest 37개, 학습 없음) 식 (1), 각주 4, 다중 머리, 사인 PE의 선형 이동, Table 1-3의 산수를 확인했습니다. Var(q·k) = d_k는 맞고 스케일 없는 softmax는 d_k = 64에서 이미 행의 19%가 원-핫이지만, 로짓 기울기 소실은 d_k ≥ 256에서만 보이고 W^Q 기울기는 오히려 커집니다. PE의 선형 이동 행렬 M_k를 유도했고 이것만으로는 상대 위치 attention이 되지 않습니다. 파라미터 65M은 V = 37000의 식으로 63.05M이고, Table 2의 FLOPs는 시간 환산 값이며, EN-FR BLEU는 v7 안에서 41.8과 41.0이 공존합니다. BLEU 등 학습이 필요한 주장은 확인하지 않았습니다."
---

# Transformer 논문의 식을 학습 없이 다시 확인하기

"Attention Is All You Need"(Vaswani et al., NeurIPS 2017)는 이후 거의 모든 구조 논문의 기준점입니다. 이 글은 그 식과 숫자를 PyTorch로 짜서(`minimal_impl.py`, CPU, 학습 없음, 테스트 37개) 무작위 초기화 상태의 순전파 성질로 다시 확인한 기록입니다. 논문 그림과 표는 쓰지 않았고(arXiv 라이선스가 CC BY가 아니고 PDF에 Google의 재사용 허가 조건 문구가 있어서) 그래프는 모두 직접 그렸습니다. BLEU와 Table 3 변형의 품질처럼 학습이 있어야 확인되는 것은 하지 않았습니다.

## 각주 4: q·k의 분산은 d_k

q_i, k_i가 독립이고 평균 0, 분산 1이면 E[q_i k_i] = 0이고 Var(q_i k_i) = E[q_i²]E[k_i²] = 1이므로 합의 분산은 d_k입니다. 분포는 쓰지 않습니다. Gaussian, 분산 1의 uniform, Rademacher로 d_k = 1–1024에서 재면 Var/d_k가 모두 1.0 ± 0.03입니다. 가정을 깬 경우(q = k면 평균 d_k, 분산 2d_k, 성분 표준편차 2면 분산 16d_k)도 예측과 맞습니다.

![스케일의 효과](images/own_saturation.png)

그러나 논문의 결론("softmax의 기울기가 극히 작다")은 더 한정해서 읽어야 합니다. n = 64개 키, 무작위 q, k에서 스케일이 없으면 d_k = 64(논문 값)에서 이미 attention 엔트로피가 0.60(스케일 있으면 3.68, 균일은 4.16)이고 행의 19%가 max p > 0.99입니다. 그런데 **로짓에 대한 기울기 노름은 d_k = 64에서 스케일 유무가 같고(1.41 대 1.42), d_k ≥ 256부터 줄어 4096에서 1/7**이 됩니다. **q에 대한 기울기는 ‖k‖ = √d_k가 곱해져 스케일이 없을 때 오히려 8–10배 큽니다.** 그래서 "소실"은 softmax 입력에 대한 기울기가 큰 d_k에서 작아진다는 뜻이고, 포화 자체는 d_k = 64에서도 심합니다. 이 숫자는 초기화 상태의 것이고 학습 뒤 q, k는 상관되어 분산이 d_k가 아닙니다.

## 다중 머리: 같은 파라미터, 다른 함수족

Concat(head_1..head_h)Wᴼ는 Wᴼ를 d_v행 블록으로 나누면 머리별 투영의 합입니다. 머리별 행렬로 따로 계산한 결과가 한 번에 계산한 결과와 1e-6으로 같고 `nn.MultiheadAttention`과도 일치합니다. h·d_k = d_model이면 attention 파라미터가 h = 1–64에서 모두 4 d_model²이고 곱셈 수도 같습니다. 같지 않은 것: 머리당 쌍선형 형식의 랭크는 d_k로 제한되고(h개의 낮은 랭크 형식을 각자의 softmax로 더함), 점수 행렬 항목은 h·n²로 늘어납니다. 그래서 FLOPs는 같아도 메모리 이동은 같지 않습니다.

## 사인 PE의 선형 이동 행렬

한 주파수 쌍에 가법 정리를 쓰면 (sin ω(p+k), cos ω(p+k)) = [[cos ωk, sin ωk], [−sin ωk, cos ωk]] (sin ωp, cos ωp)이므로 M_k는 이 회전의 블록 대각 행렬이고 p와 무관합니다. d = 512, k = 1–100에서 오차 2.3e-13, M_kM_j = M_{k+j}, M_kᵀ = M_{−k}입니다.

![PE 내적 프로파일과 쌍선형 형식](images/own_pe.png)

내적 PE(p)·PE(p+k) = Σcos(ω_i k)는 p에 무관하고 단조롭지 않으며, k의 부호도 구별하지 못합니다. 더 중요한 점: 점수에는 PE가 쌍선형 형식 A = W^Q(W^K)ᵀ를 통해 들어가는데 PE(p)ᵀ A PE(p+k)가 p에 무관하려면 A가 쌍별 aI + bJ 꼴이어야 합니다(그때 값은 Σ(a_i cos ω_i k − b_i sin ω_i k)). 임의의 A에서는 p에 따라 크게 달라집니다(그림 b). 논문의 "상대 위치로 attend하기 쉬울 것"은 구조적 보장이 아니라 학습이 그런 A를 만들 수 있다는 가능성입니다.

## 숫자들

- **파라미터 수.** 닫힌 식으로 base 임베딩 제외 44.10M, V = 37000이면 63.05M으로 논문의 65M과 약 2M(3%) 다릅니다. Table 3의 행들은 V ≈ 40–42K와 맞고 big만 V ≈ 36K이며, d_model = 1024 행(168M)과 big(213M)의 차이는 식(50.3M)과 맞지 않습니다. (B)행(d_k만 변경)은 어휘와 무관하게 식으로 재현됩니다(−7.08M, −4.72M).
- **Table 2의 FLOPs.** 12 h × 8 GPU × 9.5 TFLOPS = 3.28e18, 3.5 d는 2.30e19로 논문 값이 재현되지만, 이것은 센 연산 수가 아니라 시간 환산입니다. EN-DE big(2.3e19)은 ConvS2S 단일(9.6e18)의 2.4배이고 base(3.3e18)만 0.34배입니다.
- **Table 1.** 경로 길이를 불리언 도달 가능성으로 세면 제한 attention은 ⌈(n−1)/r⌉층, 확장 합성곱(k = 3)은 4층(n = 64)입니다. "n < d이면 self-attention이 싸다"는 상수에 따라 n = d/2(대 바닐라 RNN)에서 4d(대 LSTM) 사이입니다.
- **판 문제.** EN-FR big BLEU는 v1 41.0, v2 41.2(초록), v3–v4 41.0, v5–v7의 초록과 Table 2는 41.8인데 v7 §6.1 본문은 41.0입니다. v1 값은 앙상블 최고(41.29)보다 낮았습니다. 각주 4와 Wᴼ, 학습형 PE 비교는 v2부터이고 attention dropout 문단은 v5에서 삭제됐습니다.
- **label smoothing.** ε = 0.1의 최소해에서 원-핫 정답 NLL은 0.105 nats, 퍼플렉서티 하한 1.111입니다. Table 3의 dev PPL(4.67–5.47)은 하한과 멀어서 PPL 상승은 하한 효과가 아니라 덜 확신하는 예측에서 옵니다. BLEU 25.3, 25.8, 25.7은 단일 실행의 0.1점 단위 값이라 0.5점 이하 차이는 검정할 수 없습니다.

## 하지 않은 것

학습이 필요한 것은 하지 않았습니다: BLEU, Table 3 변형의 품질과 시드 분산, 사인 PE의 외삽, 학습 뒤 q·k 분산, Post-LN의 워밍업 필요성. 이후 문헌(Xiong et al., Michel et al., ALiBi 등)이 이 중 일부를 어떻게 다뤘는지는 `04_claim_verification.md`에 초록 수준으로 정리했습니다. 공식 코드(tensor2tensor)는 읽지 않았습니다. 코드와 테스트는 `minimal_impl.py`, `test_minimal_impl.py`에 있습니다.

## 자료

- [최소 구현](analysis/minimal_impl.py)
- [Attention Is All You Need (arXiv:1706.03762) 논문 분석](analysis/01_paper_analysis.md)
- [02. 계보와 이웃 연구 (Attention Is All You Need, arXiv:1706.03762)](analysis/02_prior_work.md)
- [03. 식 유도 검산과 최소 구현 (Attention Is All You Need, arXiv:1706.03762)](analysis/03_analysis.md)
- [04. 이후 문헌의 확인·수정·반박 (C1–C13)](analysis/04_claim_verification.md)
