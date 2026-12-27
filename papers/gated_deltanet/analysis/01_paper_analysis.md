# 01. 논문 분석: Gated Delta Networks: Improving Mamba2 with Delta Rule (arXiv:2412.06464)

분석 판은 arXiv v3(2025-03-06, ICLR 2025 camera ready, 최신)입니다. 저자는 Songlin Yang(MIT CSAIL), Jan Kautz, Ali Hatamizadeh(NVIDIA)이고 제목은 arXiv API로 확인했습니다(2026-12-27). 분석은 구현 모드입니다. 식 유도와 순전파 성질은 직접 짠 최소 구현으로 확인했고(`03`), 학습과 평가는 재현하지 않았습니다.

## 1. 한 줄 요약

선형 attention의 상태 S ∈ R^{d_v × d_k}를 갱신하는 두 방법, Mamba2의 **스칼라 감쇠 α_t**(모든 연상을 같은 비율로 잊기)와 DeltaNet의 **델타 규칙 β_t**(현재 키에 묶인 옛 값을 새 값으로 바꿔 쓰기)를 한 식으로 합쳤습니다.

> S_t = S_{t-1} α_t (I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ,  o_t = S_t q_t   (식 10)

그리고 DeltaNet의 WY 청크 알고리즘(Yang et al. 2024b)에 감쇠를 얹어 행렬곱 중심의 학습 알고리즘(3.3절)을 만들고, 1.3B·100B 토큰 비교에서 Mamba2와 DeltaNet을 앞서며, 슬라이딩 윈도 attention(SWA)이나 Mamba2와 섞은 하이브리드 H1, H2가 더 좋다고 보고합니다.

## 2. 문제와 동기 (1절, 2절, 3.2절)

- 선형 Transformer는 외적 연상 기억이라 서로 직교인 키-값 쌍을 d_k개까지만 저장합니다. 길이가 d_k를 넘으면 "기억 충돌"이 불가피하고 정확한 검색이 어렵습니다(1절, Schlag et al. 2021a 인용).
- Mamba2는 S_t = α_t S_{t-1} + v_t k_tᵀ로 모든 연상을 같은 비율로 잊습니다. 특정 연상만 잊을 수 없습니다.
- DeltaNet은 한 키의 옛 값만 새 값으로 바꾸지만 한꺼번에 비우는 수단이 없어 문맥이 바뀔 때 불리합니다.
- 관찰(3.2절, 표 2): S-NIAH-1(반복 합성 문맥)에서는 감쇠가 기억 유지를 해치고(Mamba2는 4K에서 65.4, 8K에서 30.4), S-NIAH-2·3(실제 에세이 문맥)에서는 비움이 없는 DeltaNet이 길이가 늘수록 무너지며(S-NIAH-2 4K 18.6), 값이 UUID가 되는 S-NIAH-3에서는 델타 규칙이 도움이 됩니다. 이 세 관찰이 "두 장치는 상보적"이라는 동기입니다.

## 3. 방법

### 3.1 배경 식 (2절)

- 선형 attention: S_t = S_{t-1} + v_t k_tᵀ, o_t = S_t q_t, 병렬형 O = (QKᵀ ⊙ M)V.
- Mamba2: S_t = α_t S_{t-1} + v_t k_tᵀ, γ_j = Π α_i, 병렬형 O = ((QKᵀ) ⊙ Γ)V, Γ_ij = γ_i/γ_j(i ≥ j). 청크형은 식 (1)과 식 (2)의 "첫 위치로 감쇠(←), 마지막 위치로 감쇠(→)" 표기.
- DeltaNet(2.2절): S_t = S_{t-1}(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ. 일반화 Householder 전이. 청크형은 식 (3)–(9): P = I − Σ w kᵀ(식 4), H = Σ u kᵀ(식 5), T = [I + strictLower(diag(β)KKᵀ)]⁻¹ diag(β)(식 6), W = TK, U = TV(식 7), S_{[t+1]} = S_{[t]} + (U − W S_{[t]}ᵀ)ᵀ K(식 8), O_{[t]} = Q S_{[t]}ᵀ + (QKᵀ ⊙ M)(U − W S_{[t]}ᵀ)(식 9). 각주 2는 β ∈ (0, 2)로 넓히면 음의 고유값이 생겨 상태 추적을 연다고 적습니다.

### 3.2 제안: 게이트 델타 규칙 (3.1절)

- 식 (10): S_t = S_{t-1}(α_t(I − β_t k_t k_tᵀ)) + β_t v_t k_tᵀ. α_t ∈ (0, 1)은 상태 감쇠, β_t는 쓰기 강도. α → 0이면 한 번에 비우고 α → 1이면 순수 델타 규칙입니다.
- 온라인 학습 해석(표 1, Liu et al. 2024의 틀): Gated DeltaNet의 목적 ‖S_t − α_t S_{t-1}‖²_F − 2⟨S_t k_t, β_t(v_t − α_t S_{t-1} k_t)⟩의 정류점이 식 (10)입니다. 델타 규칙은 L(S) = ½‖S k − v‖²에 대한 한 스텝 SGD(St+1 = St − β ∇L), 게이트 델타 규칙은 여기에 **적응형 weight decay α_t**를 더한 것으로 읽습니다.
- 확인: 정류점과 SGD 해석은 `03` §1에서 autograd로 확인했습니다.

### 3.3 알고리즘: 청크 병렬 (3.3절, 부록 A)

- 청크 안에서 S^r_{[t]} = S_{[t]} F^r + G^r. F^r = γ^r P^r(감쇠 있는 일반화 Householder 곱), G^r = Σ_i (γ^r/γ^i) ũ^i k^iᵀ, ũ^r = β^r(v^r − Σ_{i<r} ũ^i (γ^r/γ^i)(k^iᵀ k^r)).
- 행렬형: Ũ = [I + strictLower(diag(β)(Γ ⊙ KKᵀ))]⁻¹ diag(β) V. W는 감쇠 없는 WY(식 4, 6, 7)와 같고 ←W = γ W로 감쇠를 얹습니다.
- 청크 상태 갱신: S_{[t+1]} = →S_{[t]} + (Ũ − ←W S_{[t]}ᵀ)ᵀ →K, 출력 O_{[t]} = ←Q S_{[t]}ᵀ + (…)(Ũ − ←W S_{[t]}ᵀ). 감쇠는 곱셈만 더하고 행렬곱 구조는 그대로입니다("Remark on speed", v1).
- 부록 A는 S_t = Σ (γ_t/γ_i) u_i k_iᵀ를 귀납법으로 증명합니다(첫 청크만).
- **인쇄상 문제:** v3의 3.3절 출력 식은 청크 안 항에서 Γ가 빠져 있습니다(`01` §7 I1, `03` §3에서 수치로 확인).

### 3.4 블록과 하이브리드 (3.4절, 그림 1)

- 블록: q, k, v는 선형 사영 → 짧은 합성곱 → SiLU, q·k는 L2 정규화(안정성), α·β는 선형 사영만(각주 4: α는 Mamba2 매개변수화), 출력은 정규화와 게이트(Sun et al. 2023a) 뒤 출력 사영. Llama 거시 구조(토큰 혼합 + SwiGLU MLP).
- 하이브리드: **H1** = Gated DeltaNet + SWA 교대, **H2** = Mamba2 + Gated DeltaNet + SWA 반복(그림 1, 표 S.2의 순서 절제로 선택).

## 4. 실험 (4절, 부록 B)

설정: 1.3B 파라미터, FineWeb-Edu 100B 토큰, Llama2 토크나이저(어휘 32,000), AdamW 최대 학습률 4e-4, weight decay 0.1, 기울기 클리핑 1.0, 코사인 스케줄(워밍업 1B 토큰), 배치 0.5M 토큰, 학습 길이 4K, Samba와 H1·H2는 윈도 2K. 기준선: RetNet, HGRN2, Mamba, Mamba2, DeltaNet, Samba, Transformer++.

| 표 | 내용 | 핵심 수치 |
|---|---|---|
| 표 2 | S-NIAH-1, 2는 1K–8K, S-NIAH-3은 1K–4K, 1.3B | Gated DeltaNet: S-NIAH-2 4K 92.2(Mamba2 56.2, DeltaNet 18.6), S-NIAH-3 2K 84.2, 단 S-NIAH-1 2K는 88.4(DeltaNet 96.8, Mamba2 98.8) |
| 표 3 | 언어 모델링 ppl과 상식 추론 8개 정확도 | Gated DeltaNet Avg 55.32(Mamba2 54.89, DeltaNet 52.14), H1 56.40, H2 56.18, Wiki ppl 16.42(Mamba2 16.56) |
| 표 4 | 실제 문서 검색 6과제(입력 2K 절단) | Gated DeltaNet Avg 30.6(Mamba2 29.8, DeltaNet 26.2), Transformer++ 37.0, H2 40.1 |
| 그림 2 | 길이 외삽 ppl, 6개 긴 벤치마크, 20K까지 | "RNN 중 가장 낮은 ppl", 결과 혼재라고 본문이 인정(값 표 없음) |
| 표 5 | LongBench 14과제 | Gated DeltaNet Avg 16.6(Mamba2 13.5), H1 17.8, H2 18.4, Transformer++ 11.0 |
| 그림 3 | 단일 H100 학습 처리량(2K×16 … 16K×2) | "Gated DeltaNet은 DeltaNet과 사실상 같고 Mamba2보다 2–3K tokens/s 느림"(값 표 없음) |
| 표 S.1 | 400M·15B 토큰 블록 절제 | naive 델타 규칙은 Avg-PPL 30.87(기본 27.35), Avg-Acc 45.12(47.26). 합성곱·출력 게이트 제거도 악화 |
| 표 S.2 | 500M·15B 하이브리드 순서 절제 | Mamba2 + Gated DeltaNet + SWA가 Avg 48.73으로 최고 |

## 5. 한계

논문이 인정한 것:
- 전체 attention 대비 검색(표 4)은 순수 선형 모델이 크게 뒤집니다(Transformer++ 37.0 대 30.6). 하이브리드가 보완합니다.
- 길이 외삽은 "혼재된 결과"(4절).
- 상태 추적을 위한 음의 고유값(각주 2, 5절)과 Householder 곱(DeltaProduct)은 "적용할 수 있다"고만 적고 실험하지 않았습니다.

우리가 본 것(`03`, `04`):
- 평균 정확도 우위는 단일 실행입니다(시드 없음). Gated DeltaNet 대 Mamba2의 +0.43은 항목 표본 오차(우리 가정 n)로 z 0.83입니다(`03` §6).
- S-NIAH-1에서는 감쇠가 오히려 불리합니다(2K 88.4 대 DeltaNet 96.8, 4K 91.4 대 99.0. 칸당 n = 500이라는 가정에서 z −5.1, −5.7). 논문도 "Decay hurts memory retention"이라고 적습니다.
- 표 5 Avg 열이 14개 항목의 단순 평균과 맞지 않습니다(`01` §7 I3).
- 처리량은 그림뿐이고 값 표가 없습니다. 1.3B 구성(헤드 차원, expand 비율)과 모델 구성은 논문에 없고 공식 config에서 읽어야 합니다(`04` D3, D4).
- 파라미터 수 일치 조건은 논문에 서술이 없습니다. 공식 1.3B config의 산술은 `03` §5입니다.

## 6. 판본 차이 (v1 2024-12-09, v2, v3 2025-03-06)

arXiv에서 v1, v2, v3를 받아 `pdftotext`로 비교했습니다(표 수치는 읽어 확인, 식은 눈으로 대조).

- **표 수치는 모두 같습니다**(표 3, 4, 5의 Gated DeltaNet, H1, H2 줄과 S-NIAH 표를 v1·v2·v3에서 대조).
- v1은 2.1절이 "선형 attention과 청크형", 2.2절이 Mamba2, 2.3절이 DeltaNet이고 3.3절이 하이브리드입니다. v3는 3.2절에 **S-NIAH 사례 연구**를 새로 넣고(표 2로 이동), 3.1절에 온라인 학습 틀(표 1)과 weight decay 해석을 서술했습니다. v1에도 Longhorn 비교 각주는 있었습니다.
- v1의 S-NIAH 서술은 "Gated DeltaNet은 감쇠가 정보를 버려 약간 낮다"였고 v3는 "감쇠가 기억 유지를 해친다, 비움은 필터링을 돕는다, 델타 규칙은 기억에 도움이 된다"의 세 관찰로 재구성했습니다.
- v1 식 (12)는 청크 안 항에 **Γ[t]를 포함**했는데 v3 3.3절 출력 식에는 Γ가 없습니다. 재구성 중 빠진 것으로 보입니다(I1).
- v1 텍스트에서 RWKV-7과 Titans 언급은 찾지 못했고(grep) v3 5절에는 있습니다. Grazzi et al.의 음의 고유값 언급은 v1 5절에도 있었고, β ∈ (0, 2)를 적은 각주 2는 v1에서 찾지 못했습니다.
- v3 PDF 첫 쪽에 "Published as a conference paper at ICLR 2025"가 있고 arXiv comment도 "ICLR 2025 camera ready"입니다. 학회 판본을 따로 받아 대조하지는 않았습니다.

## 7. 논문 안의 불일치와 인쇄 문제 (I1–I4)

| ID | 위치 | 내용 | 근거와 영향 |
|---|---|---|---|
| I1 | v3 3.3절 출력 식 | O_{[t]} = ←Q S_{[t]}ᵀ + (Q Kᵀ ⊙ M) (Ũ − ←W S_{[t]}ᵀ)에서 **Γ가 빠짐**. 올바른 식은 (QKᵀ ⊙ Γ ⊙ M)이어야 하며 v1 식 (12)에는 (QKᵀ ⊙ Γ)로 있었음 | 우리 청크 구현에서 Γ를 빼면 α_min = 0.99에서도 오차 0.32(출력 크기 2.4), α = 1이면 0(`03` §3, `results.json` printed_formula_without_gamma). HF Qwen3-Next의 청크 참조 구현은 `intra_chunk_attn = (q kᵀ) * pairwise_decay`로 Γ를 곱한다(`04` D5). 오타이며 알고리즘의 오류는 아님 |
| I2 | 부록 B.1과 표 2 | 부록은 S-NIAH-3을 "word-based needle in haystack", 표 2와 3.2절은 "uuid in haystack" | v1 표 제목은 "word in haystack". 같은 과제의 이름이 판 사이에 바뀜. 결과 수치는 같음 |
| I3 | 표 5의 Avg 열 | 14과제 단순 평균과 맞지 않음. 인쇄 − 재계산: RetNet −0.14, HGRN2 +0.22, Mamba +0.25, DeltaNet +0.04, Mamba2 +0.16, Gated DeltaNet −0.06, Transformer++ +0.12, Samba −0.46, H1 −0.24, H2 −0.62 | 표본 수 가중이나 범주 평균으로도 맞지 않음(`03` §6). 상위 4개 모델과 꼴찌의 순위는 단순 평균과 같음. 표 3의 H1 Avg도 인쇄 56.40, 재계산 56.46(0.06, 반올림으로 설명되지 않음). 표 4는 모두 0.05 이내 |
| I4 | 4절 "Common-sense reasoning" | "400M과 1.3B 모델의 ppl과 정확도"를 표 3에 제시한다고 쓰지만 표 3에는 1.3B 행만 있음. 400M의 비교표는 본문·부록에 없음(표 S.1, S.2는 절제) | v1에도 같은 문장. 400M 결과는 인용할 수 없음 |

## 8. 이 논문이 새로 하는 일과 하지 않는 일

- **새로 하는 것:** (a) 스칼라 감쇠 α_t와 델타 규칙을 곱 꼴로 합친 식 (10), (b) 감쇠를 WY 청크 알고리즘에 얹는 법(3.3절, 부록 A), (c) 상보성을 보이는 S-NIAH 사례 연구, (d) H1·H2 하이브리드 구성.
- **하지 않는 것(후속이 채움):** 채널별 감쇠(GLA, KDA), 지우기와 쓰기의 분리(GDN-2, RWKV-7), β의 음의 범위와 상태 추적(Grazzi, DeltaProduct), 표현력의 이론적 한계(201, `../hybrid_expressiveness/`), 시드 분산 보고.
