---
title: "Gated DeltaNet-2의 지우기·쓰기 분리: 식은 맞고, 논문이 다루지 않은 전이 행렬의 팽창이 있습니다"
date: 2026-12-27
venue: "NeurIPS 2026 포스터"
venue_note: "NeurIPS 2026 공식 목록(neurips.cc/static/virtual/data/neurips-2026-orals-posters.json, 2026-12-27 확인)에서 제목과 저자 3명이 일치하고 Accept (poster)(neurips.cc/virtual/2026/poster/148191)로 표시됩니다."
tags: [선형 attention, 델타 규칙, 하이브리드, 상태 공간 모델, 검증 모드]
paper: "Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention (arXiv:2605.22791)"
code: "https://github.com/NVlabs/GatedDeltaNet-2"
summary: "Hatamizadeh, Choi, Kautz는 델타 규칙 선형 attention의 편집 강도 스칼라 β를 키 쪽 erase 게이트와 값 쪽 write 게이트로 분리하고 KDA, Gated DeltaNet로 환원하는 순환식과 청크 알고리즘을 제안합니다. 식과 청크 알고리즘은 float64에서 1e-15로 맞고, 채널별 erase 게이트가 만드는 전이 행렬의 팽창(최대 특이값 2/√3)과 공식 코드의 beta_guard는 논문에 없습니다. 표 2-6은 거의 단일 실행이라 평균 우위는 표본 오차 근처이고, 세 시드 비교(부록 G)와 델타 보정 대조는 단단합니다."
---

# Gated DeltaNet-2의 지우기·쓰기 분리

*Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention*(Hatamizadeh, Choi, Kautz, NeurIPS 2026)은 델타 규칙 선형 attention의 갱신에서 스칼라 β 하나가 맡던 두 일, 곧 옛 내용을 얼마나 지울지(키 쪽)와 새 값을 얼마나 쓸지(값 쪽)를 채널별 erase 게이트 b_t와 write 게이트 w_t로 나눕니다. 공식 코드는 정적으로만 읽었고(Triton·CUDA가 필요해 실행하지 않았습니다) 논문의 식과 표를 작은 무작위 텐서(차원 ≤ 128, 길이 ≤ 512, float64, CPU)로 다시 계산했습니다. 학습, 모델 추론, 합성 시뮬레이션은 하지 않았습니다. 논문이 CC BY-SA 4.0이라 도식과 차트인 논문 그림 1, 2는 출처와 라이선스를 적어 넣었고, 나머지 그림은 직접 그린 것입니다.

## 갱신식

S_t = (I − k_t(b_t⊙k_t)ᵀ) D_t S_{t−1} + k_t(w_t⊙v_t)ᵀ (식 10). b_t = β_t·1, w_t = β_t·1이면 KDA, 감쇠 D_t도 스칼라이면 Gated DeltaNet입니다. 묶은 게이트에서 순환식이 따로 구현한 KDA(식 7)와 Gated DeltaNet(식 6)과 2e-15 안에서 같습니다.

## 식은 맞습니다

식 (9)와 (10)은 같고, 식 (9)는 식 (13)의 유일한 극소입니다(정류점 2e-16). 청크 WY 알고리즘(식 18–25)은 7개 설정(d_k ≠ d_v, 짧은 마지막 청크, 청크 하나, erase 범위 [0, 2] 포함)에서 순환식과 1.4e-15 안에서 같습니다.

다만 논문의 정규화(k̄ = γ^{-1}⊙k)는 유도용이고, 공식 커널은 상대 감쇠 exp(G_r − G_s)를 씁니다. γ^{-1}를 직접 만들면 한 채널의 64토큰 누적 감쇠가 88.7을 넘을 때 float32에서 넘치고(코드 초기화의 최악이 102.4), 상대 감쇠 형식은 같은 입력에서 유한합니다.

![하이브리드와 블록 도식](images/paper_fig1.png)

*출처: Gated DeltaNet-2 (arXiv:2605.22791 v2) 그림 1, CC BY-SA 4.0.*

![순환식 = 청크식과 float32 점검](images/own_equiv.png)

*직접 그린 그래프. 왼쪽: 순환식 대비 청크식 오차(float64). 오른쪽: γ^{-1}를 직접 만드는 식의 float32 넘침.*

## 논문이 다루지 않은 것: 전이 행렬의 팽창

b가 채널마다 다르면 한 걸음 전이 N = I − k(b⊙k)ᵀ가 대칭이 아닙니다. ‖k‖ = 1에서 d − 2개의 특이값은 1이고 나머지 둘은 σ₁σ₂ = |1−a|, σ₁² + σ₂² = 2 − 2a + ν(a = Σbk², ν = Σb²k²)입니다. 따라서 σ₁ = (√ν + √(ν + 4(1−a)))/2이고 σ₁ ≤ 1 ⇔ ν ≤ a²인데, 코시-슈바르츠로 b가 k의 지지 위에서 상수일 때만 성립합니다. 묶인 b(KDA)는 σ₁ = 1이고 채널별 b는 σ₁ > 1입니다. 고유값은 {1, 1−a}라 스펙트럼 반지름은 1 이하지만 비정규라 놈이 커질 수 있습니다. b ∈ {0, 1}에서 b = 1인 채널이 k의 질량 1/3을 가질 때 최악이고 σ₁ = 2/√3 ≈ 1.155입니다.

![전이 행렬의 팽창](images/own_sigma.png)

*직접 그린 그래프. b ∈ {0,1}일 때 I − k(b⊙k)ᵀ의 최대 특이값.*

공식 코드에는 이를 막는 `beta_guard`가 있고 기본으로 켜져 있습니다. 논문에는 이 장치가 없습니다. 커널 수식을 numpy로 옮겨 적어 확인하면 판정식 r² ≤ r²_crit이 σ₁ ≤ 1/α_max(α_max는 가장 약한 채널의 감쇠)와 정확히 같고(2,000행에서 불일치 0), 수축이 a를 보존해 고유값 1−a를 유지하며(음의 고유값 변형이 쓰는 반사 방향이 그대로), 가드 후 놈이 1을 넘는 행이 없습니다(erase 범위 [0, 2]도 같음). 논문 실험이 가드를 켠 채 돌았는지는 논문이 말하지 않습니다. 이후 문헌 둘(KDA+, Flash-GDN2, 초록 수준)이 같은 현상을 학습 불안정의 원인으로 보고합니다.

## "1.3B"는 비임베딩 파라미터입니다

공식 config 주석의 총 파라미터 1,302,638,112를 층 구성(랭크 128 2층의 감쇠·출력 게이트 포함)에서 세면 정확히 같은 값이 나오고, 임베딩과 비공유 lm_head를 더하면 1.450B입니다. 같은 차원의 KDA보다 층당 +9.4M 파라미터(총 +13%)를 가지는데, "파라미터 일치"의 방법과 KDA 설정은 공개되지 않았습니다. 동봉된 학습 설정은 1024 × 4096 = 4.19M 토큰/스텝으로 논문의 0.5M과 다릅니다(코드 해석, 실행 없음).

## 표는 대부분 단일 실행입니다

- 표 2의 평균 정확도 우위는 재귀형에서 +0.72(Mamba-3 MIMO)–+1.04(Gated DeltaNet)이고, 벤치마크 문항 수(가정치) 기준 항목 표본 오차로 z 1.3–1.9입니다. 시드 반복이 없습니다.
- 표 3 재귀형의 MK-NIAH-1과 S-NIAH-3 2K는 표본 오차 밖(z 2.3–7.2)이지만, S-NIAH-3 4K는 Gated DeltaNet이 60.6 대 31.8로 훨씬 좋습니다(본문이 말하지 않음). 하이브리드의 간섭 칸 8개는 모두 |z| < 1이고, 같은 모델의 하이브리드는 재귀형보다 S-NIAH-1 4K에서 45점 낮습니다(55.2 대 100.0).
- 표 5(31.6B)의 KDA 대비 전체 +1.42는 z ≈ 1.5이고 이득이 GSM8K(+4.62)에 모여 있습니다.

![H100 학습 처리량](images/paper_fig2.png)

*출처: Gated DeltaNet-2 (arXiv:2605.22791 v2) 그림 2, CC BY-SA 4.0. 값 표가 없는 차트입니다.*

![표 3의 표본 오차](images/own_niah.png)

*직접 그린 그래프. 표 3에서 Gated DeltaNet-2와 같은 칸의 최고 다른 모델의 차이(칸당 n = 500 가정).*

반면 단단한 근거도 있습니다. 부록 G는 RWKV-7, FG²-GDN+와 세 시드로 비교하고 Welch t가 7.6–18입니다(두 모델은 저자의 재구현). 델타 보정을 뺀 대조(식 29)는 S-NIAH-2 4K +7.6(z 3.9), S-NIAH-3 2K +17.7(z 7.3)로 표본 오차 밖입니다. 음의 고유값 범위(erase를 [0, 2])는 순열 상태 추적 S3에서 74.2 ± 1.8 대 KDA 52.4 ± 2.2입니다. 독립 게이트가 이득의 원인이라는 표 S.2는 Common +0.25(시드 sd의 2.5배)이고 NIAH 칸이 z 0.7–2.2라 약합니다.

## 인용할 때

- 인용 가능: 두 게이트 분리가 KDA와 Gated DeltaNet를 포함한다는 것(식 10), 청크 WY 알고리즘이 순환식과 같다는 것, 세 시드 기준 RWKV-7·FG²-GDN+ 대비 우위, 델타 보정의 필요성.
- 단서를 붙일 것: 평균 정확도 1위(단일 실행), 장문 검색 우위(재귀형 일부 칸), 파라미터 일치 아래의 우위, 규모에서의 우위(한 번 학습), 속도(그림 2는 값 표가 없고 표 S.5는 "modeled").

자세한 계산과 검산 스크립트는 이 논문의 분석 노트(`analysis/03_analysis.md`, `04_code_verification.md`, `gdn2_checks.py`)에 있습니다.

## 자료

- [통합 리포트(HTML)](report/report_public.html)
- [01. 논문 분석: Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention](analysis/01_paper_analysis.md)
- [02. 계보, 구성 요소의 출처, 자료](analysis/02_prior_work.md)
- [03. 식 유도 검산, 코드 정적 대조의 수치 확인, 표 재계산](analysis/03_analysis.md)
- [04. 코드 대조 (D1–D13)와 주장 검증 (C1–C17)](analysis/04_code_verification.md)
