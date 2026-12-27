---
title: "Small-scale proxies for large-scale Transformer training instabilities 다시 계산해 보기: LR sensitivity는 맞고, 절댓값과 단일 실행이 문제입니다"
date: 2026-12-03
venue: "ICLR 2024 (구두)"
venue_note: "ICLR 2024 공식 목록(iclr.cc/static/virtual/data/iclr-2024-orals-posters.json, 2026-12-03 내려받음)에서 제목으로 찾아 Accept (oral)을 확인했습니다. https://iclr.cc/virtual/2024/oral/19743"
tags: [학습 안정성, attention logit, qk-layernorm, z-loss, 학습률 민감도, 검증]
paper: "Small-scale proxies for large-scale Transformer training instabilities (arXiv:2309.14322)"
code: "https://github.com/google-deepmind/nanodo"
summary: "큰 Transformer의 학습 불안정(attention logit 성장, 출력 logit 발산)을 작은 모델의 학습률 대 손실 곡선으로 재현하고 qk-layernorm과 z-loss로 막는다는 논문입니다. 그림을 PDF 벡터에서 읽어 LR sensitivity를 다시 계산하니 정의대로 7개 크기에서 0.2~2.3% 이내로 맞지만, qk-layernorm이 없는 쪽의 절댓값은 재계산할 수 없고, 그림 9의 발산 예측은 한 건이며, 모든 곡선이 한 번 실행입니다. 공개 코드에는 qk-layernorm과 z-loss가 없습니다."
---

# Small-scale proxies for large-scale Transformer training instabilities 다시 계산해 보기

Google DeepMind의 이 논문(arXiv:2309.14322, ICLR 2024 구두)은 큰 Transformer에서만 나타난다고 알려진 두 학습 불안정, 곧 attention logit이 커져서 softmax가 한 위치로 몰리는 현상과 출력 logit이 log 확률에서 멀어지는 현상을 9.4M~1.2B 모델에서도 높은 학습률로 재현합니다. 그리고 큰 모델에서 쓰던 처방인 qk-layernorm과 z-loss가 작은 모델에서도 듣는지, warm-up, weight decay, μParam이 학습률 민감도(LR sensitivity)를 어떻게 바꾸는지 봅니다. 학습은 하지 않고, 식을 검산하고, 무작위 초기화한 작은 모듈에 순전파·역전파를 한 번 돌리고, PDF 벡터에서 그림의 점을 읽어 다시 계산하고, 공개 코드를 정적으로 읽었습니다.

## 맞는 것

- **LR sensitivity 정의.** 학습률 격자 7개에서 min(ℓ, ℓ₀) − ℓ*의 평균입니다. 그림 1 위 패널의 점을 읽어 정의대로 계산한 값이 아래 패널의 값과 qk-layernorm 있는 7개 크기에서 0.2~2.3% 이내로 일치합니다. S는 크기의 약 0.23제곱으로 늘어 128배 크기에서 3배(0.0177 → 0.0538)입니다.
- **logit은 가중치 RMS의 제곱으로 큽니다.** q, k 가중치를 s배 하면 logit이 s²배이고(수치 기울기 2.000), 무작위 초기화에서 가중치가 4배만 되어도 정규화 softmax 엔트로피가 0.895에서 0.064로 무너집니다. qk-layernorm은 logit을 γ_qγ_k√d_h 이하로 묶습니다(배율 1~256에서 최대 logit 4.148로 불변). 다만 이는 문제를 γ의 성장으로 옮깁니다.
- **z-loss.** 기울기 (p − onehot) + 2c·log Z·p가 autograd와 1e-16 수준으로 일치합니다. 교차 엔트로피의 기울기는 모든 로짓을 같이 옮기는 방향에서 정확히 0이라, 그 방향에 힘을 주는 것은 z-loss와 weight decay뿐입니다.
- **layernorm 기울기와 AdamW ε.** 입력을 s배 하면 layernorm 기울기가 1/s배가 되고, 일정한 기울기 g에서 AdamW 갱신은 g/(g+ε)입니다. 기울기 RMS가 ε과 같아지면 갱신이 절반으로 줄어듭니다.

## 달라 보이거나 확인할 수 없는 것

- **qk-layernorm이 없는 쪽의 S 절댓값.** ℓ₀와 발산한 점의 처리가 논문에 없습니다. 그림에서 위로 잘려 보이지 않는 점들의 평균 손실을 역산하면 5.6~6.6으로, 초기 손실 ln 32101 = 10.4보다 훨씬 작습니다. 따라서 없음 대 있음의 비(약 24~29배)는 이 가정에 의존합니다.
- **"세 자릿수 학습률에서 안정"은 가장 큰 모델의 상단에서 이미 가장자리입니다.** 1.2B는 LR 3e-1에서 최적 손실보다 0.17 나빠집니다. 없는 쪽은 크기가 500배 커지는 동안 무너지는 LR이 1e-1에서 3e-2로 3.3배 내려갑니다.
- **그림 9의 발산 예측은 한 건입니다.** 최대 attention logit에 2차식을 맞춰 4.8B를 외삽하면 5.7e4, 실측은 1.2e5(로그로 0.31 차이)이고 1차 외삽도 1.2e4로 1e4를 넘어 같은 결론입니다. 발산한 점의 최소 logit은 6.6e4, 안정 점의 최대는 4.1e3이라 1e4는 그 사이 어디에 둬도 분류가 같은 값입니다. 이미 발산해 포화한 LR 칸에서는 2차 외삽이 무의미합니다.
- **그림 10의 κ.** g(z) = κ·z/RMS(z)를 q와 k 둘 다에 적용하면 logit의 표준편차는 κ이 아니라 κ²입니다("최대 logit ≈ κ"와 맞으려면 한쪽에만 적용해야 함). 코드가 없어 어느 쪽인지 확인할 수 없습니다.
- **weight decay 비교는 교락되어 있습니다.** 분리(1e-4)와 결합(0.1)은 η = 1e-3에서만 단계당 감쇠율이 같고, η = 0.3에서는 결합이 300배 셉니다. 그림 6의 기준선은 같은 기본 설정의 그림 1과 최대 11% 다릅니다.
- **모든 곡선이 한 번 실행입니다.** 논문 어느 그림에도 시드 반복이나 오차 막대가 없습니다.
- **공개 코드와 다릅니다.** NanoDO에는 qk-layernorm, z-loss, RoPE가 없고 기본 설정(데이터, β₂, ε, warm-up, 위치 임베딩)이 논문과 다릅니다. 분리 weight decay 옵션은 논문 식과 일치합니다.

## 인용할 때

- 안전한 것: LR sensitivity의 정의와 그림 1 값, qk-layernorm과 z-loss의 효과(언어 모델 규모, 한 번 실행 단서), logit과 가중치 RMS 제곱의 관계, ε과 갱신 크기의 관계.
- 단서: 모든 곡선 한 번 실행, 범위 끝의 상태, 그림 9는 n = 1.
- 인용하면 약한 것: 없는 쪽의 S 절댓값, 공개 코드로 논문 수치를 재현했다는 서술, 불안정 LR 값을 다른 영역에 옮기는 것.

계산 과정은 함께 올린 분석 문서와 스크립트에 있습니다(`instability_checks.py`, `digitize_fig1.py`, `lr_sensitivity_recompute.py`, `digitize_fig9.py`, `digitize_bottom_panels.py`).

## 자료

- [통합 리포트(HTML)](report/report_public.html)
- [01. 논문 분석: Small-scale proxies for large-scale Transformer training instabilities (arXiv:2309.14322)](analysis/01_paper_analysis.md)
- [02. 선행 연구, 계보, 이후 논문과의 관계](analysis/02_prior_work.md)
- [03. 검산과 재계산](analysis/03_analysis.md)
- [04. 논문 ↔ 공식 코드 대조 (D1–D16)](analysis/04_code_verification.md)
