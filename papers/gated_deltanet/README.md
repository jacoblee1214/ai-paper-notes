# Gated DeltaNet (arXiv:2412.06464) 분석 노트

Yang, Kautz, Hatamizadeh(ICLR 2025)의 *Gated Delta Networks: Improving Mamba2 with Delta Rule*을 구현 모드로 분석한 노트입니다. 게이트 델타 규칙 S_t = S_{t-1} alpha_t (I - beta_t k_t k_t^T) + beta_t v_t k_t^T를 순환형과 감쇠를 얹은 WY 청크형(3.3절)으로 PyTorch에 짜고(CPU, pytest 82개), DeltaNet, Mamba2 꼴, 논문 블록과 함께 무작위 초기화로 순전파 성질을 확인했습니다. **학습하지 않았고** 사전학습 가중치나 데이터를 쓰지 않았습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다. 공식 코드(`NVlabs/GatedDeltaNet`, NVIDIA Source Code License-NC)는 읽기만 했고 이 폴더에 넣지 않았습니다.

## 결과 요약

- 순환형 = 청크형: float64에서 출력 6e-16 - 1.8e-15, 상태 3e-16 - 1.1e-15(T = 64-512, 청크 1-64). float32 2.4e-7 - 8.3e-7. alpha = 1이면 DeltaNet(1.1e-15), beta = 0이면 상태 = gamma_t S_0, 직교 키에서 Mamba2 꼴과 같습니다(2.2e-16).
- 델타 규칙은 L(S) = 1/2 ||Sk - v||^2의 SGD 한 스텝, 게이트 델타 규칙은 "감쇠 후 SGD"이고 논문 표 1 목적의 정류점이 식 (10)입니다(autograd, 기울기 < 1e-12).
- v3 3.3절의 청크 출력 식에는 감쇠 마스크 Gamma가 빠져 있습니다(v1 식 (12)에는 있음). 빼면 alpha_min = 0.99에서 0.32 어긋납니다.
- 전이 행렬 alpha(I - beta k k^T): ||k|| = 1이면 고유값 alpha(d-1개)와 alpha(1-beta), beta in [0, 2]에서 ||A|| <= alpha. 정규화하지 않은 키는 팽창합니다.
- 표 3의 Gated DeltaNet 대 Mamba2 평균 정확도 +0.43은 항목 표본 오차(문항 수 가정)로 z 0.83입니다. 표 5의 Avg 열은 14항목 단순 평균과 맞지 않습니다(최대 0.62). S-NIAH-1에서는 DeltaNet이 더 낫습니다.
- 순환형과 청크형의 autograd 기울기(q, k, v, alpha, beta, S_0)도 float64에서 1.6e-15 이하로 같습니다. 3.3절 인쇄본(Gamma 누락)은 기울기도 틀립니다.
- 공식 config 산술: 1.3B는 약 1.31B, 상태가 KV 캐시보다 작아지는 길이 96-150토큰. 1.3B 구성의 헤드 차원은 128이 아니라 200 / 400입니다. 순환 FLOPs는 Mamba2 꼴의 약 1.4배이고 청크 알고리즘은 FLOPs로는 순환보다 적지 않습니다.
- 이후 하이브리드 모델 config(Qwen3-Next, Qwen3.5, Olmo-Hybrid, Kimi Linear)는 모두 선형 : 전역 = 3 : 1 근처이고, 128K 이상에서 총 캐시는 전역 층만 있는 같은 깊이 모델의 25-26%로 수렴합니다. 손익분기 길이는 GQA, MLA 때문에 72-910토큰으로 갈립니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석과 불일치 I1-I4, 계보, 식 검산·산술·표 재계산, 이후 문헌 C1-C12와 공식 코드 정적 대조 D1-D8 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 82개 |
| `analysis/run_checks.py`, `results.json` | 오차, 스펙트럼, 공식 config 산술, FLOPs, 표 재계산과 z 검정 |
| `analysis/config_table.py`, `config_table_results.json` | Qwen3-Next, Qwen3.5, Olmo-Hybrid, Kimi Linear의 config.json 값으로 계산한 층당 상태, KV, 손익분기 길이 |

## 재실행

```bash
pip install torch numpy pytest
python3 -m pytest analysis/test_minimal_impl.py -q
cd analysis
python3 run_checks.py
```

## 출처와 라이선스

- 논문: arXiv 2412.06464v3, CC BY 4.0, ICLR 2025 포스터. 이 노트에는 논문 그림을 넣지 않았습니다.
- 공식 코드는 NVIDIA Source Code License-NC(비상업적 연구·평가)이며 복사하거나 실행하지 않았습니다. 이 폴더의 구현은 논문 식과 Fig. 1을 보고 직접 짰습니다.
