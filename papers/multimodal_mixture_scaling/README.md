# Scaling Laws for Multimodal Data Mixtures (arXiv:2610.14423) 분석 노트

Khandelwal, Tarun 외(Mila, EPFL, ETH, UW, NeurIPS 2026 스포트라이트)를 검증 모드로 분석한 노트입니다. 텍스트·비전·오디오 혼합 사전학습 MoE의 모달리티별 손실을 맞춘 식 10(모수 26개)을 저자가 공개한 손실 CSV 243런(CC BY 4.0)으로 직접 구현해 다시 적합하고, 식별성, 구성 요소 제거, 크기 외삽, 남겨 둔 3런, 짝 비교, 토큰별 손실 재적합, 반복 가치의 모델 비의존 추정, 본문 산술을 검증했습니다. 공식 코드는 없습니다. **모델 학습, 추론, 설치는 하지 않았습니다.** 논문은 CC BY 4.0이고 PDF에 회사 저작권 고지가 없어 도식·차트인 그림 1, 2, 3을 출처와 함께 넣었습니다. 원문 PDF와 손실 CSV는 넣지 않았습니다(arxiv.org/abs/2610.14423).

## 검증 결과 (요약)

- 식 10은 점 426개에서 RMSE_log 0.00535이고 한 크기를 뺀 보간 최대 오차 1.57–2.05%로 논문(1.25–2.31%)과 같은 범위입니다. 논문 표 4 계수에 A, B만 맞춰도 최대 2.18%(논문 2.16%)입니다.
- 모수는 식별이 약합니다. E를 논문 값으로 고정해도 RMSE가 5.6%만 늘고, 비용이 거의 같은 해가 4개이며, 야코비안 유효 방향이 26개 중 23개입니다. v_V→A는 합성 손실에서 +0.13±0.27, 토큰별 손실에서 −1.00입니다.
- 전이 항은 표본 안 AIC로만 유리하고 M6 외삽 4구간 모두 전이 제거가 같거나 낫습니다(논문 표 9의 R3, R4도 같음).
- 남겨 둔 3런의 CPT 텍스트 규약을 일곱 가지로 넓히면 최대 오차가 3.76–7.42%이고 1.1% 안은 5–7개입니다. 식 10의 변형(방향 용량, 공유 R*, 크기별 R*)은 표본 안 AIC로만 다르고 외삽 오차는 같습니다. Huber δ와 시작점에 따라 해가 표 4 근방(δ ≈ 1e-4)이나 E_text = 0인 해로 갑니다. 오디오 토큰 손실 네 가지는 v_V→A = −0.86 – −1.07이고 합성 손실의 +0.13은 텍스트 토큰이 섞인 interleaved 집합의 `lm_loss` 때문입니다.
- 짝 비교에서 어떤 데이터를 더해도 6개 크기 모두 손실이 오릅니다(오디오→비전 +0.86%, 비전→오디오 +1.62%).
- 논문 표 10의 1.1% 이내 예측은 5개(본문 6개). 15T 권고 혼합은 근동등 적합에서 텍스트 6.3–8.5T, 비전 1.35–2.18배, 오디오 8.7–14배로 흔들립니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 이 저장소 혼합 법칙 논문과의 비교, 자료 표 |
| `analysis/03_analysis.md` | 본문 산술, 재적합, 고정 시험, 구성 요소 제거, 외삽, 남겨 둔 런, 짝 비교, 권고 민감도 |
| `analysis/04_claim_verification.md` | 주장 검증 C1–C12, 불일치 D1–D7 |
| `analysis/mm_*.py`, `mm_*_results.json` | 식 10 구현, 검증 스크립트와 결과 |
| `analysis/make_figures.py` | 직접 그린 그래프 |
| `report/crop_figures.py`, `report/figures/` | 논문 그림 잘라내기(CC BY 4.0)와 그림 |

## 재실행

```bash
mkdir -p paper data
curl -L -o paper/paper.pdf https://arxiv.org/pdf/2610.14423
curl -L -o data/validation_results.csv https://huggingface.co/datasets/epfl-nlp/multimodal-scaling-laws/resolve/main/validation_results.csv
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 analysis/mm_fit_main.py && python3 analysis/mm_fit_profile.py
python3 analysis/mm_extrap.py extrap && python3 analysis/mm_extrap.py loso
python3 analysis/mm_heldout.py && python3 analysis/mm_robust.py && python3 analysis/mm_repeat.py && python3 analysis/mm_arith.py
python3 analysis/make_figures.py
```

각 실행은 CPU에서 수 초–1분이고 메모리는 최대 131 MB입니다(numpy, scipy, pandas, matplotlib 필요). `report/crop_figures.py`만 원문 PDF가 있어야 돕니다.

## 출처와 라이선스

논문과 손실 CSV는 CC BY 4.0입니다. 논문 그림(paper_fig*)은 원문에서 잘라낸 것이고 출처는 Khandelwal 외, arXiv:2610.14423(CC BY 4.0)입니다. 이 노트의 문장과 직접 그린 그래프, 스크립트는 분석 결과입니다. 결과 JSON은 CC BY 4.0 손실 CSV에서 계산한 파생 수치입니다.
