# Do We Need Adam? RLVR with SGD (arXiv:2602.07729) 분석 노트

Mukherjee 외(ICML 2026 구두)를 검증 모드로 분석한 노트입니다. 공식 코드 저장소(`SagnikMukherjee/sgd_adam_rlvr`)는 README만 있고 비어 있어 논문의 표·그림·식을 다시 계산했습니다. **모델 학습, 추론, 데이터·가중치 다운로드, 설치는 하지 않았습니다.** 논문은 CC0 1.0이라 차트인 논문 그림 2, 5, 6을 출처와 함께 넣었고 나머지 그림은 직접 그렸습니다. 원문 PDF는 넣지 않았습니다(arxiv.org/abs/2602.07729).

## 검증 결과 (요약)

- 표 2의 24행 Mean이 모두 맞습니다. 6구성 평균 차이(SGD-AdamW) +0.68, 구성별 문항 표본 오차 SE 2-3.4점, 시드·신뢰구간은 본문에 없습니다. 동등 한계 ±2점은 짝 상관 0.8에서만 통과합니다. 표 6 AdamW 8K 평균 57.1은 칸 평균 57.67과 달라 AIME25(36.7)가 33.3의 오기로 보입니다.
- AdamW는 학습률 1개, SGD 5개, SGD+모멘텀 3개, RMSProp 2개를 시도했고 AdamW는 6구성 평균 1위가 0번입니다. 그림 5 판독: 학습 보상 0.5 도달 스텝 AdamW 64, SGD 1e-1 36, SGD 1 7, 후반 평균은 같습니다.
- 초록의 "0.02% 미만, 1,000배"는 표 4의 두 설정에만 해당하고 비의 점추정은 최대 870(나머지 83-549)입니다. 그림 3d의 벡터 값으로 읽은 Llama-3.1-8B는 갱신 비율의 비가 15.6배(AdamW 약 18%, SGD 약 1.2%)이고, Qwen3-8B SGD의 층 평균 희소성 99.73%는 표 4의 99.99%와 다릅니다.
- 이후 문헌(2026): 모멘텀은 η/(1 − β)를 맞추면 β > 0.9에서 도움이 된다는 반론(arXiv:2610.20413)이 있고, 같은 SGD 가설을 다시 시험한 연구는 찾지 못했습니다.
- bf16 격자 위 가중치는 누적 변위가 반 ulp를 넘어야 바뀝니다(12,544쌍 정확 검증). 갱신 비율이 σ_D/σ_w에 비례하는 닫힌 식이 표 4의 비와 그림 4의 단계별 성장(AdamW ×3.05, SGD 1.7B ×3.0)을 설명합니다. 그림 4의 "SGD 희소성이 덜 감소한다"는 퍼센트 축의 착시입니다.
- √v의 σ 22배는 평균(12배) 차이가 대부분이고 변동계수 비는 1.85입니다. PPO 표 5의 SGD 이득은 GPQA 칸이 만듭니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 주장 A1-A10 |
| `analysis/02_prior_work.md` | 계보, 이웃 분석, 자료 표 |
| `analysis/03_analysis.md` | 표 재계산, 표본 오차, bf16 모형, 그림 판독 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C18 |
| `analysis/rlvr_sgd_checks.py`, `rlvr_sgd_checks_results.json` | 검산 스크립트와 결과 |
| `analysis/digitize_fig4.py`, `digitize_fig5.py`, `fig4_points.json`, `fig5_points.json` | 원문 벡터 그림에서 읽은 좌표 |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 논문 그림 2, 5, 6과 직접 그린 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 analysis/rlvr_sgd_checks.py && python3 analysis/plot_figs.py
```

검산은 CPU 한 스레드에서 수 초, 메모리 약 11 MB입니다(numpy, matplotlib 필요). `digitize_fig4.py`, `digitize_fig5.py`는 원문 PDF(`paper/paper.pdf`, arXiv v2)가 있어야 돕니다(pymupdf).

## 출처와 라이선스

논문은 CC0 1.0입니다. 표본 오차 계산에 쓴 벤치마크 문항 수(MATH-500 500, AIME 30, AMC 83, OlympiadBench 675, GPQA Diamond 198, HumanEval 164, MBPP 399 가정, MBPP+ 378 가정)는 논문에 적혀 있지 않은 부분이 있어 가정한 값입니다.
