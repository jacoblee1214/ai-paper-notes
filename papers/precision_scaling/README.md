# Scaling Laws for Precision (arXiv:2411.04330) 분석 노트

Kumar 외(ICLR 2025 구두)를 검증 모드로 분석한 노트입니다. 공식 코드와 학습 로그가 없어서 논문 부록 표 2의 상수 15개와 **그림 2의 벡터 도형에서 직접 읽은 점 84개**(PTQ 열화), 21개(BF16 손실)로 닫힌 식과 최소제곱을 다시 계산했습니다. **모델 학습, 추론, 표본 추출(몬테카를로), 데이터·가중치 다운로드, 설치는 하지 않았습니다.** 논문은 CC BY 4.0이라 도식과 차트인 논문 그림 2, 3, 6을 출처와 함께 넣었고 나머지 그림은 직접 그렸습니다. 원문 PDF는 넣지 않았습니다(arxiv.org/abs/2411.04330).

## 검증 결과 (요약)

- 본문 식 4(N_eff = N Π(1 − e^(−P/γ)))는 그림 3·6을 재현하지 못합니다. 표 2의 오프셋 n을 지수에 넣은 곱 꼴 1 − e^(−(P/γ − n))이 그림 6 왼쪽 INT 예측 다섯 막대를 0.001 안에서 재현합니다. 발견 2의 N(1 − e^(−P/γ̄))³ 근사는 4비트에서 N_eff/N이 0.663 대 0.191입니다.
- 계산 최적 정밀도는 P* = argmax N_eff(P)/P(A, B, α, β, C와 무관한 항등식)이고, 오프셋 곱 꼴에서 직접 최소화하면 P* = 7.0021(계산량 1e19–1e25)입니다. 본문 식 7·부록 식 28을 풀면 3.71비트이고 식 7의 3α는 오타입니다. 6–8비트의 손실 차는 0.0008, 16비트는 +0.0118(계산 1.70배)입니다.
- 식 6·17의 D* 지수 부호가 틀렸습니다(직접 최소화로 확인). 같은 계산량에서 정밀도를 낮추면 N과 D가 함께 늘고 D가 줄어드는 것은 약 4.5비트 아래뿐입니다.
- 식 2는 읽은 84점에서 R² 0.995(ln), 0.9655(선형)로 꼴이 맞지만 재적합값(γ_D 0.42, γ_N 0.55, γ_post 0.66)이 표 2와 다르고 표 2로 계산한 δ는 점의 0.29배입니다. 손실이 다시 오르는 것은 INT3의 30M·60M·110M뿐입니다.
- 그림 4·16·5·7에서 점과 곡선을 읽어 다시 맞추면, 오프셋 꼴이 그림 4 곡선도 RMSE 0.0012로 재현하고(오프셋 없는 꼴 0.0126) 표 2 상수는 그림 4 곡선을 재현하지 못합니다(그림 4 곡선의 γ_w ≈ 1.74, n_w ≈ 1.02, α ≈ 0.41). 그림 7 왼쪽의 774점으로 제목의 MSE 5.06e-2와 R² 0.9041이 재현되며(본문은 1,000점 이상), 그림 16의 γ_w와 b는 곡선에서 식별되지 않습니다.
- 통합 식(식 9–11)은 상수(C_w, C_a, C_kv, b)가 없어 재현할 수 없고 식 10은 γ = 1일 때만 식 9와 같은 도식입니다. 적합 방법·시드·구간이 없고 R²는 적합한 점 위의 값입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌(초록 수준), 자료 표 |
| `analysis/03_analysis.md` | 식 유도 검산, 표 2 재계산, 그림 2 점 재적합 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C16, 불일치 D1-D12 |
| `analysis/precision_checks.py`, `precision_checks_results.json` | N_eff 꼴 식별, 그림 6·9 재계산, P* 유도와 직접 최소화 |
| `analysis/read_fig2.py`, `fig2_reads.json` | 그림 2 점을 PDF 벡터에서 읽는 스크립트와 결과 |
| `analysis/fig2_refit.py`, `fig2_refit_results.json` | 읽은 점으로 식 2 재적합과 표 2 대조 |
| `analysis/read_fig4.py`, `read_fig16.py`, `read_fig5_7.py`, `fig4_reads.json`, `fig16_reads.json`, `fig5_7_reads.json` | 그림 4·16·5·7의 점과 곡선을 벡터에서 읽는 스크립트와 결과 |
| `analysis/fig4_refit.py`, `fig16_refit.py`, `*_refit_results.json` | 읽은 값으로 식 3의 N_eff 꼴 재적합 |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 논문 그림 2, 3, 6과 직접 그린 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 analysis/precision_checks.py && python3 analysis/fig2_refit.py && python3 analysis/fig4_refit.py && python3 analysis/fig16_refit.py && python3 analysis/plot_figs.py
```

검산은 CPU에서 1초 안팎이고 메모리는 약 12 MB입니다(numpy, scipy, matplotlib 필요). `analysis/read_fig2.py`, `read_fig4.py`, `read_fig16.py`, `read_fig5_7.py`는 원문 PDF(`paper/paper.pdf`, arXiv v2)가 있어야 돕니다(pymupdf).

## 출처와 라이선스

논문은 CC BY 4.0입니다. 표 2의 상수와 그림에서 읽은 값은 논문의 수치이고, 읽은 점은 그림에서 우리가 환산한 값(읽기 오차 1–2%)입니다. 이후 문헌은 arXiv 초록만 읽었습니다.
