# Repetition Mismatch (arXiv:2606.07597, EMNLP 2026 본회의) 분석 노트

Zhou, Alazraki, Cao, Rei의 논문(고품질 데이터의 반복 횟수 불일치가 데이터 혼합 외삽 실패의 원인이며, 반복 횟수를 맞춘 부분표본 대리 실험으로 고친다)을 검증했습니다. 저자의 코드가 일부만 공개돼 있어(1.17B 코드와 원 로그 없음) 논문 표에 인쇄된 값(표 1, 3, 4, 5, 6, 11, 16)에서 결과를 다시 계산했습니다. 학습, 모델 추론, 시뮬레이션, 설치는 하지 않았습니다. 논문은 `https://aclanthology.org/2026.emnlp-main.1713/`에서 받을 수 있습니다. 논문 PDF에 ©2026 ACL 고지가 있어 논문 그림은 쓰지 않았습니다.

## 요약

- 표 1의 80칸 중 67칸을 표 3·4의 최적에서 ±0.003 안으로 재현했습니다. 회귀는 본문의 "선형"이 아니라 (로그 토큰, 로그 반복 수) 직선입니다.
- 같은 예산에서는 SL 2지평(18.7%)이 RA 1지평(6.2%)과 같거나 더 정확합니다(757M, 1.17B 네 칸 모두). 비용 비는 3.0배입니다.
- RA 1-H는 FineWeb 비율을 10/10 과대 추정하고, 구성 10개의 순위 상관(RA 0.88 [0.42, 1.00])은 모델 크기 순서에서 옵니다.
- 1.17B 목표 스윕의 인접 비율 손실 차 중앙값(0.15~0.17)은 시드 SD(≤0.0016)의 약 100배라 "최적"은 요동 곡선의 격자 최소입니다. arXiv v2의 RA 시드 패널(범위 ≤0.0085)은 Anthology 판에서 빠졌습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 설정, 주장 C1-C8, 판본 차이 |
| `analysis/02_prior_work.md` | 계보, 이 저장소의 다른 분석과의 관계, GitHub 표 |
| `analysis/03_analysis.md` | 재계산과 검증 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C8, 논문·코드 차이 D1-D6 |
| `analysis/data_tables.py`, `recompute.py`, `recompute_results.json`, `plot_figures.py`, `report/figures/` | 논문 표에서 옮긴 값, 재계산, 결과, 그래프 3장 |

## 재실행

```bash
# numpy, scipy, matplotlib 필요
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/recompute.py      # 수 초
python3 -I analysis/plot_figures.py   # matplotlib
```

`analysis/data_tables.py`와 `recompute.py`의 표 값은 논문 PDF에서 손으로 옮겼으니 원문과 대조해 쓰세요.

## 출처와 라이선스

논문 그림은 쓰지 않았습니다. 결과 JSON은 우리가 계산한 집계입니다. 저자의 공식 코드(`kevinzhou497/data-mixing-language-models`, 라이선스 없음)는 정적으로만 읽었고 포함하지 않았습니다.
