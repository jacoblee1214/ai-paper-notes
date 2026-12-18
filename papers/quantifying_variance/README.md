# Quantifying Variance in Evaluation Benchmarks (arXiv:2406.10229) 분석 노트

*Quantifying Variance in Evaluation Benchmarks*(Madaan 외, NeurIPS 2024 워크숍 RegML)를 논문 표 1·2·3·4·7의 수치로 다시 계산한 자료입니다. 공식 코드와 시드별 점수가 공개되지 않아 표 수치에 대한 재계산(분석적 CI, 시드 표준편차 대 이항 표준오차, 우연 수준을 뺀 SNR, 단조성 캡션 점검, IRT 분산비 F 검정, 뒤집힘 비율과 켄달 τ 일관성)만 했습니다. **모델 추론, 학습, 합성 시뮬레이션, 코드 실행, 설치는 하지 않았습니다.** 그림은 모두 직접 그린 것이고 원문 PDF는 넣지 않았습니다. 원문은 arxiv.org/abs/2406.10229(CC BY 4.0)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 헤드라인 결과와 근거 위치, 한계 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 재계산과 통계 검정 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C14 |
| `analysis/*.py`, `variance_checks_results.json` | 재계산 스크립트와 결과 |
| `report/figures/` | 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/variance_checks.py && python3 -I analysis/plot_figures.py
```

각 스크립트는 CPU에서 수 초이고 메모리는 약 12 MB입니다(numpy, scipy, matplotlib 필요).

## 출처와 라이선스

논문은 CC BY 4.0입니다. 이 폴더의 분석과 스크립트는 논문 표 수치를 다시 계산한 것입니다.
