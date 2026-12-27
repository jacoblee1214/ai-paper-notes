# Scaling Laws for Mixture Pretraining Under Data Constraints (arXiv:2605.12715) 분석 노트

Sedova, Seto, Schluter, Ablin(Apple, ITU)을 검증 모드로 분석한 노트입니다. 논문은 실행별 손실, 적합 모수, 코드를 공개하지 않아 다시 적합하지 못했고, 공개된 식(5.1–5.4, 6.1)과 표의 기호·수치 검산, 본문 산술 대조, 그림에서 읽은 값에 맞춘 예시 외삽, 표 11·12 재계산을 했습니다. **모델 학습, 추론, 데이터·가중치 다운로드, 설치는 하지 않았습니다.** 논문은 arXiv 비독점 배포 라이선스라 논문 그림은 넣지 않았고 모든 그림을 직접 그렸습니다. 원문 PDF는 넣지 않았습니다(arxiv.org/abs/2605.12715). 학회 표기는 없습니다(ICML 2026, NeurIPS 2026 공식 목록에서 제목으로 찾지 못함, 2026-12-27).

## 검증 결과 (요약)

- 식 5.1은 Muennighoff 외의 반복 가치 식과 같은 꼴(r1 = R*_D, r − 1 = 반복 횟수, 최대 차이 0)입니다. 논문의 "15–20번"은 목표 데이터의 반복이고 혼합 전체의 에폭은 1.02–1.23이라 단일 출처의 "4에폭"과 단위가 다릅니다.
- 식 5.3은 고정 비율 h에서 총 토큰 D에 대해 손실이 항상 줄어듭니다(dD_eff/dD = (1−h) + τh·e^{−(r−1)/r1} > 0, 810개 곡선에서 증가 0건). 논문의 그림 1, 3의 과적합 상승 곡선은 이 식이 표현하지 못합니다.
- 최적 반복은 1 + r1·ln τ보다 작고, 적합 모수는 어디에도 보고되지 않아 15–20을 설명하는 r1, τ를 확인할 수 없습니다.
- "15–20"은 모델별 학습 끝점의 값입니다(그림 4는 약 10B에서 끊기고 539M은 약 54B까지 학습). 품질 실험은 r=38.5에서도 과적합이 없다고 해 r의 임계가 설정마다 다릅니다.
- 법칙이 권한 혼합을 따르면 오라클 대비 중앙 26%(1.35배 토큰), p90 76%(4.2배)를 낭비하고 5모수 효용 감쇠(31%)와 비슷합니다. 외삽은 토큰 2배, 모델 1.59배, 시드 1회입니다.
- 표 3의 192M은 12·L·d² = 196.6M이고, 표 1·5·10의 독일어 wR²이 어긋나며, 표 4의 구성 합은 1,478입니다(초록 "2,000+").

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험 설정, 주장과 근거 위치 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌(초록 수준) |
| `analysis/03_analysis.md` | 식 검산, 산술 대조, 표 대조, 낭비 토큰 환산, 하류 표 재계산 |
| `analysis/04_claim_verification.md` | 주장 검증 C1–C11, 논문 안 불일치 D1–D8 |
| `analysis/mixture_checks.py`, `mixture_checks_results.json` | 검산 스크립트와 결과 |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 직접 그린 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 analysis/mixture_checks.py && python3 analysis/plot_figs.py
```

CPU에서 수 초이고 메모리는 약 76 MB입니다(numpy, sympy, matplotlib 필요).

## 출처와 라이선스

논문은 arXiv 비독점 배포 라이선스 1.0입니다. 공식 코드와 실행별 데이터는 공개되지 않았습니다.
