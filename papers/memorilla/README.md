# Memorilla (arXiv:2610.21375) 분석 노트

*Memorilla: Latent Semantic Memory for LLMs* (arXiv v3, 2026-11-03)를 표 재계산, 표본 오차 검정, 지연 계산량 검산, 공식 코드 정적 대조로 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2610.21375). 모델 실행과 데이터 다운로드는 하지 않았습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 |
| `analysis/01_paper_analysis.md` | 방법, 실험, 주장 |
| `analysis/02_prior_work.md` | 계보와 자료 표 |
| `analysis/03_analysis.md` | 재계산, 집계 민감도, 표본 오차, 지연 검산, TextWorld 검정 |
| `analysis/04_code_verification.md` | 공식 코드 대조(일치 K1-K10, 차이 D1-D12) |
| `analysis/recompute_tables.py` 등 | 재계산 스크립트와 결과 JSON (numpy, scipy) |
| `analysis/plot_figures.py` | 그래프 세 장 |

## 재실행

```bash
pip install numpy scipy matplotlib
python3 analysis/recompute_tables.py
python3 analysis/compute_checks.py
python3 analysis/textworld_stats.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 공개되어 있습니다. 이 노트의 그림은 모두 우리가 그린 차트입니다.
- 공식 코드는 github.com/snap-stanford/memorilla (Apache-2.0)이며 이 저장소에 넣지 않았습니다.
