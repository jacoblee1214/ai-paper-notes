# nemotron_cascade (arXiv:2512.13607) 분석 노트

*Nemotron-Cascade: Scaling Cascaded Reinforcement Learning for General-Purpose Reasoning Models*(Wang 외, NeurIPS 2026 구두)의 단계별 표 2, 4–8과 표 3, 10–13, 21, 22를 다시 계산하고, 단계 변화와 비교 주장을 벤치마크 표본 오차의 가정 범위와 대조했습니다. 공식 학습 코드가 없어 코드 대조 대신 주장 검증(C1–C15)을 했습니다. **모델 학습, 추론, 가중치·데이터 다운로드, API 호출, 설치, 몬테카를로는 하지 않았습니다.** 논문 그림은 넣지 않았고(PDF에 회사 저작권 고지) 우리가 그린 차트만 있습니다. 원문은 arxiv.org/abs/2512.13607에서 받을 수 있습니다(분석 판 v2).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 방법, 실험, 주장 C1–C15, 한계, 판본, 라이선스 |
| `analysis/02_prior_work.md` | 계보와 공개 자료 표 |
| `analysis/03_analysis.md` | 표 정합, 표본 오차 모형, 단계 변화 판정, 비교 검정, Elo, IOI |
| `analysis/04_claim_verification.md` | 주장 C1–C15 검증 |
| `analysis/tables.py`, `recompute.py`, `recompute_results.json` | 표 전사와 재계산(1초, 12 MB) |
| `analysis/elo_rounds_8B.json`, `elo_rounds_14B.json` | 표 21, 22의 라운드별 Elo |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 4장 |

## 재실행

```bash
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py    # numpy
OMP_NUM_THREADS=1 python3 -I analysis/plot_figures.py # matplotlib
```

표 2, 4–13의 인쇄값은 `tables.py` 안의 상수(논문에서 옮김)입니다. 저장소 밖에서 돌리면 `plot_figures.py`가 `report/figures/`를 새로 만듭니다.

## 출처와 라이선스

arXiv 판은 CC BY 4.0이지만 분석 판 PDF 첫 쪽에 "© 2026 NVIDIA. All rights reserved." 고지가 있어 논문 그림을 쓰지 않았습니다. 모델 가중치(NVIDIA Open Model License)와 학습 데이터는 받지 않았습니다.
