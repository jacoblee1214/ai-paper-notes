# The Leaderboard Illusion (arXiv:2504.20879) 분석 노트

*The Leaderboard Illusion*(Singh 외, NeurIPS 2025 포스터, Datasets and Benchmarks Track)의 주장을 결정적 수치 적분(N개 중 최고 공개의 기대 상승), 표 5 샘플링률의 Wilson·비율비 구간, 그림 13·19와 부록 K에서의 퇴출 개수 정수 복원, 그림 15 인쇄 승수로의 BT 적합, 그림 14의 기대 승수 BT로 검증한 자료입니다. 공식 코드와 스크랩 자료는 공개되지 않았습니다. **모델 호출, 학습, 추론, 몬테카를로 시뮬레이션, 설치는 하지 않았습니다.** 논문은 arXiv에서 CC BY-SA 4.0이라 논문 그림은 넣지 않았고 직접 그린 그래프만 있습니다. 원문은 arxiv.org/abs/2504.20879에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 자료, 주장과 근거 위치, 실험 성격 구분, 한계, v1에서 v2, 학회 확인 |
| `analysis/02_prior_work.md` | 계보, 공급자 반박, 자료 표 |
| `analysis/03_analysis.md` | 구적 검산, 부록 I 수치, 그림 7 적합, 잡음/실력 분해, 그림 9 검정, 표 5, 점유·퇴출 복원, BT 가정 재검토 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C16, 가정 A1-A9 |
| `analysis/best_of_n.py`, `data_access.py`, `bt_assumptions.py` | 재계산 스크립트와 `*_results.json` |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/best_of_n.py
python3 -I analysis/data_access.py
python3 -I analysis/bt_assumptions.py
python3 -I analysis/plot_figures.py
```

스크립트는 CPU에서 각 수 초이고 메모리는 수십 MB입니다(numpy, scipy, matplotlib 필요). `data_access.py`는 `paper/paper.txt`(논문 PDF를 pdftotext로 바꾼 파일)를 읽으므로 원문을 받아 `paper/paper.pdf`로 두고 `pdftotext -layout paper/paper.pdf paper/paper.txt`를 먼저 실행해야 합니다. 그림에서 읽은 값(그림 7, 14, 15)은 스크립트에 상수로 들어 있습니다.

## 출처와 라이선스

논문은 arXiv CC BY-SA 4.0입니다. 이 폴더의 분석과 스크립트는 인쇄값을 다시 계산한 것이며 원문 PDF는 포함하지 않습니다.
