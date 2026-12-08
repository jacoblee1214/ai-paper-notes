# Leaderboard Hacking (arXiv:2611.14769) 분석 노트

*Leaderboard Hacking: Preference-Based Model Evaluations are Vulnerable to Manipulation*(Fleisig 외, NeurIPS 2026 구두)의 공격 모형, 필요 표 수, 모델 식별 정확도, 방어책을 BT 점수방정식 유도(sympy 정확 계산)와 인쇄된 그림·표 값의 재계산으로 검증한 자료입니다. 공개 투표 자료(380 MB)는 받지 않았고 공식 코드는 없습니다. **모델 호출, 학습, 추론, 시뮬레이션, 설치는 하지 않았습니다.** 논문은 arXiv에서 CC BY 4.0이고 PDF에 출판사·회사 고지가 없어 차트인 그림 1, 4, 5, 6, 9, 10만 넣었습니다. 원문은 arxiv.org/abs/2611.14769에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 공격 정의, 방어, 결과, 실험 자료의 성격, 한계, 학회 확인 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 자료 표 |
| `analysis/03_analysis.md` | BT 민감도 유도, 필요 표 수, 순위 잡음, 식별 정밀도, 방어·회귀 산술, 선택 편의 |
| `analysis/04_claim_verification.md` | 주장 검증 C1–C14, 가정 A1–A8 |
| `analysis/bt_sensitivity.py`, `identification.py`, `defense_regression.py` | 재계산 스크립트와 `*_results.json` |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/bt_sensitivity.py
python3 -I analysis/identification.py
python3 -I analysis/defense_regression.py
python3 -I analysis/plot_figures.py
```

스크립트는 CPU에서 각 수 초이고 메모리는 15 MB 이하입니다(sympy, scipy, matplotlib 필요). 그림에서 읽은 값은 스크립트에 상수로 들어 있고 읽기 오차는 약 0.02입니다.

## 출처와 라이선스

논문은 arXiv CC BY 4.0이고 PDF에 출판사·회사 고지가 없습니다. 이 폴더의 분석과 스크립트는 인쇄값을 다시 계산한 것이며 원문 PDF는 포함하지 않습니다.
