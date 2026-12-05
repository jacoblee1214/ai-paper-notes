# Computer Use at the Edge of the Statistical Precipice (arXiv:2605.08261, NeurIPS 2026 구두) 분석 노트

*Computer Use at the Edge of the Statistical Precipice*(D'Oro 외)의 리플레이 동치(결정적 환경에서 성공 궤적 재생 정책의 기대 성공률 = pass@k)를 정확 열거와 몬테카를로로 확인하고, 표 1의 격차를 표본 오차로 점검하고, Wilson 대 Wald 포함률(그림 1a)을 닫힌 식으로 재현하고, 저자의 통계 권고가 자기 표에 적용되었는지 본 자료입니다. 논문은 arXiv에서 CC BY 4.0이고 원문 PDF에 저작권 고지가 없어 차트 세 장(그림 1-3)만 출처를 밝히고 옮겼으며, 나머지 그래프는 모두 다시 그렸습니다. 원문 PDF는 넣지 않았습니다.

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, 설치는 하지 않았습니다.** 입력은 논문 표·그림에서 옮긴 값이고 스크립트는 numpy·scipy로 수 초 안에 돕니다.
- **공식 코드, DigiWorld, 리플레이 스크립트, 과제별 결과를 찾지 못했습니다.** 그래서 짝지은 검정은 불일치 쌍 수에 따른 범위로만 제시했고 코드 대조 대신 주장 검증(C1-C12)을 했습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법(식), 실험, 한계, 주장 목록, 판본 차이 |
| `analysis/02_prior_work.md` | 계보, 새로운 것과 아닌 것, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | pass@k 동치 유도와 열거, 깨지는 조건, 표 1 정수 복원과 k 역산, McNemar 범위와 Holm, pass^k, Wilson 대 Wald, 부트스트랩 정합, 그림 2a 짝지음, 산술 점검 |
| `analysis/04_claim_verification.md` | 주장 검증(C1-C12) |
| `analysis/recompute.py`, `recompute_results.json` | 재계산 T1-T7과 결과 |
| `analysis/plot_figures.py`, `report/figures/` | 다시 그린 그래프 네 장과 논문 차트 세 장 |

## 재실행

```bash
cd analysis
OMP_NUM_THREADS=1 python3 -I recompute.py    # recompute_results.json (numpy, scipy)
python3 -I plot_figures.py                   # matplotlib
```

입력은 `recompute.py` 안의 상수(논문 표 1, 3, 4, 5, 7, 부록 M, 그림 2a의 구간)입니다.

## 출처와 라이선스

- 논문: arXiv:2605.08261v1, 라이선스 CC BY 4.0. 그림 1-3은 저자의 차트이며 출처를 밝히고 옮겼습니다. 앱 화면(그림 7, 8)은 넣지 않았습니다.
- 학회: NeurIPS 2026 구두(공식 목록 neurips.cc/virtual/2026/oral/151947).
- 공식 코드는 찾지 못했습니다.
