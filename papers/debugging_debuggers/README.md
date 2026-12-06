# Debugging the Debuggers: Failure-Anchored Structured Recovery for Software Engineering Agents (arXiv:2605.08717, ASE 2026 산업 쇼케이스) 분석 노트

*PROBE*(arXiv v2)의 표 2, 3을 다시 계산하고, 케이스별 결과가 없을 때 짝지은 McNemar의 가능한 범위, 상수 기준선, 표 3의 교차표 범위를 복원하고, 공개 코드(익명 저장소)를 정적으로 읽어 논문과 대조한 자료입니다. 논문은 arXiv 비독점 배포 라이선스라 논문 그림과 원문 PDF는 넣지 않았고 그래프는 모두 우리가 다시 그렸습니다.

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, 공식 코드 실행, 설치는 하지 않았습니다.** 입력은 논문 표에서 옮긴 값이고 스크립트는 numpy, scipy로 수 초 안에 돕니다. 공식 코드는 익명 저장소 ZIP을 정적으로 읽었습니다.
- **공개 저장소에는 케이스별 결과, 기준선 실행, 검토된 실패 원인 라벨, Top-1 판정 코드가 없습니다.** 표 2, 3은 재현할 수 없고 모든 검토는 인쇄된 표에서 했습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험 설정, 결과, 주장 목록, 판본 차이 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안 비교, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 표 정합과 총계 오기, 구간, 짝지은 검정의 범위, Top-1 기준선, 표 3 교차표 범위, 통제 비교 |
| `analysis/04_code_verification.md` | 논문 대 공개 코드 차이(D1-D10) |
| `analysis/recompute.py`, `recompute_results.json` | 재계산과 결과 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장 |

## 재실행

```bash
cd analysis
python3 -I recompute.py       # recompute_results.json (numpy, scipy)
python3 -I plot_figures.py    # matplotlib
```

입력은 `recompute.py` 안의 상수(논문 표 2, 3에서 옮긴 값)입니다. 코드는 익명 저장소 `https://anonymous.4open.science/r/6114a1c7`를 2026-12-06에 ZIP으로 받아 읽었습니다(SHA-256 앞 16자리 `20fe06548a3c73e2`).

## 출처와 라이선스

- 논문은 arXiv에서 비독점 배포 라이선스입니다. 이 폴더에는 우리가 다시 그린 그래프만 넣었습니다.
- 공식 코드는 읽기만 했고 이 폴더에 복사하지 않았습니다.
