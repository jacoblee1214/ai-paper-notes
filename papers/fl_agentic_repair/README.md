# From Finding to Fixing: How Useful is Fault Localization for Agentic Program Repair? (arXiv:2610.25826) 분석 노트

*Shi, Yang, Chen*(arXiv v1, 학회 표기 없음)의 그림 1, 2와 표 3–6에 인쇄된 수치를 다시 계산하고(이득/손실 정수 복원, 정확 McNemar와 Holm, 구간별 짝 변화의 합산, Wilson, 독립 가정의 보수적 구간), 주장별로 검증한 자료입니다. 논문은 arXiv 비독점 배포 라이선스라 논문 그림과 원문 PDF는 넣지 않았고 그래프는 모두 우리가 다시 그렸습니다.

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, 공식 코드 실행, 설치는 하지 않았습니다.** 입력은 논문 그림·표에서 옮긴 값이고 스크립트는 numpy, scipy로 수 초 안에 돕니다.
- **논문에 코드·궤적 링크가 없어** 궤적별 결과는 재현할 수 없고 모든 검토는 인쇄된 수치에서 했습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 설계, 결과, 주장 목록 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안 비교, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 인쇄값 정합, 군집·검정력, 구간별 짝 변화, 복구, 토큰, 금 안내, 참조 패치 |
| `analysis/04_claim_verification.md` | 주장 검증 C1–C13 |
| `analysis/recompute.py`, `recompute_results.json` | 재계산과 결과 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장 |

## 재실행

```bash
cd analysis
python3 -I recompute.py       # recompute_results.json (numpy, scipy)
python3 -I plot_figures.py    # matplotlib
```

입력은 `recompute.py` 안의 상수(논문 그림 1, 2와 표 3–6에서 옮긴 값)입니다.

## 출처와 라이선스

- 논문은 arXiv에서 비독점 배포 라이선스입니다. 이 폴더에는 우리가 다시 그린 그래프만 넣었습니다.
