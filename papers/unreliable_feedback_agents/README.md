# unreliable_feedback_agents (arXiv:2606.21409) 분석 노트

*Don't Blindly Trust It: How Unreliable Feedback Breaks Tool-Using LLM Agents*(Zhang 외, 분석 판 arXiv v1, 학회 표기 없음)의 표를 논문에 인쇄된 값으로 다시 계산하고 주장 C1-C15를 검증한 기록입니다. 공식 코드와 항목별 결과 파일이 공개되어 있지 않아 인쇄된 표가 유일한 입력입니다. 모델 추론, API 호출, 코드 실행, 설치, 다운로드는 하지 않았습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 설계(고정·조작·오염 구성), 결과, 주장 A1-A12 |
| `analysis/02_prior_work.md` | 계보, 관련 연구, 자료 표 |
| `analysis/03_analysis.md` | 정수 복원, 표본 오차, 점수 하락의 구성, 조건 식별 AUC, 검증기 수락률, 표 6 Holm |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C15, 논문 내부 정합 I1-I6 |
| `analysis/recompute.py`, `recompute_results.json` | 재계산(정확 계산, 난수 없음) |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 세 장(인쇄된 값으로 그림) |

## 재실행

```bash
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py   # numpy, scipy
python3 -I analysis/plot_figures.py                  # matplotlib
```

논문의 인쇄값은 `recompute.py` 안의 상수입니다.

## 출처와 라이선스

논문은 arXiv 비독점 배포 라이선스(CC BY 아님)라 논문 그림과 원문 PDF는 넣지 않았습니다. 이 노트의 그래프는 인쇄된 값으로 새로 그린 것입니다.
