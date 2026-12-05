# RESKILL: Explicit Failure Attribution and Structured Repair for Interactive Language Agents (arXiv:2609.15684, EMNLP 2026) 분석 노트

*RESKILL*(ACL Anthology 판)의 표 1–3을 다시 계산하고, 방법 간 차이를 불일치 쌍 수에 따른 짝지은 McNemar의 p 범위(Holm)로 점검하고, 귀인 평가·틀린 귀인·절제·스킬 이전·예산 맞춤을 논문의 설계에서 확인한 자료입니다. 논문은 arXiv에서 비독점 배포 라이선스(Anthology 판은 CC BY 4.0)라 논문 그림과 원문 PDF는 넣지 않았고 그래프는 모두 우리가 다시 그렸습니다.

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, 설치는 하지 않았습니다.** 입력은 논문 표에서 옮긴 값이고 스크립트는 scipy로 수 초 안에 돕니다.
- **공식 코드와 과제 단위 결과를 찾지 못했습니다.** 라운드별 가설·커버리지·선택 패치 로그, TextCraft 1.7B·3B 전체 풀 크기, 모델 호출 수가 공개되지 않아 짝지은 검정은 범위로만 제시했고 코드 대조 대신 주장 검증(C1–C12)을 했습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법(식), 평가 설정, 결과, 주장 목록, 판본 차이 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 표 정합, 과제 수 복원, 헤드라인 분해, 짝지은 p 범위, 예산 격차, 절제·귀인·일반화 점검 |
| `analysis/04_claim_verification.md` | 주장 검증(C1–C12) |
| `analysis/recompute.py`, `recompute_results.json` | 재계산과 결과 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장 |

## 재실행

```bash
cd analysis
python3 -I recompute.py       # recompute_results.json (scipy)
python3 -I plot_figures.py    # matplotlib
```

입력은 `recompute.py` 안의 상수(논문 표 1–3에서 옮긴 값)입니다.

## 출처와 라이선스

- 논문은 arXiv에서 비독점 배포 라이선스이고 ACL Anthology는 CC BY 4.0입니다. 이 폴더에는 우리가 다시 그린 그래프만 넣었습니다.
- 공식 코드는 찾지 못했습니다.
