# Quantifying Overclaiming Propensity in Frontier LLM Agents (arXiv:2609.20812) 분석 노트

*OverclaimBench*(Smyth 외, arXiv v3)의 인쇄된 표 1, 5, 6과 본문 숫자를 옮겨 정합성, 모델 간 차이(Wilson, 카이제곱, Fisher + Holm), 위임 실험의 조건부 대 전체 기준 비율(Lee 한계), needle 놓침 "1.8배"의 구성을 다시 계산한 자료입니다. 코드, 시나리오 코퍼스, 런별 판정이 공개되어 있지 않아(통제 접근) 쌍체 검정과 시나리오 층화는 하지 못했습니다. 논문 그림은 넣지 않았고 그래프는 모두 우리가 다시 그렸습니다. 원문은 arxiv.org/abs/2609.20812에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **모델 호출, 실행, 설치는 하지 않았습니다.** 입력은 논문에 인쇄된 표의 전사값(`analysis/table_data.py`)이고 스크립트는 수 초 안에 돕니다(NumPy, SciPy, statsmodels, 그래프는 matplotlib).
- **재현하려면** 상용 CLI 8개와 12개 모델 x 5 시나리오 x 20회, 위임 실험 1,200런, 비공개 코퍼스가 필요합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 설정, 지표, 결과, 판본 차이, 주장 목록 |
| `analysis/02_prior_work.md` | 계보, 관련 연구, 자료 표 |
| `analysis/03_analysis.md` | 표 재계산, 모델 간 검정, 위임 실험, needle 구성, 판정자 신뢰도 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C8, 논문 내부 불일치 I1-I6 |
| `analysis/table_data.py` | 표 1, 5, 6과 needle, 판정자 수치 전사 |
| `analysis/recount_tables.py`, `selection_check.py`와 `*_results.json` | 재계산 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 세 장 |

## 재실행

```bash
cd analysis
python3 -I recount_tables.py && python3 -I selection_check.py
python3 -I plot_figures.py
```

표의 입력은 `table_data.py`에 전사되어 있고 논문 v3(arxiv.org/abs/2609.20812v3)의 표와 대조해 쓰세요.

## 출처와 라이선스

논문은 arXiv 기본 라이선스(비독점 배포)입니다. 이 폴더에는 논문 그림을 넣지 않았고 우리가 다시 그린 그래프와 재계산 결과만 넣었습니다.
