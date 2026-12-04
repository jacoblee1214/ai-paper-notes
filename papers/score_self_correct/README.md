# Training Language Models to Self-Correct via Reinforcement Learning (SCoRe, arXiv:2409.12917, ICLR 2025 구두) 분석 노트

*SCoRe* (arXiv v2, 2024-10-04)의 표 1–4에 인쇄된 값으로 산술 일관성과 정수 개수 복원, 같은 모델 t1 대 t2의 정확 McNemar, 모델 간 비교의 p 범위(불일치 수 범위), 절제의 표본 오차를 다시 계산한 자료입니다. 논문 그림은 arXiv CC BY 4.0이라 차트 세 장(그림 1, 5, 6)만 넣었고 원문 PDF는 넣지 않았습니다(arXiv:2409.12917에서 받을 수 있습니다). 나머지 그래프는 우리가 그렸습니다.

## 구현 가능성 (요약)

- **모델 호출, 학습, 패키지 설치는 하지 않았습니다.** 재계산은 논문 표의 값만 쓰고 표준 라이브러리로 수 초에 돕니다.
- **논문 수치의 재현은 불가능합니다.** Gemini 1.0 Pro, 1.5 Flash는 비공개이고 공식 코드와 문항별 결과 파일이 없습니다. 오픈 모델로 SCoRe를 재현한 논문은 검색에서 찾지 못했습니다.
- **문항별 자료가 없어서** 서로 다른 모델 사이의 비교는 "두 모델이 다르게 맞힌 문항 수"의 가능 범위로 p의 범위만 냈습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 지표, 방법, 실험, 한계, 주장 목록 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 평가 설정 점검, 공개 코드·재현 상태 |
| `analysis/03_analysis.md` | 표 재계산과 통계 검정 |
| `analysis/04_claim_verification.md` | 주장 검증 C1–C13과 논문 서술 차이 |
| `analysis/recompute_tables.py`, `recompute_results.json` | 재계산 스크립트와 결과 |
| `analysis/plot_figures.py`, `crop_figures.py` | 그래프와 논문 그림 자르기 |
| `report/figures/` | 그래프 세 장과 논문 그림 세 장 |

## 재실행

```bash
cd analysis && python3 -I recompute_tables.py
pip install matplotlib && python3 -I plot_figures.py
```

`crop_figures.py`는 원문 PDF를 `paper/paper.pdf`에 두면 논문 그림을 다시 자릅니다.

## 출처와 라이선스

- 논문은 arXiv에서 CC BY 4.0으로 배포됩니다. 그림 1, 5, 6은 논문 2, 7, 8쪽의 차트입니다.
- 공식 코드와 모델은 공개되어 있지 않아 읽거나 실행한 것이 없습니다.
