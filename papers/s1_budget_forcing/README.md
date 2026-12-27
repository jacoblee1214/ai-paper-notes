# s1_budget_forcing (arXiv:2501.19393) 분석 노트

*s1: Simple test-time scaling*(Muennighoff 외, EMNLP 2025, 분석 판 arXiv v3)의 헤드라인을 저자가 공개한 문항별 평가 결과(AIME24 75개 실행, AIME25 6개, 표 2의 MATH500·GPQA)로 다시 계산하고, 공식 코드와 정적으로 대조한 기록입니다(차이 D1-D12, 주장 C1-C14). 모델 추론, 학습, API 호출, 코드 실행, 가중치 다운로드는 하지 않았습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계, 학회 판(EMNLP 2025)과 arXiv v3의 차이 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌, 자료 표 |
| `analysis/03_analysis.md` | 표 정합, 곡선(상한 대 Wait), 순열 검정, 데이터 절제 재검정, 거부 표집, 제어 지표, s1.1, 논문 속 산술 |
| `analysis/04_code_verification.md` | 논문 대 공식 코드 D1-D12, 주장 검증 C1-C14 |
| `analysis/fetch_results.py`, `fetch_perq.py`, `ablation_perq.json` | 공개 결과 파일 받기, 표 2의 MATH500·GPQA 문항별 0/1 요약 |
| `analysis/recompute.py`, `recompute_results.json` | 재계산과 검정 |
| `analysis/plot_figures.py`, `report/figures/` | 논문 그림 1, 4, 6(Anthology 판 CC BY 4.0)과 자체 그래프 다섯 장 |

## 재실행

```bash
python3 -I analysis/fetch_results.py                        # 공개 결과 약 120 MB를 data/results/ 에 받음(AIME24·25 문항별과 설정 json)
python3 -I analysis/fetch_perq.py                           # 표 2의 MATH500·GPQA 파일 12개를 하나씩 받아 0/1만 남김
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py          # numpy
python3 -I analysis/plot_figures.py                         # matplotlib
```

길이 지표는 사고 구간의 문자 수를 문자/토큰 2.65(표 12-14로 보정)로 환산한 대리량이며 인쇄된 토큰 수가 아닙니다. 표의 인쇄값은 `recompute.py` 안의 상수입니다.

## 출처와 라이선스

논문 arXiv 판은 비독점 라이선스이고 ACL Anthology 판(2025.emnlp-main.1025)은 CC BY 4.0입니다. `report/figures/paper_fig*.png`는 Anthology 판의 그림 1, 4, 6(차트)을 잘라 온 것이며 CC BY 4.0입니다(저자 표시: Muennighoff 외). 원문 PDF와 공식 코드는 넣지 않았습니다. 평가 결과 데이터셋(simplescaling/results)은 Apache-2.0이며 이 폴더에는 원본 파일을 넣지 않고 내려받는 스크립트만 넣었습니다.
