# tree_of_thoughts (arXiv:2305.10601) 분석 노트

*Tree of Thoughts: Deliberate Problem Solving with Large Language Models*(Yao 외, NeurIPS 2023 구두, 분석 판 arXiv v2)의 헤드라인을 저자가 공개한 실행 로그 10개(Game of 24, Creative Writing, 미니 크로스워드)로 다시 계산하고, 공식 코드와 정적으로 대조한 기록입니다(차이 D1-D13, 주장 C1-C12). 모델 추론, 학습, API 호출, 코드 실행, 시뮬레이션은 하지 않았습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계, 판본 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌(초록 수준), 자료 표 |
| `analysis/03_analysis.md` | 표 2 재계산, 같은 비용 비교, 오류 분석과 평가기 점검, Creative Writing, 크로스워드, 비용 표 산술, 부록 표의 표본 오차 |
| `analysis/04_code_verification.md` | 논문 대 공식 코드·로그 D1-D13, 주장 검증 C1-C12 |
| `analysis/fetch_logs.sh` | 공개 로그 10개(14 MB)를 `data/logs/`에 받는 스크립트 |
| `analysis/recompute.py`, `recompute_results.json` | 재계산과 검정 |
| `analysis/plot_figures.py`, `report/crop_figures.py`, `report/figures/` | 그래프(자체 다섯 장)와 논문 그림 세 장 |

## 재실행

```bash
bash analysis/fetch_logs.sh                               # 공개 로그를 data/logs/ 에 받음(공식 저장소 커밋 8050e67, MIT)
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py        # numpy, scipy
python3 -I analysis/plot_figures.py                       # matplotlib
```

## 출처와 라이선스

논문은 arXiv 라이선스 CC BY 4.0입니다. 논문 그림 세 장(그림 1, 3, 5: 도식과 차트만, PDF에서 가공 없이 잘라 냄, 출처 Yao 외 2023, arXiv:2305.10601, CC BY 4.0)을 실었고, 프롬프트·생각·모델 출력 문장이 든 그림(그림 2, 4, 6)은 넣지 않았습니다. 원문 PDF와 공식 코드, 로그 원본은 넣지 않았습니다(로그는 MIT이며 받는 스크립트만 넣었습니다).
