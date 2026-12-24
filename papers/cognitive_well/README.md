# cognitive_well (arXiv:2602.16793) 분석 노트

*Escaping the Cognitive Well: Efficient Competition Math with Off-the-Shelf Models*(Dang 외, NeurIPS 2026 구두)의 표와 저자 공개 결과(3 Flash 한 번 실행의 문항별 점수·로그)를 다시 계산하고, 헤드라인 주장을 30문항의 정확한 이항 구간, 비용 회계 범위, 짝 절제 검정과 대조했습니다. 공식 코드(MIT)와 논문을 정적으로 대조했습니다. **모델 호출, 코드 실행, 설치, 합성 표집(몬테카를로)은 하지 않았습니다.** 논문 그림 3장(차트와 도식, CC BY 4.0)과 우리가 그린 차트를 넣었고 문제 원문과 풀이 원문은 옮기지 않았습니다. 원문은 arxiv.org/abs/2602.16793에서 받을 수 있습니다(분석 판 v2).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 주장 C1–C10, 한계, 판본(v1 대 v2) |
| `analysis/02_prior_work.md` | 계보와 공개 자료 표 |
| `analysis/03_analysis.md` | 표본 수·채점·비용 범위, 이항 구간, 3 Flash 변동, 비용 회계, 문맥 오염 McNemar, 내부 수락 대 외부 채점 |
| `analysis/04_code_verification.md` | 논문 대 코드 차이 D1–D8, 공개 결과 대조 |
| `analysis/extract_release.py`, `release_run_extract.json` | 공개 결과에서 점수·토큰·호출 수·내부 채점 뽑기(문제 원문 없음) |
| `analysis/recompute.py`, `recompute_results.json` | 표 전사와 재계산(1초, 12 MB) |
| `analysis/plot_figures.py`, `report/crop_figures.py`, `report/figures/` | 그래프와 논문 그림 |

## 재실행

```bash
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py     # numpy, scipy (release_run_extract.json 사용)
OMP_NUM_THREADS=1 python3 -I analysis/plot_figures.py  # matplotlib
```

`extract_release.py`는 공식 저장소(`princeton-pli/momus-imo-solver`, 커밋 83aab24)를 `repo/`에 clone해야 돌아가고, 결과 `release_run_extract.json`은 이미 들어 있습니다. 표의 인쇄값은 `recompute.py` 안의 상수(논문에서 옮김)입니다.

## 출처와 라이선스

arXiv abs 페이지의 라이선스는 CC BY 4.0이고 분석 판 PDF에 회사 저작권 고지가 없어 논문의 차트와 도식 3장(그림 1, 2, 4)을 넣었습니다. 공식 코드는 MIT입니다. 공식 코드와 결과 파일, 원문 PDF는 이 폴더에 넣지 않았습니다.
