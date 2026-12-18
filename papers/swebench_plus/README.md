# SWE-Bench+ (arXiv:2410.06992) 분석 노트

*SWE-Bench+: Enhanced Coding Benchmark for LLMs*(Aleithan, Xue, Mohajer, Nnorom, Uddin, Wang)의 표 1-4와 본문 수치를 다시 계산하고, 저자가 Zenodo에 공개한 548문항(CC BY 4.0)을 기술 통계로 점검한 자료입니다. Wilson, Newcombe, 정확 Fisher, Holm을 썼고 연결 이슈의 생성 시각은 GitHub API로 조회했습니다. 논문의 사람 라벨, 모델 패치, 문항별 결과는 공개되어 있지 않습니다. **모델 호출, 실행, 설치는 하지 않았습니다.** 논문은 arXiv에서 CC BY 4.0이고, 게시한 논문 그림은 차트인 그림 1a, 1b, 7뿐입니다. 원문은 arxiv.org/abs/2410.06992에서 받을 수 있습니다(분석 판 v2).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 방법, 표 1-4, 주장 P1-P8, 판본(v1, v2, 출판판) |
| `analysis/02_prior_work.md` | 계보, 후속·이웃 분석과의 관계, 자료 표 |
| `analysis/03_analysis.md` | 산술 정합성, 해결률 분모, 집합 간 비교, 표 3, 같은 기준 비교, 공개 자료 통계, 컷오프, hints_text |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C14 |
| `analysis/recompute_tables.py`, `recompute_results.json` | 재계산 스크립트와 결과 |
| `analysis/fetch_issue_dates.py` | 연결 이슈 생성 시각 조회(`gh api`) |
| `analysis/plot_figures.py`, `report/figures/` | 그래프와 논문 그림 |

## 재실행

```bash
mkdir -p data
curl -sL "https://zenodo.org/api/records/13879453/files/swe_bench+_data.json/content" -o data/swe_bench_plus_data.json   # 9.5 MB
OMP_NUM_THREADS=1 python3 -I analysis/fetch_issue_dates.py 0 548   # 100초 안에 끝나지 않으면 다시 실행(이어서 받음)
OMP_NUM_THREADS=1 python3 -I analysis/recompute_tables.py
python3 -I analysis/plot_figures.py
```

표 1-4와 그림 1·7의 값은 스크립트 안의 상수입니다(논문에서 옮김). 이슈 조회 파일이 없으면 컷오프 절을 건너뜁니다.

## 출처와 라이선스

논문과 Zenodo 데이터는 CC BY 4.0입니다. 이 폴더의 분석과 스크립트는 인쇄된 수치를 다시 계산한 것이고 데이터 파일은 포함하지 않았습니다.
