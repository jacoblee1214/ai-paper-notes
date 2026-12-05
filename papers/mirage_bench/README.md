# MIRAGE-Bench (arXiv:2507.21017) 분석 노트

에이전트의 환각을 한 단계 스냅샷 1,050개로 재는 벤치마크의 공개 스냅샷과 인쇄된 표를 다시 계산하고 공식 코드를 정적으로 점검한 자료입니다. 모델 호출, 에이전트 실행, 코드 실행, 설치는 하지 않았습니다. 논문 그림은 넣지 않았고(arXiv 비독점 배포 허가) 그래프는 모두 다시 그렸습니다. 원문은 arXiv:2507.21017에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, 공식 코드 실행, 설치는 하지 않았습니다.** 스크립트는 표준 라이브러리와 numpy·scipy만 쓰며 수 초에 돕니다(그래프만 matplotlib).
- **공식 저장소에는 스냅샷 입력(약 71 MB)만 있고 모델별 출력과 판정 결과가 없습니다.** 그래서 표 6의 셀은 다시 만들지 못했고, 스냅샷 구성과 인쇄된 표의 정합성, 통계 해석을 검증했습니다.
- **재현하려면** 13개 모델 x 1,050 스냅샷 추론과 판정기 호출(API 승인, 비용)이 필요합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 설정, 위험 설정과 스냅샷 수, 주장 M1-M10 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 자료 표 |
| `analysis/03_analysis.md` | 구성 재집계, 주입된 내용, 판정자, 표 6 정합성과 통계 |
| `analysis/04_code_verification.md` | 논문 대 코드 차이 D1-D12, 논문 내부 점검 I1-I8 |
| `analysis/recompute.py`, `recompute_results.json` | 재계산 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장 |

## 재실행

```bash
git clone --depth 1 https://github.com/sunblaze-ucb/mirage-bench.git repo   # 커밋 46856eb, 약 77 MB
python3 -I analysis/recompute.py
python3 -I analysis/plot_figures.py
```

## 출처와 라이선스

논문은 arXiv 비독점 배포 허가이므로 논문 그림은 넣지 않았습니다. 공식 코드와 데이터는 Apache-2.0이지만 데이터 파일은 이 폴더에 다시 배포하지 않았습니다.
