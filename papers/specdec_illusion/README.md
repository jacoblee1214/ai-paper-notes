# Speculative Decoding: Performance or Illusion? (arXiv:2601.11580) 분석 노트

*Speculative Decoding: Performance or Illusion?*(Liu, Yu, Park, Stoica, Cheung, MLSys 2026 구두)의 배치 크기별 속도 향상, 식 (1) 대 측정, roofline, 오라클 상한 주장을 다시 계산한 자료입니다. 논문 PDF의 벡터 그림에서 읽은 점 39계열(Fig. 1)과 Fig. 8, 10, 13, 17, 20의 점, 저자가 공개한 Llama3.1-8B 수락 길이 트레이스와 시뮬레이터 적합 계수로 저자 시뮬레이터의 결정적 부분을 numpy로 다시 계산했고(Fig. 8·17 120점과 중앙값 0.20% 일치), 공개 vLLM 하네스 코드를 정적으로 읽어 측정 설정을 대조했습니다. **모델 호출, GPU, 공식 코드 실행, 설치는 하지 않았습니다.** 분석 판은 MLSys 2026 proceedings이고 논문은 arXiv에서 CC BY 4.0이며 PDF에 출판사·회사 고지가 없어 꺾은선 차트인 그림 1, 8, 13만 넣었습니다. 원문은 arxiv.org/abs/2601.11580에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 판본 v1·v2·proceedings 대조, 학회, 측정 설정, 식, 주장과 한계 |
| `analysis/02_prior_work.md` | 계보, 분석 폴더 간 관계, 자료 표 |
| `analysis/03_analysis.md` | 배치별 감소, 식 (1) 대 측정, 수락 길이, roofline, n-gram 주장, 오라클·결합 상한, 통계, 메모리, 결론 범위 |
| `analysis/04_code_verification.md` | 논문 ↔ 공개 코드 대조 D1–D14, 주장 판정 C1–C12 |
| `analysis/extract_figs.py`, `figs_points.json` | PDF 벡터 도형에서 그림의 점 읽기 |
| `analysis/recompute.py`, `recompute_results.json` | 모든 재계산 |
| `analysis/fig7_grid.json` | Fig. 7 히트맵의 인쇄된 값과 구간별 요청 수 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 |

## 재실행

```bash
# 논문 PDF(proceedings, 15.7 MB)를 paper/paper.pdf로, 시뮬레이터 트레이스(8.8 MB)를 repo/simulator로 받는다
curl -L -o paper/paper.pdf "https://proceedings.mlsys.org/paper_files/paper/2026/file/554e056fe2b6d9fd27ffcd3367ae1267-Paper-Conference.pdf"
git clone --depth 1 https://github.com/SpecDecode-Bench/simulator repo/simulator
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd analysis
python3 -I extract_figs.py ../paper/paper.pdf --with-fig17   # 약 3초, 메모리 약 0.6 GB
python3 -I recompute.py                                     # 약 4초
python3 -I plot_figures.py                                  # 약 5초
```

스크립트는 이 폴더 기준 상대 경로를 읽습니다(`paper/`, `repo/simulator/data/`).

## 출처와 라이선스

논문은 arXiv CC BY 4.0이고 분석한 proceedings PDF의 고지는 "Copyright 2026 by the author(s)"뿐입니다. 시뮬레이터 저장소(SpecDecode-Bench/simulator)에는 라이선스 표기가 없어 코드와 트레이스를 이 폴더에 넣지 않았고, `recompute.py`에는 적합 계수 숫자와 출처 주석만 있습니다. 원문 PDF와 공식 코드는 포함하지 않습니다.
