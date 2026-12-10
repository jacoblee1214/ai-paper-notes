# The Mask Is Not the Object / VODA (arXiv:2611.21383) 분석 노트

*The Mask Is Not the Object: Volumetric Supervision for 3D Gaussian Segmentation*(Jeonghwan Cho, Minsu Kim, Junyoung Hong, Seon Joo Kim, arXiv v1, NeurIPS 2026 포스터)의 표, 식, 통계, 공개 코드를 검증한 자료입니다. **학습, 모델 추론, 설치, 공식 코드 실행, 가중치·데이터 다운로드는 하지 않았고** 공개 코드(github.com/jhxcho/voda, 커밋 7c9bfce)는 정적으로만 읽었습니다. 논문은 arXiv 비독점 배포 라이선스(CC BY 아님)이고 그림 대부분이 장면 사진이라 논문 그림은 넣지 않았으며, 그림은 모두 직접 그린 차트입니다. 원문은 arxiv.org/abs/2611.21383(v1)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법(식 1-10), 평가 도구(식 11-18), 실험 표 요약, 주장 대 근거 위치, 한계, 판본과 학회 |
| `analysis/02_prior_work.md` | 계보, 구성 요소별 출처, 가까운 대안, 이 저장소 분석과의 관계, 코드·자료 표 |
| `analysis/03_analysis.md` | 표 합치성, 식 (1)-(2) 유도, 깊이 군집 장난감, RDE 구성 타당도, 시드·장면 군집 통계, 절제 해석 |
| `analysis/04_code_verification.md` | 공개 범위, 논문 대 코드 차이 D1-D8, 주장 검증 C1-C12, 논문 내부 불일치 N1-N7 |
| `analysis/voda_recompute.py`, `voda_results.json` | 표 재계산, sympy 유도, 장난감, 통계 스크립트와 결과 |
| `analysis/plot_figures.py`, `report/figures/` | 차트 다섯 장 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/voda_recompute.py
python3 -I analysis/plot_figures.py
```

스크립트는 CPU에서 각 1초 안팎이고 메모리는 약 13 MB입니다(numpy, scipy, sympy, matplotlib 필요). 입력은 스크립트에 옮겨 적은 논문 표와 식이고 난수, 재표집, 학습 반복은 쓰지 않습니다(구간은 t 분포와 이항의 해석식).

## 출처와 라이선스

논문은 arXiv 비독점 배포 라이선스입니다. 공개 코드 저장소에는 최상위 라이선스가 없고 `rasterization/`은 Inria 비상업 연구 라이선스이며 이 폴더에는 코드를 넣지 않았습니다. 이 폴더의 분석과 스크립트는 논문 표와 식을 다시 계산한 것이며 원문 PDF는 포함하지 않습니다.
