# 3ViewSense (arXiv:2603.07751) 분석 노트

*3ViewSense: Spatial and Mental Perspective Reasoning from Orthographic Views in Vision-Language Models*(Zhan, Lai, Liu, Lin, Li, Cai, Lin, Huang, Zheng, ICML 2026 구두)의 **인쇄된 표를 다시 계산**하고, 부록의 세 시점 유일성 정리를 전수 검산하고, 공개 문항 수로 표본 오차를 계산하고, 공식 저장소(github.com/Jasaxion/3ViewSense, 커밋 9439d90)를 **정적으로만** 읽어 논문과 대조한 자료입니다. **모델 추론, 학습, 체크포인트·데이터 다운로드, 설치, 공식 코드 실행, API 호출은 하지 않았습니다.** 분석 판은 arXiv v3(2026-10-03)입니다. 논문은 arXiv 비독점 배포 라이선스라 논문 그림은 싣지 않았고 직접 그린 그래프만 있습니다. 원문은 arxiv.org/abs/2603.07751에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 판본, 문제, 방법, 실험, 주장별 근거 위치, 한계 |
| `analysis/02_prior_work.md` | 계보, 구성 요소별 출처, 공개 자료 표 |
| `analysis/03_analysis.md` | 정리 전수 검산, 표 정합, 문항 수 정합, 표본 오차, 통제 점검, 판 사이 비교 |
| `analysis/04_code_verification.md` | 논문 대 코드 차이 D1-D10, 일치 K1-K4, 주장 검증 C1-C10 |
| `analysis/recompute.py`, `recompute_results.json` | 표 재계산, 문항 수 정합(GRIM), Wilson, z와 Holm, 최소 검출 효과, v1 대 v3 |
| `analysis/uniqueness_check.py`, `uniqueness_check_results.json` | 정리 A.2 전수 검산 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 세 장 |

## 재실행

두 계산 스크립트는 논문 표의 인쇄값만 쓰므로 입력 파일이 없습니다(표준 라이브러리). 그래프만 matplotlib이 필요합니다.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd analysis
python3 -I recompute.py
python3 -I uniqueness_check.py
python3 -I plot_figures.py
```

`recompute.py`는 수 초, `uniqueness_check.py`는 격자 85만 개를 나열해 수십 초에 피크 메모리 약 414 MB입니다. 난수는 쓰지 않고 시뮬레이션은 없습니다.

## 출처와 라이선스

논문은 arXiv 비독점 배포 라이선스입니다. 공식 코드는 Apache-2.0이지만 이 폴더에는 넣지 않았고, 원문 PDF도 포함하지 않습니다. 이 폴더의 분석과 스크립트는 논문의 인쇄된 표와 공개 코드의 읽은 내용을 바탕으로 다시 계산한 것입니다.
