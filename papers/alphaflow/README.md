# AlphaFlow (arXiv:2510.20771) 분석 노트

*AlphaFlow: Understanding and Improving MeanFlow Models*(Zhang 외, Snap Inc.·미시간 대학, ICLR 2026 포스터)의 분해·통합 정리 검산(sympy), 기울기 코사인 주장의 닫힌 식 점검, 인쇄된 표 재계산과 잡음 가정 아래 구별 가능성, 공식 PyTorch 코드 정적 대조를 정리한 자료입니다. **학습, 모델 추론, 설치, 공식 코드 실행, 체크포인트·데이터 다운로드는 하지 않았습니다.** 논문은 CC BY 4.0이라 도식과 차트(그림 2–5)만 넣었고 나머지 그래프는 직접 그렸습니다. 공식 코드(Snap Inc. 비상업 라이선스)는 넣지 않았습니다. 원문은 arxiv.org/abs/2510.20771에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법(식 번호), 실험(표 번호), 주장 A1-A9, 한계 |
| `analysis/02_prior_work.md` | 계보, 구성 요소 출처, GitHub·체크포인트 표 |
| `analysis/03_analysis.md` | 식 검산, 기울기 코사인, 적응 가중, 표 재계산, 구별 가능성, 계산량, FM 사전학습의 몫 |
| `analysis/04_code_verification.md` | 논문 대 코드 대조 K1-K10, D1-D11, 주장 검증 C1-C11 |
| `analysis/*.py`, `*_results.json` | 검산·재계산 스크립트와 결과 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd analysis
python3 -I derivation_check.py && python3 -I gradient_cos_check.py && python3 -I paper_tables.py && python3 -I plot_figures.py
```

스크립트는 CPU 한 스레드에서 각각 수 초이고 메모리는 약 15 MB 이하입니다(numpy, scipy, sympy, matplotlib 필요). `plot_figures.py`는 결과 JSON을 읽고 `report/figures/`에 그림을 씁니다.

## 출처와 라이선스

논문은 CC BY 4.0입니다. 공식 저장소는 github.com/snap-research/alphaflow(Snap Inc. 비상업 라이선스)이며 이 폴더에는 포함하지 않았습니다. 이 폴더의 분석과 스크립트는 논문 표를 다시 계산한 것이며 원문 PDF는 포함하지 않습니다.
