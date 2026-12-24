# One Scene, Two Depths (arXiv:2606.29600) 분석 노트

*One Scene, Two Depths: Probing Geometric Ambiguity in Monocular Foundation Models*(Xu, Xue, Li, Li, Yang, Zhang, Johnson-Roberson, Huang, ECCV 2026 스포트라이트)의 **인쇄된 표를 다시 계산**하고, 공식 저장소(github.com/Xiaohao-Xu/Ambiguity-in-Space, 커밋 f4ce73f)를 **정적으로만** 읽어 논문과 대조한 자료입니다. **모델 추론, 이미지 데이터 다운로드, 설치, 공식 코드 실행은 하지 않았습니다.** 분석 판은 arXiv v1(2026-06-28)입니다. 논문은 CC BY 4.0이지만 논문 그림 대부분이 이미지 시각화라 논문 그림은 싣지 않았고 직접 그린 그래프만 있습니다. 원문은 arxiv.org/abs/2606.29600에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 정의(식 1-5), 실험, 주장별 근거 위치, 한계, 판본과 학회 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 자료 표(라이선스, 별, 크기) |
| `analysis/03_analysis.md` | 표 재계산, 표본 오차, Fréchet 범위, 두 모델 RGB 쌍 하한, 연산자·모델 비교, 탐침 통제 점검 |
| `analysis/04_code_verification.md` | 논문 대 코드 차이 D1-D10, 일치 K1-K5, 주장 검증 C1-C17 |
| `analysis/recompute.py`, `recompute_results.json` | 인쇄된 표 재계산과 통계 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 세 장 |

## 재실행

입력은 논문 표에 인쇄된 숫자뿐이라 데이터 다운로드가 필요 없습니다(표준 라이브러리만 쓰고, 그래프는 matplotlib).

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/recompute.py
python3 -I analysis/plot_figures.py
```

각 스크립트는 CPU에서 수 초이고 메모리는 15 MB 안팎입니다. 난수는 쓰지 않고 시뮬레이션은 없습니다.

## 출처와 라이선스

논문은 CC BY 4.0입니다. 공식 코드는 저장소에 라이선스 파일이 없고(논문 부록은 Apache-2.0이라고 적음), MD-3k 데이터는 HF 카드가 `license: other`이며 이미지는 GDD의 별도 약관을 따르므로 이 폴더에 넣지 않았습니다. 이 폴더의 분석과 스크립트는 논문의 인쇄된 표와 공개 코드의 읽은 내용을 바탕으로 다시 계산한 것이며 원문 PDF는 포함하지 않습니다.
