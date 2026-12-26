# VAR (arXiv:2404.02905) 분석 노트

*Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction*(Tian 외, 베이징대·ByteDance, NeurIPS 2024 구두·최우수 논문상)의 스케일링 법칙 재적합(그림 5, 6의 PDF 벡터에서 점을 읽음), 파라미터·토큰·복잡도·MAC·학습 계산량 산술, FID 비교 점검, v1·v2 비교, 공식 코드(`FoundationVision/var`, MIT) 정적 대조를 모은 자료입니다. **모델 학습·추론, 시뮬레이션, 설치, 코드 실행, 가중치·데이터 다운로드는 하지 않았습니다.** 논문은 CC0 1.0이고 회사 저작권 고지가 없어 사진이 없는 차트(그림 3, 5, 6)만 넣었고 나머지 그림은 직접 그렸습니다. 공식 코드는 옮기지 않았고 `analysis/04`에는 파일 이름과 줄 번호만 적었습니다. 원문은 arxiv.org/abs/2404.02905(v2)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법(식 번호), 실험 위치, 한계, 판본·학회·라이선스 |
| `analysis/02_prior_work.md` | 계보, 구성 요소 출처, 이후 문헌, 코드·가중치 표 |
| `analysis/03_analysis.md` | 산술, 스케일링 법칙 재적합, FID 점검, 표 3 |
| `analysis/04_code_verification.md` | 공식 코드 대조: 일치 K1-K11, 차이 D1-D11 |
| `analysis/var_recompute.py`, `var_recompute_results.json`, `var_points.csv` | PDF 벡터에서 읽은 점과 재적합 스크립트, 결과 |
| `analysis/plot_figures.py`, `report/crop_figures.py`, `report/figures/` | 그래프와 논문 차트 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
curl -L -o paper/paper.pdf https://arxiv.org/pdf/2404.02905v2
python3 -I analysis/var_recompute.py && python3 -I analysis/plot_figures.py
```

스크립트는 CPU 한 스레드에서 수 초, 메모리 약 13 MB입니다(numpy, scipy, pymupdf, matplotlib 필요). 평가 시드 변동은 외부 요약에서 온 변동계수 1-2%의 **가정**이며 이 모델에서 측정한 값이 아닙니다.

## 출처와 라이선스

논문은 CC0 1.0입니다. 공식 저장소 `github.com/FoundationVision/VAR`는 MIT입니다(2026-12-26 확인). 이 폴더는 원문 PDF와 공식 코드를 포함하지 않습니다.
