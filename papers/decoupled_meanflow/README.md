# Decoupled MeanFlow (arXiv:2510.24474) 분석 노트

*Decoupled MeanFlow: Turning Flow Models into Flow Maps for Accelerated Sampling*(Lee, Yu, Shin, KAIST, ICLR 2026 포스터)의 표 재계산, 학습 시드 변동계수 가정 아래의 구별 점검, 시간 제안 분포·CTM 샘플러·손실식의 유도 검산, 정확한 flow map의 시각 의존, 공식 PyTorch 코드(`kyungmnlee/dmf`) 정적 대조를 모은 자료입니다. **모델 학습·추론, 시뮬레이션, 설치, 코드 실행, 가중치·데이터 다운로드는 하지 않았습니다.** 논문이 CC BY-NC-ND 4.0이라 논문 그림은 넣지 않고 직접 그린 차트만 넣었습니다. 공식 코드에는 라이선스가 없어 코드는 옮기지 않았고 `analysis/04`에는 파일 이름과 줄 번호만 적었습니다. 원문은 arxiv.org/abs/2510.24474(v1)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법(식 번호), 실험 설정과 결과 위치, 한계, 판본·학회·라이선스 |
| `analysis/02_prior_work.md` | 계보, 구성 요소 출처, 비교 대상, 코드·가중치 표 |
| `analysis/03_analysis.md` | 파라미터·FLOPs 산술, 시드 잡음 점검, 표 3·4 주장 점검, 시간 제안 분포, 계산량·NFE, 가이던스·샘플러, 손실식 |
| `analysis/04_code_verification.md` | 공식 코드 대조: 일치 K1-K11, 차이 D1-D10(정적 읽기) |
| `analysis/dmf_recompute.py`, `dmf_recompute_results.json` | 표 재계산, 구적, sympy 유도, 비용 모델 스크립트와 결과 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/dmf_recompute.py
python3 -I analysis/plot_figures.py
```

스크립트는 CPU 한 스레드에서 각각 수 초이고 메모리는 약 12 MB입니다(numpy, scipy, sympy, matplotlib 필요). 입력은 스크립트에 옮겨 적은 논문 표이고, 난수는 텐서 모양을 확인하는 한 곳에만 쓰며 값은 결과에 영향이 없습니다. 시드 잡음은 외부 요약에서 온 변동계수 1–2%의 **가정**이며 이 모델에서 측정한 값이 아닙니다.

## 출처와 라이선스

논문은 CC BY-NC-ND 4.0입니다. 공식 저장소 `github.com/kyungmnlee/dmf`에는 라이선스 파일이 없습니다(2026-12-26 확인). 이 폴더의 분석과 스크립트는 논문 표를 다시 계산하고 코드를 읽은 결과이며 원문 PDF와 논문 그림, 공식 코드는 포함하지 않습니다.
