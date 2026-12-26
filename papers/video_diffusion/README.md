# Video Diffusion Models (arXiv:2204.03458) 분석 노트

Ho, Salimans, Gritsenko, Chan, Norouzi, Fleet, *Video Diffusion Models* (Google, NeurIPS 2022 포스터)를 구현 모드로 분석한 노트입니다. 분해 시공간 블록(1x3x3 합성곱, 공간 attention, 시간 attention)의 결정적 성질은 차원 16의 무작위 초기화 블록(시드 고정)으로, 재구성 유도(식 7, 8)는 가우스 데이터의 닫힌 식으로 확인했습니다(PyTorch, float64, CPU, 학습 없음, 표본 평균 없음, pytest 72개). 논문 원문 PDF와 논문 그림은 넣지 않았습니다(원문은 arXiv:2204.03458). 저자 모델과 코드는 공개되지 않았습니다.

## 검증 결과 (요약)

- 시간 attention을 단위행렬로 고정하면 프레임별 독립 처리이고(1e-12), 영상 뒤에 독립 이미지를 붙이고 블록 대각 마스크를 걸면 영상 출력이 이미지에 영향받지 않습니다. 블록 하나의 수용 영역이 전체 시공간입니다.
- 분해 대 전체 3D attention의 점수 쌍 수 비는 정확히 F*HW/(F+HW)이고 논문 설정에서 UCF101 12.8-15.8배, 텍스트-영상 9x128x128 7.9-8.9배입니다. 분해가 전체 3D보다 낫다는 절제 실험은 논문에 없습니다.
- 재구성 유도(식 7)는 정확한 조건부 평균에서 사후 공분산을 (sigma^2/alpha^2)I로 바꾼 근사이고 wr=1은 보정을 모자라게 합니다(고윳값 >= 1). t가 작거나 사전분포가 평평하면 정확하고 높은 잡음에서는 크게 틀립니다. 식 8의 2x2 평균 풀링은 보정을 4배 모자라게 합니다.
- 식 6 아래 문장 eps = (z - x̂)/sigma 에는 alpha가 빠져 있습니다(올바른 식은 (z - alpha x̂)/sigma).
- 표 4의 공동 학습 개선(FVD 202 -> 58)은 계산량이 25-50% 늘어난 조건이고 기울기 분산은 측정되지 않았습니다. v1에서 v2로 UCF101 FID가 330에서 295로 바뀌었습니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 방법(식 1-8), 실험 표, 한계, v1 대 v2 차이 |
| `analysis/02_prior_work.md` | 구성 요소 출처, 후속 연구(초록 수준), 자료 |
| `analysis/03_analysis.md` | 구조 성질, 계산량 산술, 재구성 유도 닫힌 식, 식 8 풀링 인수, 표 재계산, 정오표 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C12 |
| `analysis/minimal_impl.py` | 최소 구현 (분해 시공간 블록, 이미지 마스크, 가우스 재구성 유도) |
| `analysis/test_minimal_impl.py` | pytest 72개 (약 0.5초) |
| `analysis/theory_check.py`, `theory_results.json` | 계산량 표, 연산자 오차 표, 인쇄된 표 재계산 |
| `analysis/plot_theory.py`, `figures/vd_checks.png` | 차트 (우리가 그림) |

## 재실행

```bash
pip install torch pytest matplotlib numpy
cd analysis
python3 -m pytest test_minimal_impl.py -q    # 72 passed
python3 theory_check.py                       # theory_results.json
python3 plot_theory.py                        # ../figures/vd_checks.png
```

## 출처와 라이선스

- 논문: arXiv 2204.03458 (v2), arXiv abs 페이지의 라이선스는 arXiv 비독점 배포 라이선스라 논문 그림은 넣지 않았고 차트는 직접 그렸습니다.
- 학회: NeurIPS 2022 포스터(neurips.cc 공식 목록과 proceedings.neurips.cc에서 제목, 저자, 날짜 확인).
- 저자 공식 코드는 없습니다.
