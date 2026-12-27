# Mixture-of-Transformers (arXiv:2411.04996) 분석 노트

Meta AI의 TMLR 2025 논문(arXiv v2)을 검증 모드로 분석한 노트입니다. 공식 저장소는 튜토리얼과 모듈 3개뿐이라 학습·평가·기준선 코드가 없어서, **논문의 표와 그림 라벨을 다시 읽고 식 (2)(3)을 작은 텐서로 구현해 확인했습니다.** 계산은 표준 라이브러리 산술과 PyTorch CPU 항등식 확인이고 모두 1초 미만입니다. **모델 추론, 학습, 합성 시뮬레이션, 가중치 다운로드는 하지 않았습니다.** arXiv 라이선스가 CC BY가 아니라서 논문 그림과 원문 PDF는 넣지 않았고, 그림은 모두 직접 그린 것입니다.

## 학회 표기

TMLR 2025. TMLR 공식 논문 목록(jmlr.org/tmlr/papers/, 2026-12-27 확인)에서 제목과 저자를 확인했습니다. OpenReview 판은 접근 확인 요구로 열지 못했습니다.

## 검증 결과 (요약)

- 토큰당 행렬곱 FLOPs가 모달리티 비율과 무관하게 밀집과 같고(7,864,320 = 7,864,320), 모달리티별로 묶은 계산이 식 (2)의 토큰별 계산과 최대 오차 6e-15로 일치합니다. 파라미터는 모달리티 수 K배입니다.
- 표 1, 3, 4, 5의 토큰 수가 전부 맞고, Chameleon 모델 크기 6개가 어휘 65,536과 SwiGLU 규칙으로 센 총 파라미터와 0.4% 안에서 맞습니다.
- 헤드라인 "FLOPs 55.8%"는 7B 텍스트 훈련 손실의 step-matching 비율(0.558)이고 같은 실험의 이미지는 0.348, 전체 0.455입니다. 평가는 손실뿐이고 시드가 없으며 모든 곡선이 한 번의 실행입니다.
- "MoE-4x가 모든 설정에서 파라미터가 더 많다"는 서술은 모달리티 둘에서만 맞고 음성 포함(K=3)에서는 7B 기준 19.43B 대 19.46B로 같습니다. 논문 §6.1의 FFN 3D²는 실제 8.0-9.0D²와 다릅니다.
- "이점이 규모와 함께 커진다"(그림 24 캡션)는 라벨과 반대(이미지 s 0.199 → 0.348)이고, 벽시계 47.2%·75.6%는 스텝 비율에 상수 1.355를 곱한 값입니다.
- 같은 세 모델의 FID가 그림 11과 12에서 5.4 어긋나고, 음성 범위 15.1-33.6%는 패널 라벨 15.1-19.9%입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험 표, 한계, 판본 |
| `analysis/02_prior_work.md` | 계보, 구성 요소별 출처, 자료 표 |
| `analysis/03_analysis.md` | 파라미터·FLOPs 산술, 헤드라인 해체, 표 재계산 |
| `analysis/04_code_verification.md` | 논문과 공식 저장소·논문 내부의 차이 D1-D16, 주장 검증 C1-C16 |
| `analysis/mot_arith.py`, `mot_arith_results.json` | 산술 검산(표준 라이브러리)과 결과 |
| `analysis/mot_toy.py`, `mot_toy_results.json` | 식 (2)(3)의 구조 항등식 7개(PyTorch CPU)와 결과 |
| `analysis/plot_figs.py` | 그래프 |
| `report/figures/` | 직접 그린 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/mot_arith.py
python3 -I analysis/plot_figs.py        # matplotlib
python3 -I analysis/mot_toy.py          # torch가 있는 python으로 (CPU, float64, 시드 고정)
```

논문 그림에서 읽은 step-matching 비율은 `mot_arith.py`의 표에 값으로 적혀 있습니다(출처: 그림 5, 6, 8, 9, 10, 12, 18, 19, 24, 25의 범례 라벨).

## 출처와 라이선스

논문은 arXiv nonexclusive-distrib 1.0 라이선스라 그림을 싣지 않았습니다. 이 폴더의 분석과 스크립트는 논문의 표와 그림 라벨에서 다시 계산한 것입니다. 공식 저장소(facebookresearch/Mixture-of-Transformers)는 BSD-3-Clause이며 정적으로만 읽었고 이 노트에 포함하지 않았습니다.
