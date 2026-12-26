# MAR (arXiv:2406.11838) 분석 노트

Li, Tian, Li, Deng, He, *Autoregressive Image Generation without Vector Quantization* (MIT CSAIL, Google DeepMind, Tsinghua, NeurIPS 2024 스포트라이트)를 구현 모드로 분석한 노트입니다. 공식 코드(LTH14/mar)의 구조를 작게 옮긴 무작위 초기화 모듈(PyTorch, float64, CPU, 학습·사전학습 가중치·데이터셋·표본 평균 없음)에 양방향 마스크 자기회귀, 인과 AR, AdaLN 확산 헤드, 코사인 일정과 재간격, 생성 순서 스케줄, CFG를 구현해 pytest 44개로 결정적 성질을 확인했습니다. 논문 표 1-6과 부록 B를 재계산했고, 공식 코드는 정적으로만 읽었습니다(실행 안 함). 논문 원문 PDF와 논문 그림, 공식 코드는 넣지 않았습니다(원문은 arXiv:2406.11838).

## 검증 결과 (요약)

- 표 1의 FID 60% 감소는 손실(교차 엔트로피 대 Diffusion Loss)과 토크나이저(VQ-16 대 KL-16)가 함께 바뀐 비교입니다. 표 2의 VQ-16 행으로 같은 토크나이저에서 손실만 바꾸면 FID가 8.79 -> 7.82(-11%), CFG를 쓰면 3.69 -> 3.64(-1.4%)입니다. 로그 FID 감소의 87%(CFG 없음)와 98%(CFG 있음)가 토크나이저 몫입니다.
- 래스터 인과 -> 무작위 인과 -> 무작위 양방향의 로그 FID 감소에서 양방향 attention의 몫이 Diffusion Loss 77.6%, 교차 엔트로피 76.6%입니다.
- 가우스 토큰의 닫힌 식: 식 (1)의 최소 손실은 차원당 ab*s2/(ab*s2 + 1 - ab)이고(구적과 일치) 고정 사후 분산은 100스텝에서 분산이 4.6% 부족하며(학습 분산이면 정확), 온도 tau를 잡음에 곱하면 분산이 tau^2배입니다(p^(1/tau)의 tau배가 아님).
- 마스크된 토큰 값은 조건 z에 비트 단위로 새지 않고, 새 토큰이 알려지면 이미 계산한 인코더 상태가 바뀌어 KV 캐시를 못 씁니다. 공식 코드의 확산 헤드는 영 초기화라 첫 스텝에 z로 가는 기울기가 정확히 0입니다.
- 64스텝 코사인 일정에서 앞 13스텝은 토큰 하나씩입니다. 생성 한 장의 트랜스포머 FLOPs는 KV 캐시 AR의 약 61배이고 순차 스텝은 256 -> 64입니다. 확산 헤드는 FLOPs의 7.5%이고 파라미터 수는 논문 표 4와 맞습니다(207.9/478.3/942.4M 대 208/479/943M).
- 공식 코드는 마스크 비율에 절단 정규(평균 0.867, 배치당 하나)를 쓰고 vlb 항과 학습 분산이 기본이며, 논문에 없는 기울기 자르기, 드롭아웃, 혼합 정밀도를 씁니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 방법, 표 1-6 요약, 한계, 판본 차이, 논문 안의 모호함 |
| `analysis/02_prior_work.md` | 구성 요소 출처, 계보, 후속 연구(arXiv 초록 수준), 자료 표 |
| `analysis/03_analysis.md` | 닫힌 식 검산, 구현이 확인한 성질, 스케줄, 파라미터·FLOPs 산술, 표 재계산 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C16, 공식 코드 대조 D1-D14 |
| `analysis/minimal_impl.py` | 최소 구현 (PyTorch) |
| `analysis/test_minimal_impl.py` | pytest 44개 (약 1초) |
| `analysis/recompute.py`, `recompute_results.json` | 표 재계산 (scipy 필요) |
| `analysis/plot_decomp.py`, `figures/mar_decomposition_schedule.png` | 손실 대 토크나이저 분해, 스텝별 예측 토큰 수 차트 (우리가 그림) |

## 재실행

```bash
pip install torch scipy pytest matplotlib numpy
cd analysis
python3 -m pytest test_minimal_impl.py -q    # 44 passed
python3 recompute.py                           # recompute_results.json
python3 plot_decomp.py                         # ../figures/mar_decomposition_schedule.png
```

## 출처와 라이선스

- 논문: arXiv 2406.11838, arXiv 비독점 배포 라이선스(abs 페이지 확인, CC BY 아님). 이 노트에는 논문 그림을 넣지 않았고 차트는 직접 그렸습니다.
- 학회: NeurIPS 2024 스포트라이트(neurips.cc 공식 목록과 Crossref에서 확인, DOI 10.52202/079017-1797).
- 공식 코드 LTH14/mar는 MIT 라이선스이며 이 노트에는 포함하지 않았습니다.
