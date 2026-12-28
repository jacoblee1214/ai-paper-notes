# π³ (arXiv:2507.13347, ICLR 2026 포스터) 분석 노트

Wang, Zhou 외(Shanghai AI Laboratory)의 "기준 시점 없는 순열 등변 다시점 기하 모델"을 논문 표, 공식 코드(`yyfz/Pi3`의 `main`, `training`, `evaluation` 브랜치), 작은 무작위 가중치 토이로 다시 확인했습니다. 모델 추론, 가중치·데이터 다운로드, 코드 실행은 하지 않았습니다. 논문은 `https://arxiv.org/abs/2507.13347`, 프로젝트는 `https://yyfz.github.io/pi3/`, 코드는 `https://github.com/yyfz/Pi3`에서 볼 수 있습니다.

## 요약

- 순열 등변성은 구조에서 정확히 나옵니다. 무작위 가중치 토이에서 24개 순열 전부의 오차가 float64 1.8e-15이고, 첫 뷰에 기준 토큰을 하나 넣으면 0.7-0.85로 깨집니다. 표 6의 π³ DTU 잔차 0.003은 이 토이로 설명되지 않고 평가 스크립트는 공개되어 있지 않습니다.
- 표 1의 VGGT 행(Re10K AUC@30 77.62)이 VGGT 논문의 자기 보고(85.3)와 달라, π³ 85.90과의 격차 +8.28이 +0.60이 될 수 있습니다. 공식 평가 코드는 모든 쌍을 한 풀에 모아 AUC를 내고 VGGT 논문은 범주 평균을 씁니다.
- 부록 표 10의 Chamfer 거리가 (Acc + Comp)/2 정의로 표 2·3에서 재계산되지 않는 칸이 30칸 중 10개이고, Fast3R 7-Scenes 희소 한 칸은 정의상 불가능한 값입니다. π³의 순위는 바뀌지 않습니다.
- 줄기는 VGGT 앞 18쌍으로 초기화됩니다. 처음부터 학습하면 π³ 단독은 VGGT보다 나쁩니다(표 8). 점 지도 평가는 장면 9-22개라서 작은 격차는 표본 수로 구별되지 않을 수 있습니다.
- 매개변수는 닫힌 식 958,696,732개로 체크포인트 메타데이터 958,696,738개와 6개 차이입니다. 가중치는 CC BY-NC 4.0입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 판본 비교, 문제, 방법, 실험표, 주장, 한계 |
| `analysis/02_prior_work.md` | 계보, 구성 요소 출처, 가까운 대안, 자료 표 |
| `analysis/03_analysis.md` | 등변성 토이, 게이지 불변성, 표 재계산, 표본 수 민감도, 절제, 그림 4, 매개변수·MAC |
| `analysis/04_code_verification.md` | 코드 대조 D1-D16, 주장 검증 C1-C11 |
| `analysis/pi3_checks.py`, `equivariance_toy.py`, `plot_figs.py` | 표 재계산, 토이, 그래프 |
| `analysis/r5_auc_aggregation.py` | 풀링 AUC 대 범주 평균 AUC의 닫힌 식 상한(공식 seq-id-map이 있으면 읽음) |
| `analysis/*_results.json` | 결과(집계값만) |
| `report/figures/` | 우리가 그린 그래프 3장과 논문 그림 4 |

## 재실행

```bash
# torch(CPU), numpy, matplotlib 필요
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 analysis/pi3_checks.py          # 표 재계산, 표본 수 민감도, 매개변수·MAC (표준 라이브러리)
python3 analysis/equivariance_toy.py    # 무작위 가중치 토이, 수 초
python3 analysis/plot_figs.py           # 그래프 (위 두 스크립트를 먼저 실행)
```

`pi3_checks.py` 안의 표 값은 논문 PDF에서 손으로 옮겼으니 원문과 대조해 쓰세요. VGGT 자기 보고 값(85.3, 88.2)과 FLARE 값은 VGGT 논문 표 1에서 가져왔습니다. 표본 수는 공식 평가 브랜치(`97ce97b`)의 seq-id-map에서 셌습니다.

## 출처와 라이선스

논문은 arXiv에서 CC BY 4.0으로 배포됩니다. 논문 그림은 도식·차트인 그림 4 하나만 넣었고(출처 표기), 장면·점 구름·렌더가 든 나머지 그림은 넣지 않았습니다. 공식 코드(BSD-3-Clause)와 가중치(CC BY-NC 4.0)는 옮기지 않았고 결과 JSON은 우리가 계산한 집계입니다.
