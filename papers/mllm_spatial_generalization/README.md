# On the Generalization Capacities of MLLMs for Spatial Intelligence (arXiv:2603.06704) 분석 노트

Zhang, Li 외(ICLR 2026 구두)를 검증 모드로 분석한 노트입니다. 논문의 식과 표를 다시 계산하고 공식 코드(Vegetebird/CA-MLLM, 커밋 b59a219)를 정적으로 대조했습니다. **모델 학습, 추론, 가중치 다운로드, 설치는 하지 않았습니다.** 공개 평가 주석 JSON 8개(61 MB)만 받아 집계했습니다. 논문은 CC BY-SA 4.0이라 차트인 논문 그림 3, 6을 출처와 함께 넣었고(장면 이미지가 든 그림은 넣지 않음) 나머지 그림은 직접 그렸습니다. 원문 PDF와 공식 코드는 넣지 않았습니다(arxiv.org/abs/2603.06704).

## 검증 결과 (요약)

- 핀홀 산술은 맞습니다. 결합 스케일링 오차 3.4e-16, 영상 전체를 보존하는 두 변환(균일 스케일, Z축 신축과 초점 스케일) 오차 1e-13 이하입니다. "풀 수 없는 모호성"은 과장입니다. 직교하는 두 방향의 소실점에서 초점이 577.0으로 정확히 복원되고 논문 자신도 UniDepth로 내재 행렬을 추정합니다.
- 리사이즈 s에서 카메라 비인식 모델의 오차는 가로 불변, 깊이만 Z/s입니다. 3D IoU 0.25는 깊이 방향 어긋남 t = |δ|/d ≤ 0.6과 같고, 표 1의 하락 비 1.52, 1.56이 모형의 1.5와 맞습니다. 확대와 축소를 같은 모수로 맞추면 오차가 한 쪽씩의 2-6배입니다.
- 그림 6(그림에서 읽은 값)의 이득은 배율 1.0에서 없고(-0.8, +0.4, -0.2점) 바뀐 배율에서 +7에서 +45점입니다. 평가 배율 0.5-1.5가 코드의 학습 증강 범위 U(0.5, 1.5)와 같고 기준선에는 증강이 없으며 시드가 하나입니다.
- 표 5는 가산 예측 +9.0 대 관측 +13.0이나 8칸 중 2칸이 없고 "사전만" 칸도 코드상 내재 행렬 조건입니다.
- SPAR-Bench 평균 68.35는 20과제 평균과 일치하나 VSI-Bench 46.8은 4위(VG-LLM 47.3과 z -0.41), CV-Bench-3D 90.7은 3위, BLINK 평균 1위는 다시점 +33.1 한 칸이고 공간관계는 10개 중 꼴찌입니다.
- 코드: 카메라 입력이 광선이 아닌 [(u-c)/100, f/100], 증류 손실 없이 동결 UniDepth를 추론마다 실행, 평가 지표가 클래스 평균 F1이며 클래스 목록에 lamp 중복이 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 자료 표 |
| `analysis/03_analysis.md` | 핀홀 산술, 표 재계산, 표본 오차 민감도 |
| `analysis/04_code_verification.md` | 논문 대 코드 D1-D12, 주장 검증 C1-C14 |
| `analysis/mllm_spatial_checks.py`, `mllm_spatial_checks_results.json` | 검산 스크립트와 결과 |
| `analysis/r1r2_annotation_check.py`, `r3_cate31_bound.py` (결과 JSON 포함) | 공개 평가 주석 집계와 cate31 점수 영향 상한 |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 논문 그림 3, 6과 직접 그린 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 analysis/mllm_spatial_checks.py && python3 analysis/plot_figs.py
```

검산은 CPU에서 1초 안팎이고 메모리는 약 20 MB입니다(numpy, scipy, matplotlib 필요). 그림 6의 값은 논문 그림의 데이터 라벨을 눈으로 읽은 값입니다. VSI-Bench의 과제별 문항 수와 BLINK, CV-Bench의 문항 수는 논문에 없는 공개 벤치마크의 값입니다.

## 출처와 라이선스

논문은 CC BY-SA 4.0입니다. 그림 3, 6은 이 라이선스에 따라 출처 표기와 함께 실었습니다.
