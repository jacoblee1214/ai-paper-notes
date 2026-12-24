# Point4D (arXiv:2609.09145, NeurIPS 2026 스포트라이트) 분석 노트

Jeon, Karhade, Ramanan, Tulsiani(CMU)의 "3D 질의 기반 긴 영상 4D 재구성"을 논문 표와 공식 코드(`point-4d/Point4D`, MIT, 커밋 `4da8153`)로 다시 확인했습니다. 모델 추론, 가중치·영상 다운로드, 코드 실행, 설치, API 호출은 하지 않았습니다. 논문은 `https://arxiv.org/abs/2609.09145`, 프로젝트는 `https://point-4d.github.io`, 코드는 `https://github.com/point-4d/Point4D`에서 볼 수 있습니다.

## 요약

- 표 1(200프레임 긴 영상)에서 피드포워드 4D 기준선 4종 대비 9칸 모두 1위지만, 반복 3D 추적기까지 넣으면 9칸 중 5칸 1위입니다. PointOdyssey EPE는 SpatialTrackerV2보다 24% 나쁩니다(0.616 대 0.498). 평균 순위는 1.56으로 1위입니다.
- 평가 시퀀스 수, 질의 수, 구간이 논문에 없고 공식 저장소에 평가 코드와 시퀀스별 결과가 없습니다. 16%대 EPE 차이가 구분되려면 시퀀스 수십~수백 개가 필요하다는 민감도를 냈습니다.
- 3D 좌표만 쓰는 변형은 Dynamic Replica에서 2D보다 나쁩니다(Survival 0.422에서 0.266). 임의 프레임 서술자와 묶일 때만 이득이며 두 설계를 분리한 통제가 없습니다. EPE 이득의 44-69%는 보이는 점에서 옵니다(우리 추정 분해).
- 평가 질의는 최대 5,000개(전 픽셀의 3.3%), 평가 길이는 최대 500프레임이고 피크 메모리가 없습니다. 산술로는 질의가 약 2천 개를 넘으면 디코더 비용이 인코더보다 큽니다. 공개 코드의 서술자 타일링은 전 픽셀에서 22.5 GB(bf16)를 만들고, 추론 API는 프레임 0 격자 질의만 받습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 결과, 주장, 판본과 학회 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 자료 표 |
| `analysis/03_analysis.md` | 재계산과 통계 점검 |
| `analysis/04_code_verification.md` | 코드 대조 D1-D10, 주장 검증 C1-C8 |
| `analysis/verify_tables.py`, `arch_cost.py`, `plot_figures.py` | 재계산, 산술, 그래프 |
| `analysis/*_results.json` | 결과(집계값만) |
| `report/figures/` | 우리가 그린 그래프 4장 |

## 재실행

```bash
# numpy, matplotlib 필요
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/verify_tables.py   # 표 재계산, 순위, 가시성 분해, 민감도
python3 -I analysis/arch_cost.py       # 토큰, 파라미터, FLOPs, KV 캐시 산술(추정)
python3 -I analysis/plot_figures.py    # 그래프(먼저 위 두 스크립트를 실행)
```

`verify_tables.py` 안의 표 값은 논문 PDF에서 손으로 옮겼으니 원문과 대조해 쓰세요. `arch_cost.py`의 값은 공개 설정에서 읽은 가정으로 계산한 추정이고 측정이 아닙니다.

## 출처와 라이선스

논문 그림은 쓰지 않았습니다(arXiv 라이선스가 비독점 배포이고 그림 대부분이 영상 위 궤적·점군 시각화입니다). 공식 코드(MIT)와 체크포인트는 옮기지 않았고 결과 JSON은 우리가 계산한 집계입니다. 초기화에 쓴 DA3-GIANT 가중치는 CC BY-NC 4.0이고 Point4D 체크포인트에는 라이선스 표기가 없습니다.
