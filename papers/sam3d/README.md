# SAM 3D (arXiv:2511.16624, CVPR 2026 구두) 분석 노트

SAM 3D Team(Meta Superintelligence Labs)의 단일 이미지 3D 물체 복원 모델을 논문 표, 그림에서 읽은 값, 공식 코드(`facebookresearch/sam-3d-objects` `main`)로 다시 확인했습니다. 모델 추론, 체크포인트·벤치마크 다운로드, 코드 실행은 하지 않았습니다. 논문은 `https://arxiv.org/abs/2511.16624`, 프로젝트는 `https://ai.meta.com/sam3d/`, 코드는 `https://github.com/facebookresearch/sam-3d-objects`에서 볼 수 있습니다.

## 요약

- 그림 8의 선호 막대는 순차 토너먼트의 승자 비율로 보입니다(실제 영상 물체 77.1-88.0%, 장면 72.5-85.5%). 나머지 합 대비 비는 2.6-7.3:1이고, 독립·동일 세기를 가정한 일대일 환산은 5.9-13.7:1입니다. 초록의 "최소 5:1"은 막대 비로는 재현되지 않습니다. 평가자 수, 표본 수, 신뢰구간이 논문에 없습니다.
- 표 9(시험 시점 배치 최적화)의 ADD-S@0.1은 k/554 격자와 맞아 수락된 554개만의 값으로 읽히고, 수락 기준이 보고 지표(2D IoU)와 같아 그 개선은 구성상 보장됩니다. 성공률은 순 +4개입니다.
- 표 7의 두 행이 표 4의 행과 수치가 같고 라벨이 모순됩니다. 독립 제거는 한 행입니다.
- 주석 규모는 영상 수 100만(본문), 36만(A.1), 50만(표 5)이 공존합니다. 학습 가능 형상 3.14M 중 SFT는 0.5-0.6M, 선호 7M 중 DPO는 44K입니다. 사람 시간 하한은 약 123,400시간입니다.
- 형상·배치 이득은 큽니다(SA-3DAO F1 x1.44, 같은 형상의 FoundationPose 비교에서 ADD-S@0.1 +0.118, +0.215).
- 공개 코드는 추론용이고 데이터 엔진, DPO 손실, 학습 루프는 없으며 기본 추론은 증류가 꺼진 25단계입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 학습 단계, 데이터 엔진, 실험 위치, 한계 |
| `analysis/02_prior_work.md` | 계보, 구성 요소 출처, 가까운 대안, 자료 표 |
| `analysis/03_analysis.md` | 식 검산, 선호 평가 통계, 표 재계산, 표 9, 주석 규모 감사, 절제, Elo |
| `analysis/04_code_verification.md` | 코드 대조 D1-D10, 주장 검증 C1-C10 |
| `analysis/sam3d_checks.py`, `sam3d_checks_results.json` | 표 재계산, 정수 격자 검사, 환산(표준 라이브러리 + numpy) |
| `analysis/read_fig8.py`, `read_fig10.py` | 그림 8, 10의 막대를 픽셀로 읽는 스크립트 |
| `analysis/r2_tournament_sensitivity.py` | 경쟁 모델 세기 불균등에서의 토너먼트 환산 민감도(정확한 열거, 결과 JSON 포함) |
| `analysis/plot_figs.py` | 그래프 |
| `report/figures/` | 우리가 그린 그래프 3장 |

## 재실행

```bash
# numpy, matplotlib 필요
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 analysis/sam3d_checks.py        # 표 재계산, 격자 검사, 환산 (수 초)
python3 analysis/plot_figs.py           # 그래프 (위 스크립트를 먼저 실행)
```

`sam3d_checks.py` 안의 표 값은 논문 PDF에서 손으로 옮겼으니 원문과 대조해 쓰세요. 그림 8, 10, 16에서 읽은 값은 막대를 픽셀로 잰 것이라 읽기 오차(±0.5퍼센트포인트, ±5 Elo, ±2)가 있습니다. `read_fig8.py`, `read_fig10.py`의 입력은 논문 PDF를 `pdftoppm`으로 렌더한 PNG이며 논문 PDF와 그림은 이 폴더에 넣지 않았습니다.

## 출처와 라이선스

논문은 arXiv 비독점 배포 라이선스(CC BY 아님)라서 논문 그림을 넣지 않았고, 그림 8·10에서 읽은 값으로 직접 다시 그린 차트만 넣었습니다. 공식 코드(SAM License)와 가중치는 옮기지 않았고 결과 JSON은 우리가 계산한 집계입니다.
