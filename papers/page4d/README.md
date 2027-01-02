# PAGE-4D (arXiv:2510.17568, ICLR 2026 포스터) 분석 노트

*PAGE-4D: Disentangled Pose and Geometry Estimation for VGGT-4D Perception* (arXiv v8, 2026-08-04)를 파라미터·미세조정 비율 산술, 식 4·5 검산, 표 1–5·7 재계산, 같은 모델을 다른 논문이 잰 값과의 대조, 판 사이 표 변경 추적, 시퀀스 수 문턱, 공개 코드 정적 대조로 분석한 자료입니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC BY가 아님. 논문은 arXiv:2510.17568에서 받을 수 있습니다). 그래프는 모두 우리가 그린 것입니다.

## 요약

- **모델 추론, 체크포인트 다운로드, 공식 코드 실행은 이 분석에서 하지 않았습니다.** 검산과 표 재계산은 수 초에 돕니다. 데이터는 MPI Sintel 정답 카메라와 깊이 26장만 받아 식 4의 상수를 계산했습니다(원자료는 넣지 않음).
- **식 4의 빠진 상수는 실제 Sintel 기하에서 대체로 0.1–1.0이고 위쪽은 1.4에서 잘립니다**(평가 14개 시퀀스 중앙값 0.63). 약한 경우의 92%는 깊이비가 아니라 광선과 이동 방향의 각 때문입니다.
- **VGGT 대비 개선의 42–59%(Abs Rel)는 마스크 없는 미세조정 몫입니다.** 기준선 VGGT 값은 다른 논문(π³)의 측정보다 Sintel에서 62%, Bonn에서 88% 나쁩니다.
- **서론의 Sintel ATE 0.143은 v5까지의 값이고 v8 표는 0.178입니다.** Bonn 4칸은 CUT3R가 더 좋습니다. 공개 평가는 마스크를 끈 추론이고 갱신 대상은 20블록(20.1%)입니다.
- **식 5의 O(N) 마스크 구현은 정확하나 rank 1이고 편향이 ±32의 하드 선택입니다.**

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 방법(식 1–7), 학습, 실험표 요약, 한계 |
| `analysis/02_prior_work.md` | 구성 요소별 출처, 가까운 대안, 자료 표 |
| `analysis/03_analysis.md` | 파라미터·비율, 식 검산, 마스크 스케줄, 표 재계산, 기준선 대조, 시퀀스 수 문턱 |
| `analysis/04_code_verification.md` | 논문 대 공개 코드 대조, 라이선스, 학회 확인, 주장 검증 |
| `analysis/page4d_checks.py` | 모든 재계산과 토이 (numpy, scipy, torch CPU) |
| `analysis/sintel_ratio.py`, `sintel_ratio_results.json` | 식 4의 비례 상수를 Sintel 정답 카메라·깊이로 계산(집계값만) |
| `analysis/plot_figures.py` | 그래프 세 장 생성 (matplotlib) |
| `report/figures/` | 그래프 세 장 |

## 재실행

```bash
pip install matplotlib numpy scipy torch
cd analysis && python3 page4d_checks.py && python3 plot_figures.py
```

## 출처와 라이선스

- MPI Sintel 정답 카메라·깊이는 비상업 과학 연구용 라이선스(sintel.is.tue.mpg.de/license)라 원자료를 넣지 않고 파생 통계만 넣었습니다.
- 논문은 arXiv에 비독점 배포 라이선스로 올라 있고 CC BY가 아니라서 논문 그림과 원문 PDF를 넣지 않았습니다.
- 공식 코드 `github.com/kaichen-z/PAGE4D`(파일별 라이선스, 비상업 연구 조항 포함, 커밋 71a36efe83d57f9adcc7d62fc1370528f30dfc77)는 읽기만 했고 이 폴더에 코드를 넣지 않았으며 실행하거나 설치하지 않았습니다. 가중치와 데이터셋은 받지 않았습니다.
- 기준선 대조에는 π³ 논문(arXiv:2507.13347)의 표를 읽었습니다.
