# CoTracker3 (arXiv:2410.11831, ICCV 2025 하이라이트) 분석 노트

Karaev, Makarov, Wang, Neverova, Vedaldi, Rupprecht(Meta AI, Oxford VGG)의 CoTracker3를 논문 표 1–10과 그림 1, 공식 코드(`facebookresearch/co-tracker`, 커밋 `82e02e8`)로 다시 확인했습니다. 모델 추론, 학습, 체크포인트·데이터 다운로드, 코드 실행은 하지 않았습니다. 논문은 `https://arxiv.org/abs/2410.11831`, 프로젝트는 `https://cotracker3.github.io`, 코드는 `https://github.com/facebookresearch/co-tracker`에서 볼 수 있습니다.

## 요약

- 표의 "Mean"이 세 가지(세 데이터셋, 두 데이터셋, RoboTAP을 넣은 네 데이터셋)입니다. BootsTAPIR 대비 우위는 세 데이터셋 평균에서 Kubric만으로도 +0.1/+0.9이고 네 데이터셋 평균에서는 15k 영상 뒤 +0.5/+0.7로 영상 표본 오차와 비슷합니다.
- 15k 의사 라벨의 δ 이득은 RoboTAP +5.1/+4.6에 몰려 있고 DAVIS online은 −0.4(AJ −0.7)입니다.
- 구조 단순화에는 제거 요소별 절제가 없고, 크기 25.39M(공개 체크포인트 크기와 0.08% 일치)은 트랜스포머 깊이 절반의 결과입니다.
- 데이터 규모 곡선은 영상 수와 반복 수를 분리하지 못합니다(같은 1k 반복에서 영상 1k가 15k보다 0.4 높음).
- 표 5–9의 δ 차이 0.1–0.4는 영상 표본 오차 안이고, 코드는 가려진 점 손실이 L1이며 의사 라벨용 실영상은 비공개입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 주장 위치, 한계 |
| `analysis/02_prior_work.md` | 계보, 구성 요소 출처, 자료 표 |
| `analysis/03_analysis.md` | 구조 산술, 표 재계산, 구조 절제 점검, 이득 분해, 그림 1 적합, 표본 오차, 속도 |
| `analysis/04_code_verification.md` | 논문 대 공식 코드 D1-D15, 일치 K1-K10, 주장 검증 C1-C9 |
| `analysis/arch_cost.py`, `verify_tables.py`, `fig1_fit.py`, `plot_figures.py` | 계산과 그래프 |
| `analysis/*_results.json` | 결과(집계값) |
| `report/figures/` | 우리가 그린 그래프 3장 |

## 재실행

```bash
# numpy, matplotlib 필요
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd analysis
python3 arch_cost.py       # 구조에서 센 파라미터 수와 체크포인트 크기 대조 (수 초)
python3 verify_tables.py   # 표 재계산, 이득 분해, 표본 오차 민감도
python3 fig1_fit.py        # 그림 1에서 읽은 값의 적합
python3 plot_figures.py    # 그래프
```

입력 값은 논문 PDF의 표에서 옮겼고, `fig1_fit.py`의 값은 PDF 1쪽의 그림 1을 눈금 기준으로 읽은 것이라 오차가 약 ±0.15입니다. 체크포인트 크기는 HTTP 헤더로만 확인했습니다(2026-12-28).

## 출처와 라이선스

논문은 arXiv CC BY-NC-SA 4.0이므로 논문 그림은 넣지 않았고, 표 수치와 그림 1에서 읽은 값으로 직접 그린 그래프만 넣었습니다. 공식 코드와 체크포인트는 CC BY-NC 4.0이라 옮기지 않았습니다. 결과 JSON은 우리가 계산한 집계입니다.
