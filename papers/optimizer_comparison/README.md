# Deconstructing What Makes a Good Optimizer for Autoregressive Language Models (arXiv:2407.07972) 분석 노트

Zhao, Morwani, Brandfonbrener, Vyas, Kakade(ICLR 2025 포스터)의 옵티마이저 비교·분해 논문을 검증 모드로 분석한 노트입니다. 논문에 수치 표가 부록 표 1 하나뿐이라 **그림에서 곡선 좌표를 읽어**(벡터 그림 오차 0.0003, 래스터 0.001, 최대 0.0026) 격차·안정 구간·토큰 환산을 다시 계산하고, 갱신식(Signum = Lion, 보조정리 1, Adafactor 분해, Adalayer)을 기울기 수열 산술로 검산하고, 공식 코드(rosieyzh/optimizers-llm, Apache-2.0, 커밋 a1f8a3f)를 정적으로 대조하고 `AdalayerW`만 10스텝 실행해 numpy 옮김과 대조했습니다(파라미터 차이 1.4e-6 이하). **모델 학습, 설치, 데이터·가중치 다운로드는 하지 않았습니다.** 논문 라이선스가 arXiv 비독점 배포라 논문 그림은 넣지 않았고 읽은 값으로 직접 다시 그린 차트만 넣었습니다. 원문 PDF도 넣지 않았습니다(arxiv.org/abs/2407.07972).

## 검증 결과 (요약)

- SGD를 뺀 네 옵티마이저의 최적 손실 격차는 Adam − 최고 0.0118–0.0178(150m–1.2b)이고 토큰 환산 12–19%(150m에서 토큰 4배가 손실을 0.14 낮추는 기울기 0.0717/배 사용)입니다. Adam은 네 크기 중 셋에서 꼴찌, 하나는 공동 꼴찌이고 Adafactor·Lion이 앞섭니다. 시드는 없습니다.
- 안정성은 정량 정의가 없습니다. 최적 +0.05 이내 격자점 수는 Adam 4–6, Adafactor 3–6, Lion 3–4, Signum 2–4, SGD 1–2이고 δ = 0.1에서만 비-SGD가 비슷합니다. 1.2b에서 Signum은 최적 10배 부근에서 발산합니다.
- SGD의 모멘텀 민감도(그림 4)의 71–91%는 감쇠 없는 heavy-ball의 유효 학습률 이동으로 설명됩니다.
- 보조정리 1은 항등식으로 정확하고 β1 = β2에서만 Adam 갱신이 Signum 이하입니다((0.9, 0.95)에서 상한 1.165). 부록 표 1의 학습률 비 Signum/Adam 기하 평균 0.237은 잡음 지배 갱신 크기 비 0.229와 일치합니다.
- Adalayer*는 Adam보다 최적이 0.018–0.030 높습니다(토큰 환산 19–33%). 하이브리드(LL + LN 적응)는 150m에서 Adalayer*보다 0.018 나쁘고 600m에서 0.008 낫습니다. (LN만 적응) 칸은 실험에 없습니다.
- 알고리즘 1의 p^{-1/2}‖g‖²는 오타로 보이고(코드는 평균), 코드에는 본문에 없는 기울기 클리핑 1.0과 QKV 3분할이 있으며 학습률 격자는 √10 배수입니다. 그림 11은 300m 패널이 없고 그림 8 왼쪽 Adam 한 점이 0.069 다릅니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 설정, 실험·주장, 한계 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 코드 자료, 이후 문헌 |
| `analysis/03_analysis.md` | 그림 읽기 오차, 갱신식 검산, 격차·격자 해상도·토큰 환산, 안정 구간, SGD 모멘텀, Adalayer 점검, 조정 예산 |
| `analysis/04_code_verification.md` | 논문 ↔ 코드 D1–D14, 주장 C1–C12 |
| `analysis/extract_vector_figs.py`, `vector_figs.json` | 벡터 그림 8–14, 17–19 곡선 좌표 읽기 (원문 PDF 필요) |
| `analysis/digitize_fig1.py`, `digitize_fig23.py`, `digitize_fig4_sgd.py`와 `*_points.json` | 래스터 그림 1, 2, 3, 4(SGD) 읽기 (원문 PDF 필요) |
| `analysis/checks.py`, `checks_results.json` | 검산과 재계산 (numpy; 공개 저장소 클론이 있으면 스윕 파일 장수도 읽음) |
| `analysis/plot_figs.py` | 직접 그린 그래프 4장 (matplotlib) |
| `report/figures/` | 읽은 값으로 다시 그린 그래프 (논문 그림 아님) |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p paper && curl -L -o paper/paper.pdf https://arxiv.org/pdf/2407.07972   # 분석 판 v2
cd analysis
PYTHONDONTWRITEBYTECODE=1 python3 extract_vector_figs.py   # pymupdf
PYTHONDONTWRITEBYTECODE=1 python3 digitize_fig1.py && PYTHONDONTWRITEBYTECODE=1 python3 digitize_fig23.py && PYTHONDONTWRITEBYTECODE=1 python3 digitize_fig4_sgd.py
PYTHONDONTWRITEBYTECODE=1 python3 checks.py
PYTHONDONTWRITEBYTECODE=1 python3 plot_figs.py
```

## 출처와 라이선스

논문은 arXiv 비독점 배포 라이선스(Zhao 외, arXiv:2407.07972)이고 논문 그림은 넣지 않았습니다. 그림 1–4, 8–19에서 읽은 값은 분석용 근사이고 원문 수치가 아닙니다. Fantastic Pretraining Optimizers(arXiv:2509.02046)와 Adam-mini(arXiv:2406.16793)는 초록과 인용 서술 수준으로만 다뤘습니다. 코드 `rosieyzh/optimizers-llm`은 Apache-2.0이며 이 노트에는 넣지 않았습니다.
