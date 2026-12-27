# Weight Decay may matter more than µP for Learning Rate Transfer in Practice (arXiv:2510.19093) 분석 노트

Kosson 외(ICLR 2026 포스터)가 "폭에 걸친 학습률 전이를 유지하는 것은 µP가 아니라 weight decay"라고 주장한 논문을 검증 모드로 분석한 노트입니다. 식은 닫힌 식·재귀 산술, 가우스-에르미트 구적법(결정적), 한 스텝 무작위 텐서로 검산했고, **논문 PDF의 벡터 그림(그림 1, 4, 5, 6, 19)에서 마커 좌표를 읽어** 표 1, 2와 대조한 뒤 전이 후회·이동·안정 상한을 다시 계산했습니다. 공식 코드는 공개되어 있지 않습니다. **모델 학습, 표본 추출 시뮬레이션, 데이터·가중치 다운로드, 설치는 하지 않았습니다.** 논문의 arXiv 라이선스는 비독점 배포 라이선스(CC BY 아님)라 논문 그림은 넣지 않았고 모든 그래프는 그림에서 읽은 값으로 다시 그렸습니다. 원문 PDF도 넣지 않았습니다(arxiv.org/abs/2510.19093).

## 검증 결과 (요약)

- AdamW 평형(식 28–35)은 재귀 대 닫힌 식 7e-13, 폭 16배에서 표준 스케일링 (η/m, λ)의 상대 갱신 지수 −0.500, 독립 스케일링 (η/m, mλ) 0.000(평형 가중치 RMS 지수 −1.000)입니다. 암묵적 warmup 식 (37d)는 재귀와 8e-14, 부록 C의 식 (22)–(25)는 정확한 구적법과 1.8e-15에서 일치합니다. 인쇄 오류 3건(식 24f의 2BφC는 2BφC², §6 본문의 ρ∞는 ρ∞², 식 32의 경계는 ρ² 기준)과 그림 5 캡션의 s_t 역수 표기가 있습니다.
- 그림 1의 곡선을 읽으면 표 1, 2와 30칸이 일치합니다(손실 차이 ≤ 0.0006). 가장 좁은 폭(128)의 최적 LR을 쓸 때 손실 후회는 독립 WD ≤ 0.004, 표준 WD 0.021–0.056(폭 2배당 최적 +0.70옥타브 이동), WD 없음 0.006–0.018입니다. 같은 폭의 최소 손실은 세 변형이 거의 같아 독립 WD의 이득은 손실이 아니라 전이입니다. 폭 1×의 같은 설정 네 실행의 손실 SD는 0.0046입니다.
- 정렬 비의 폭 간 격차는 90스텝(0.45 %)에 2배 아래로 내려오고 후반 평균 정렬 비는 0.99입니다(한 층, 한 실행). "B ≫ C가 원인"이라는 설명은 식과 한 스텝 SGD 측정으로만 지지되고 배치 크기를 바꾼 학습 실험은 없습니다.
- 그림 5의 s_t를 읽으면 식 (28) 재귀(실제 일정)가 0.5–0.9 도달 스텝에서 1.6–5.5 % 안에서 맞고, 일정 LR 단순형(식 11, 13)은 2.7배 과대입니다.
- µP 없음 + 10 %의 안정 상한은 폭 16배에서 32배 이상 내려가고 128에서 튜닝한 LR은 16×에서 발산하지만 4×에서 튜닝한 LR은 16×에 후회 0입니다.
- 주 실험은 단일 시드, LLaMA 한 계열(깊이 20), 토큰 20.97B 고정, 배치 1M 토큰 고정, AdamW입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 관련 연구, 자료 표 |
| `analysis/03_analysis.md` | 식 검산, 그림에서 읽은 값의 재계산 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C12와 논문 내부 불일치 E1-E6 |
| `analysis/wd_checks.py`, `wd_checks_results.json` | 식 검산 스크립트와 결과 |
| `analysis/read_figs.py`, `fig_reads.json` | 원문 PDF 벡터 그림에서 읽은 점·곡선 |
| `analysis/transfer_metrics.py`, `transfer_metrics_results.json` | 전이 후회, 이동, 안정 상한, 잡음 척도 |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 읽은 값으로 다시 그린 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONDONTWRITEBYTECODE=1 python3 -I analysis/wd_checks.py
PYTHONDONTWRITEBYTECODE=1 python3 -I analysis/transfer_metrics.py
MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 python3 -I analysis/plot_figs.py
```

`wd_checks.py`는 CPU에서 약 20초, 메모리 약 470 MB입니다(numpy, torch 필요). `transfer_metrics.py`와 `plot_figs.py`는 `fig_reads.json`을 읽습니다. `analysis/read_figs.py`는 원문 PDF(`paper/paper.pdf`, arXiv v2)가 있어야 돕니다(pymupdf). `fig_reads.json`의 값은 논문 그림 1, 4, 5, 6, 19의 벡터 마커·곡선을 읽은 것입니다.

## 출처와 라이선스

논문은 arXiv 비독점 배포 라이선스입니다. 인용한 외부 수치(표 1, 2의 손실·학습률, 부록 F의 설정)와 이후 문헌의 서술은 해당 논문의 값입니다.
