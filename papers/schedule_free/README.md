# The Road Less Scheduled (arXiv:2405.15682) 분석 노트

Defazio 외(NeurIPS 2024 구두)의 Schedule-Free 학습을 검증 모드로 분석한 노트입니다. 식과 정리는 닫힌 식 함수에 갱신식을 적용한 **결정적 수열 산술**로 검산했고, 그림 범례와 AlgoPerf 공식 표의 수치를 **다시 계산**했으며, 공식 코드(facebookresearch/schedule_free, Apache-2.0, 커밋 70785b5)는 정적으로 읽은 뒤 **옵티마이저 갱신만 10스텝 실행**해 식 3-5와 대조했습니다(제자리 갱신이 9e-16 안에서 일치, AdamW 기본 판과 paper 판의 x는 10스텝에서 약 2e-2 차이). **모델 학습, 표본 추출 시뮬레이션, 데이터·가중치 다운로드, 설치는 하지 않았습니다.** 논문은 CC BY 4.0이라 도식과 차트인 논문 그림 3, 4, 5를 출처와 함께 넣었고 나머지 그림은 직접 그렸습니다. 원문 PDF와 공식 코드는 넣지 않았습니다(arxiv.org/abs/2405.15682).

## 검증 결과 (요약)

- 정리 2의 부등식 (24)와 정리 5의 등식 (28)은 임의의 w_t, β_t, z에서 잔차 2.4e-14 안에서 성립하고, β = 0(PR 평균), β = 1(원시 평균화)과의 환원은 차이 0.0, 부록 B.1의 선형 감쇠 동치는 오차 6.7e-16입니다. 정리 3·7의 증명도 맞습니다.
- 정리 1의 학습률 D/(G√T)는 T에 의존하고, 선형 감쇠와의 정확한 동치는 β_t = t/T(T 필요)일 때뿐이며, 큰 상수 학습률을 덮는 정리 3의 조건 (15)는 사후 조건입니다. 균일한 단위 기울기에서 이 조건이 깨질 확률은 닫힌 식으로 d = 20에서 37.6%, d = 2000에서 0.08%입니다.
- 안정한 최대 학습률은 γ_c ≈ 2/(λ(1−β))입니다. 스칼라 측정 비는 β = 0.7에서 0.9995, 0.95에서 0.66이고 그림 3 래스터에서 읽은 γ_c(1−β)는 약 2입니다.
- 그림 5 범례와 부록 G의 시드 수로 다시 계산하면 11개 비교 중 8개가 유의하게 SF의 우위이고 3개는 동률입니다(fastMRI z = 1.0, NanoGPT p = 0.0499). 선택 기준이 서술되지 않았고 SF만 β를 추가 스윕했으며 ImageNet 200 에폭 스윕에서 기준선의 최적이 격자 가장자리입니다.
- AlgoPerf 우승은 공식 결과(점수 0.8542 대 0.8194, 속도 향상 7.76%)로 확인되나 공식 표 1b에서 WMT는 12%, DeepSpeech는 35% 기준선보다 느립니다. 제출 코드에는 리셋·학습률 절반·bf16 저장이 있고 weight decay를 x에서 읽습니다. 코드는 paper 판, 현재 기본 판, AlgoPerf 제출 판이 서로 다릅니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 후속 문헌, 자료 표 |
| `analysis/03_analysis.md` | 식 검산, 표 재계산, 통계 |
| `analysis/04_code_verification.md` | 코드 대조 D1-D16, 주장 검증 C1-C18 |
| `analysis/sf_checks.py`, `sf_checks_results.json` | 검산 스크립트와 결과 |
| `analysis/read_fig3.py`, `fig3_reads.json` | 그림 3 래스터에서 수렴 경계를 읽는 스크립트와 결과 |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 논문 그림 3, 4, 5와 직접 그린 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONDONTWRITEBYTECODE=1 python3 -I analysis/sf_checks.py && PYTHONDONTWRITEBYTECODE=1 python3 -I analysis/plot_figs.py
```

검산은 CPU에서 3초 안팎이고 메모리는 약 110 MB입니다(numpy, scipy, matplotlib 필요). `analysis/read_fig3.py`는 원문 PDF(`paper/paper.pdf`, arXiv v4)가 있어야 돕니다(pymupdf, pillow).

## 출처와 라이선스

논문은 CC BY 4.0입니다. 인용한 외부 수치(AlgoPerf 표 1b와 Table 6, Hägele 외, Song 외, Morwani 외, ScheduleFree+의 서술)는 해당 논문의 값입니다. 그림 범례의 시드 수는 논문 부록 G의 값이고 MAE는 표에 없어 5로 가정했습니다.
