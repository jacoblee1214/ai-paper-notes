# Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations (arXiv:2405.18392) 분석 노트

Hägele 외(NeurIPS 2024 스포트라이트)를 검증 모드로 분석한 노트입니다. 상수 학습률 + 냉각(WSD)이 코사인과 같은 손실에 이르고 스케일링 실험 비용이 절반 안팎으로 준다는 주장을, 논문 PDF의 벡터 그림에서 읽은 값(그림 3, 5, 13a, 23)과 표·식으로 다시 계산했습니다. 공식 코드(`epfml/schedules-and-scaling`, MIT)는 정적으로만 읽었습니다. **모델 학습, 추론, 표본 추출, 데이터·가중치 다운로드, 설치는 하지 않았습니다.** 논문은 CC BY-SA 4.0이라 도식·차트인 논문 그림 4, 5, 12, 13을 출처와 함께 넣었고(해당 그림 파일은 CC BY-SA 4.0), 나머지 그림은 직접 그렸습니다. 원문 PDF는 넣지 않았습니다(arxiv.org/abs/2405.18392).

## 검증 결과 (요약)

- 냉각은 코사인(→10%)과 같습니다: 그림 23의 24쌍 평균 코사인 − 냉각 = +0.044 ppl(구간 −0.001~+0.089, 냉각이 낫다 18 대 6, 길수록 앞섬). 그림 12의 직선 y = 0.99x + 0.23은 같은 점에서 0.9924x + 0.222로 재현되어 읽은 값이 검증됩니다. 시드 1개, 쌍은 독립이 아닙니다.
- 긴 학습(200k스텝)에서 냉각이 0.4–0.6 ppl 앞서는 것은 코사인의 최종 학습률 10% 때문일 수 있습니다(논문 그림 22: 1e-7까지 감쇠하면 같음). 5% 냉각은 코사인보다 0.07–0.24 나쁩니다.
- 비용 절감은 회계에 따라 0.55–0.64입니다(식 0.554, 그림 13a 막대 0.640, GPU 시간 0.531). Chinchilla 추정 5.59e23 → 2.36e23은 표 A9 50개 모델, 어휘 32k, 비게이트 MLP로 5.589e23 → 2.355e23이 재현됩니다.
- 스케일링 법칙은 적합되지 않았고(최종 손실 일치만), 다운스트림 동등성은 ±1.3점 안에서만 성립합니다(표 4·5, 집계 SE 0.57).
- 코드: 시드 하나, 코사인 워밍업이 코사인 모양(식 (1)은 선형), SWA 창을 검증 분할에서 고를 수 있음, 노트북 360M 셀의 FLOPs 계산 오류.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 구성 요소별 출처, 가까운 대안, 자료 표 |
| `analysis/03_analysis.md` | 학습률 일정 산술, FLOPs 회계, Chinchilla 추정 재현, 24쌍 검정, 표 4·5 오차 |
| `analysis/04_code_verification.md` | 코드 대조 D1–D7, 주장 검증 C1–C13 |
| `analysis/wsd_checks.py`, `wsd_checks_results.json` | 검증 스크립트(part: sched, flops, chin, figs, stats, bench)와 결과 |
| `analysis/make_figures.py` | 직접 그린 그래프 |
| `report/figures/` | 논문 그림 4, 5, 12, 13(CC BY-SA 4.0)과 직접 그린 그래프 |

## 재실행

```bash
mkdir -p paper && curl -L -o paper/paper.pdf https://arxiv.org/pdf/2405.18392v3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 analysis/wsd_checks.py all && python3 analysis/make_figures.py
```

검증은 CPU에서 수 초이고 메모리는 최대 약 90 MB입니다(numpy, scipy, matplotlib 필요, `figs` part는 `pdftocairo` 필요). 그림 값을 읽는 `figs` part는 원문 PDF(`paper/paper.pdf`, arXiv v3)가 있어야 돕니다. 나머지 part는 PDF 없이 돕니다.

## 출처와 라이선스

논문은 CC BY-SA 4.0입니다. 인용한 외부 값(Chinchilla 표 A9의 모델 구성, 이후 문헌의 표·절)은 해당 논문의 내용이며 이후 문헌은 본문의 해당 절·표를 읽고 확인했습니다. 공식 코드는 MIT입니다.
