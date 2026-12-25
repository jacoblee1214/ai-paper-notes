# LearnPruner (arXiv:2604.23950, ICLR 2026) 분석 노트

Takezoe 외의 주장 "인코더 뒤 학습형 모듈과 LLM 12번째 층의 텍스트 어텐션으로 두 단계 가지치기하면 시각 토큰 약 5.5%로 성능 약 95%, 3.2배 가속"을 논문 v2에 인쇄된 표로 다시 확인했습니다. 공식 코드가 공개되지 않아 코드 대조는 없고 주장 검증입니다. 모델 추론, 학습, 시뮬레이션, API 호출, 설치는 하지 않았고 모델 가중치와 이미지 데이터는 받지 않았습니다. 논문은 `https://arxiv.org/abs/2604.23950`에서 받을 수 있습니다.

## 요약

- 초록의 수치쌍은 한 설정의 값이 아닙니다. 94.8%는 LLaVA-1.5 32토큰이고 3.2배는 LLaVA-NeXT 160토큰의 총 시간입니다. LLaVA-1.5의 같은 예산에서는 총 시간 1.5배(사전 채우기 2.3배), NeXT는 94.0%입니다. §4.4 본문의 "5.4배, 2.3배"는 TFLOPs와 사전 채우기 열을 혼동한 표기입니다.
- 상대 정확도(RelAcc)는 벤치마크 비율의 산술 평균이고(50칸 중 44칸이 ±0.05 일치) 가장 약한 벤치마크를 가립니다. 32토큰에서 MME 89.8%, NeXT 160토큰에서 TextVQA 89.7%, Qwen2.5-VL 142토큰에서 GQA 86.9%입니다.
- 기준선 대비 차이는 문항 수를 가정한 독립 이항 기준으로 FastV와는 21칸 모두 5.4점 이상이고, 학습 없는 인코더 뒤 방법과는 64토큰 이하에서 대부분 유의합니다. 학습형 TwigVLM과는 구별되지 않거나 VQAv2에서 낮습니다. 학습 분포 교란과 시드 부재가 있습니다.
- 표 5의 TFLOPs는 `2·P·평균 토큰 + 비전 인코더`, KV는 토큰당 0.5 MiB로 설명됩니다. NeXT vanilla의 실제 평균 비전 토큰은 약 2,213이고(명목 2,880), 총 시간에는 토큰과 무관한 약 300–400 ms가 있으며 측정 조건과 다른 가지치기와의 지연 비교가 없습니다.
- 표 7(b)의 예산은 표 7(a)·기본 설정과 맞지 않고, 표 6의 LPM 대 [CLS] 차이는 표에서 1.5점입니다(본문 1.7).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 주장 C1–C12, 판본과 학회 |
| `analysis/02_prior_work.md` | 계보, 관련 연구, 자료 표 |
| `analysis/03_analysis.md` | 재계산, 표본 오차, 효율 산술 |
| `analysis/04_claim_verification.md` | 주장 검증 C1–C12, 미해결 질문 |
| `analysis/recompute.py`, `plot_figures.py`, `recompute_results.json` | 재계산, 그래프, 결과 |
| `report/figures/` | 우리가 그린 그래프 3장 |

## 재실행

```bash
# matplotlib 필요
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/recompute.py      # 0.1초, 인쇄값만 사용
python3 -I analysis/plot_figures.py   # report/figures/ 에 그림 세 장을 씀
```

`recompute.py` 안의 표 값은 논문 PDF에서 손으로 옮겼으니 원문과 대조해 쓰세요. 벤치마크 문항 수는 논문에 없어 공개 벤치마크의 일반 크기(`N`)를 가정했습니다.

## 출처와 라이선스

논문 그림은 arXiv 비독점 배포 라이선스(CC BY가 아님)라 넣지 않았습니다. 그림 3장과 결과 JSON은 인쇄값에서 우리가 계산한 것입니다. 공식 코드는 공개되지 않았고 원문 PDF는 넣지 않았습니다.
