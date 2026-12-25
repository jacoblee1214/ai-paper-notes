# Honeybee: Locality-enhanced Projector for Multimodal LLM (arXiv:2312.06742, CVPR 2024 Highlight) 분석 노트

Cha, Kang, Mun, Roh(Kakao Brain)의 주장 "합성곱 풀링과 deformable attention으로 국소성을 보존하는 연결기가 리샘플러보다 낫고 선형보다 적은 토큰으로 더 낫다"를 논문 v2에 인쇄된 표와 공식 코드(`https://github.com/kakaobrain/honeybee`)로 다시 확인했습니다. 모델 추론, 학습, 시뮬레이션, API 호출, 설치는 하지 않았고 체크포인트와 데이터는 받지 않았습니다. 논문은 `https://arxiv.org/abs/2312.06742`에서 받을 수 있습니다.

## 요약

- C-Abstractor가 리샘플러보다 AvgN 4.2–6.4점 높다는 순위는 토큰 64–400 네 곳에서 독립 이항 상한 z 4.3–6.3으로 단단합니다(단일 시드).
- "144토큰 C-Abstractor가 256토큰 선형보다 낫다"(+0.9)는 표 3의 한 칸이 문항 24–81개 또는 이미지 30장이라 짝지음 최선으로도 z 0.83입니다. 확인되는 것은 토큰 56%, 단계 시간 27% 단축에 성능 동등입니다.
- 단계 시간은 시각 토큰 수에 선형(1.17 + 0.00745·M, R² 0.99996)이고 FLOPs 산술이 일관합니다.
- 국소성이 원인이라는 해석은 가설입니다(지표 없음, 코드의 C-Abstractor는 읽기 MLP 21 M이 더 있음, 일대일 보존인 선형이 더 낮음). 표 1의 SoTA 격차는 LLaVA-1.5보다 사전학습 약 92배의 자료량과 섞여 있고 SEED-I, LLaVA-Bench 격차는 표본 오차 안입니다.
- 공개 코드 기본값이 논문과 다릅니다(특징 층, 사전학습 학습률, 중복 제거 범위, README의 7B/13B 행).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 결과, 판본과 학회 |
| `analysis/02_prior_work.md` | 계보, 관련 연구, 자료 표 |
| `analysis/03_analysis.md` | 재계산과 통계 점검 |
| `analysis/04_code_verification.md` | 논문 ↔ 코드 차이 D1-D9 |
| `analysis/recompute.py`, `plot_figures.py`, `recompute_results.json` | 재계산, 그래프, 결과 |
| `report/figures/` | 우리가 그린 그래프 2장 |

## 재실행

```bash
# numpy, matplotlib 필요
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/recompute.py      # 1초 이내, 인쇄값만 사용
python3 -I analysis/plot_figures.py   # report/figures/ 에 그림 두 장을 씀
```

`recompute.py` 안의 표 값은 논문 PDF에서 손으로 옮겼으니 원문과 대조해 쓰세요.

## 출처와 라이선스

논문 그림은 넣지 않았습니다(arXiv 라이선스가 비독점 배포). 그림 2장과 결과 JSON은 인쇄값에서 우리가 계산한 것입니다. 공식 코드와 원문 PDF는 넣지 않았습니다.
