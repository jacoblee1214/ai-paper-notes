# DeepSeekMath GRPO (arXiv:2402.03300) 분석 노트

Shao 외(DeepSeek-AI)의 기술 보고서 *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*의 GRPO(식 3, 4, 부록 A.1의 식 5-21)와 5.2절(통합 패러다임, Maj@K와 Pass@K)을 구현 모드로 분석한 노트입니다. 정책을 어휘 3, 길이 3의 표 형태(시퀀스 27개, G개 출력의 모든 조합을 전부 열거해 표본 추출 없이 정확한 기댓값과 분산)로 두고 PyTorch CPU float64로 검산했으며(갱신은 한 스텝에서 10스텝, pytest 94개), 논문 그림 5, 6, 7의 곡선 값을 PDF 벡터에서 다시 읽고 표본 오차를 판정하고, 질문 사이 파라미터 공유에서 Pass@K가 내려가는 조건, 길이 6(잎 1,093개) 전수 열거로 길이 정규화·집계·k3 기울기, 공개 구현 verl·TRL의 이점과 손실 집계(정적 읽기)를 다루고 표 5, 6, 9를 저자 공개 평가 결과와 함께 재계산했습니다. 학습, 모델 추론, 가중치·데이터 사용, API 호출, 공식 저장소 실행은 하지 않았습니다. 논문 원문 PDF는 넣지 않았고(원문은 arXiv:2402.03300, 공식 코드는 github.com/deepseek-ai/DeepSeek-Math), 논문 그림도 넣지 않았습니다(arXiv 비독점 배포 라이선스).

## 결과 요약

- 이진 보상에서 GRPO의 기대 기울기는 참 정책 기울기의 스칼라 배입니다: 평균 기준선은 (G-1)/G배, 표준편차 나눔은 c(p, G) = E_K[sqrt(K(G-K))]/(G p (1-p))배(전수 열거와 2e-14 일치). 연속 보상에서는 표준편차 나눔이 방향도 바꿉니다(코사인 0.943-0.979).
- "음의 기울기 계수가 GRPO를 Online RFT보다 낫게 한다"는 기댓값 방향에서는 성립하지 않고(코사인 1.0) 분산과 질문 간 가중의 차이입니다. 잡음/신호는 G = 2, 3에서 오히려 나쁘고 G = 4에서 8% 좋아집니다.
- k3는 값에 대해서만 KL의 불편 추정량이고, 손실로 미분하면 기대 기울기가 토큰별 역방향 KL의 기울기입니다.
- 통합 패러다임은 식으로 확인되고(1e-12) 식 (13)의 beta 누락과 식 (14)의 토큰 대 시퀀스 수준 표기가 어긋납니다. 참조에서 이진·고정 길이이면 RFT, DPO, PPO, GRPO의 기울기는 같은 방향이고 배율만 다릅니다.
- 그림 7을 다시 읽으면 Pass@K는 큰 K에서 오히려 낮고(GSM8K K = 64에서 -1.8점, 약 -24문항) Maj@K의 큰 K 상승은 표본 오차 안입니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보와 이후 문헌(초록 수준), 검산·표 재계산, 주장 C1-C18과 논문 내부·결과 파일·공개 구현 대조 D1-D11 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py`, `test_followup.py` | 구현과 pytest 82개, 후속 점검 12개 |
| `analysis/r1_digitize_fig5_fig6.py`, `r3_shared_params_passk.py`, `r4_length6_enumeration.py`, `r5_impl_axes.py`와 `_results.json` | 후속 계산(R1 그림 5·6 판독은 `paper/paper.pdf`가 있어야 다시 돌릴 수 있음) |
| `analysis/r2_paired_outputs.py`, `r2_paired_outputs_results.json` | 표 5 문항별 McNemar 정확 검정(저자 공개 `outputs.zip`을 `data/outputs.zip`에 받아야 다시 돌릴 수 있음, 결과 json은 정답 수와 p만 담음) |
| `analysis/run_checks.py`, `run_checks_results.json` | 03의 수치를 만드는 스크립트와 결과 |
| `analysis/digitize_fig7.py`, `digitize_fig7_results.json` | 논문 그림 7의 벡터 곡선 판독(원문 PDF를 `paper/paper.pdf`에 두고 실행) |
| `analysis/recompute_tables.py`, `recompute_tables_results.json` | 표 재계산과 산술 |
| `analysis/plot_figs.py`, `figures/` | 직접 계산한 값과 그림 7에서 읽은 값의 그래프 |

## 재실행

```bash
pip install torch numpy pytest matplotlib pymupdf
cd analysis
python3 -m pytest -q -p no:cacheprovider
python3 run_checks.py
python3 recompute_tables.py
python3 plot_figs.py
# 후속 계산(r1은 paper/paper.pdf가 analysis/의 상위 폴더에 있어야 함)
python3 r1_digitize_fig5_fig6.py
python3 r3_shared_params_passk.py
python3 r4_length6_enumeration.py
python3 r5_impl_axes.py
# 표 5 짝 검정(저자 저장소 evaluation/outputs.zip을 ../data/outputs.zip에 받아 둘 것)
python3 r2_paired_outputs.py
```

## 출처와 라이선스

- 논문: arXiv 2402.03300v3, arXiv 비독점 배포 라이선스. 표 수치는 논문 PDF에서 옮긴 값이고 그림 5, 6, 7의 값은 PDF 벡터 곡선에서 읽은 값입니다.
- 이 폴더의 구현은 논문 식으로 직접 짰습니다. 평가 결과 요약의 값은 공식 저장소(MIT)에서 옮겨 적었습니다.
