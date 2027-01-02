# DPO (arXiv:2305.18290) 분석 노트

Rafailov 외(Stanford)의 *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*(NeurIPS 2023 구두, Outstanding Main Track Runner-Up)을 구현 모드로 분석한 노트입니다. 재매개화(식 4–10)와 손실·기울기(식 7)를 어휘 3, 길이 3의 표 형태 정책(시퀀스 27개 전수 열거, 시퀀스 수준 로짓 표와 마르코프 표)에서 PyTorch CPU float64로 검산했고(갱신은 한 스텝에서 10스텝, pytest 52개) 논문 표 2를 다시 계산했습니다. 학습, 모델 추론, 가중치·데이터 사용, API 호출, 공식 저장소 실행은 하지 않았습니다. 논문 원문 PDF는 넣지 않았고(원문은 arXiv:2305.18290, 공식 코드는 github.com/eric-mitchell/direct-preference-optimization), 논문 그림은 CC BY 4.0인 그림 1(도식)만 넣었습니다.

## 결과 요약

- RLHF 최적해 π_ref exp(R/β)에서 모집단 DPO 손실의 기울기가 0이고 손실이 엔트로피 하한에 닿으며, 손실은 로짓에 대해 볼록합니다. 최적해의 DPO 암묵 보상은 R − β log Z(시퀀스마다 상수 차이, 3e-15)입니다.
- 참조에서 DPO 방향과 RLHF 기울기의 코사인은 쌍을 참조 정책에서 뽑으면 0.9995(1차에서는 같음), 균등하게 뽑으면 약 0.55입니다.
- 시퀀스 수준 표에서는 702쌍 모두에서 선호 응답의 로그 확률이 올라가지만, 마르코프 표에서는 0.7–1.6%의 쌍에서 1차로 내려갑니다.
- 결정적 라벨 쌍 하나에서는 마진이 끝없이 커지고 유한 최소점이 없으며, label smoothing은 유한 최소점 logit(1 − ε)을 줍니다.
- 그림 2·3을 PDF 벡터에서 읽으면 TL;DR 승률이 모두 k/256 꼴이라 평가 프롬프트 수 256(오차 막대는 표준오차 1개 폭)으로 역산되고, DPO 0.617 대 PPO 0.570의 격차(12문항)는 독립 가정에서 z = 1.08이며 온도 0.5 이상의 격차는 표본 오차 밖입니다. 길이 1–4 토이에서 DPO는 스스로 길이를 늘리지 않고, SimPO식 보상의 γ = 0 고정점은 참조와 무관하며 더 짧습니다. 참조에서 DPO, cDPO, IPO의 방향은 같고 IPO·cDPO의 고정점은 척도가 줄어듭니다.
- 논문 부록 A.4의 기울기 가중 오기, 표 2의 N이 판정 수라는 점, 공식 코드 기본 학습률 5e-7 대 논문 1e-6을 확인했습니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보와 이후 문헌(초록 수준), 검산·표 재계산, 주장 C1–C17과 코드·내부 대조 D1–D11 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 52개, 후속 점검 13개(`test_followup.py`) |
| `analysis/run_checks.py`, `run_checks_results.json` | 03의 수치를 만드는 스크립트와 결과 |
| `analysis/plot_figs.py`, `figures/` | 직접 계산한 값의 그래프와 논문 그림 1 |
| `analysis/r1_digitize_fig2_fig3.py`, `r2_length_toy.py`, `r3_variant_fixed_points.py`와 `_results.json` | 후속 계산: 그림 2·3 PDF 벡터 판독(n = 256 역산), 길이 토이와 SimPO식 보상, IPO·cDPO·DPOP 고정점 |

## 재실행

```bash
pip install torch numpy pytest matplotlib scipy pymupdf
cd analysis
python3 -m pytest -q -p no:cacheprovider
python3 run_checks.py
python3 plot_figs.py
# 후속 계산(r1은 paper/paper.pdf가 analysis/의 상위 폴더에 있어야 함)
python3 r1_digitize_fig2_fig3.py
python3 r2_length_toy.py
python3 r3_variant_fixed_points.py
```

## 출처와 라이선스

- 논문: arXiv 2305.18290v3, CC BY 4.0. 그림 1은 논문 그림이고 출처와 라이선스를 본문에 적었습니다. 표 수치는 논문 PDF에서 옮긴 값입니다.
- 이 폴더의 구현은 논문 식으로 직접 짰습니다.
