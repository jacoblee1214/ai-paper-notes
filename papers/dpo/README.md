# DPO (arXiv:2305.18290) 분석 노트

Rafailov 외(Stanford)의 *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*(NeurIPS 2023 구두, Outstanding Main Track Runner-Up)을 구현 모드로 분석한 노트입니다. 재매개화(식 4–10)와 손실·기울기(식 7)를 어휘 3, 길이 3의 표 형태 정책(시퀀스 27개 전수 열거, 시퀀스 수준 로짓 표와 마르코프 표)에서 PyTorch CPU float64로 검산했고(갱신은 한 스텝에서 10스텝, pytest 52개) 논문 표 2를 다시 계산했습니다. 학습, 모델 추론, 가중치·데이터 사용, API 호출, 공식 저장소 실행은 하지 않았습니다. 논문 원문 PDF는 넣지 않았고(원문은 arXiv:2305.18290, 공식 코드는 github.com/eric-mitchell/direct-preference-optimization), 논문 그림은 CC BY 4.0인 그림 1(도식)만 넣었습니다.

## 결과 요약

- RLHF 최적해 π_ref exp(R/β)에서 모집단 DPO 손실의 기울기가 0이고 손실이 엔트로피 하한에 닿으며, 손실은 로짓에 대해 볼록합니다. 최적해의 DPO 암묵 보상은 R − β log Z(시퀀스마다 상수 차이, 3e-15)입니다.
- 참조에서 DPO 방향과 RLHF 기울기의 코사인은 쌍을 참조 정책에서 뽑으면 0.9995(1차에서는 같음), 균등하게 뽑으면 약 0.55입니다.
- 시퀀스 수준 표에서는 702쌍 모두에서 선호 응답의 로그 확률이 올라가지만, 마르코프 표에서는 0.7–1.6%의 쌍에서 1차로 내려갑니다.
- 결정적 라벨 쌍 하나에서는 마진이 끝없이 커지고 유한 최소점이 없으며, label smoothing은 유한 최소점 logit(1 − ε)을 줍니다.
- 논문 부록 A.4의 기울기 가중 오기, 표 2의 N이 판정 수라는 점, 공식 코드 기본 학습률 5e-7 대 논문 1e-6을 확인했습니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보와 이후 문헌(초록 수준), 검산·표 재계산, 주장 C1–C17과 코드·내부 대조 D1–D10 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 52개 |
| `analysis/run_checks.py`, `run_checks_results.json` | 03의 수치를 만드는 스크립트와 결과 |
| `analysis/plot_figs.py`, `figures/` | 직접 계산한 값의 그래프와 논문 그림 1 |

## 재실행

```bash
pip install torch numpy pytest matplotlib
cd analysis
python3 -m pytest test_minimal_impl.py -q -p no:cacheprovider
python3 run_checks.py
python3 plot_figs.py
```

## 출처와 라이선스

- 논문: arXiv 2305.18290v3, CC BY 4.0. 그림 1은 논문 그림이고 출처와 라이선스를 본문에 적었습니다. 표 수치는 논문 PDF에서 옮긴 값입니다.
- 이 폴더의 구현은 논문 식으로 직접 짰습니다.
