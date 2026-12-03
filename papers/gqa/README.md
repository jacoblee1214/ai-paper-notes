# GQA (arXiv:2305.13245) 분석 노트

Ainslie et al.(EMNLP 2023)의 GQA를 구현 모드로 분석한 노트입니다. 그룹 수 G 하나로 MHA, GQA, MQA를 내는 함수를 PyTorch로 짜서(CPU, 학습 없음, 무작위 초기화, pytest 40개) 논문의 문장 주장(번호 붙은 식은 없음)을 순전파 성질과 산술로 확인했습니다. 공개 config.json의 숫자만 썼고 가중치는 받지 않았습니다. 논문 원문 PDF와 논문 그림은 넣지 않았고 그래프는 모두 직접 그렸습니다.

## 결과 요약

- G = H는 MHA, G = 1은 MQA와 같고(1e-12), K, V 반복 방식과 그룹별 명시 계산이 같으며, GQA는 그룹 안 K, V 투영을 묶은 MHA입니다(기울기는 묶인 head 기울기의 합).
- 투영 평균은 한 head로 그룹을 근사하는 L2 최적이고, 상관된 head의 출력 재현 오차는 mean < first < random입니다(무작위 가중치, 품질 아님).
- KV 캐시는 정확히 H/G배 줄어듭니다. 공개 config 7종에서 Llama 2 70B는 32k 토큰에서 80 GiB 대신 10 GiB입니다. 파라미터 절감은 13.6%로 작습니다.
- 논문 Table 1의 MQA-XXL Average 46.6은 일곱 칸 평균 46.76과 반올림으로 설명되지 않게 다릅니다.
- GQA-8이 MQA에 가까운 속도라는 측정은 맞지만 단순 대역폭 모델은 GQA-8 시간을 0.38 s로 과대 예측합니다(관측 0.28 s).

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보, 검산과 표 재계산, 이후 문헌 C1-C8과 공개 구현 정적 대조 D1-D2 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 40개 |
| `analysis/run_checks.py`, `results.json` | 표·그림 재계산, config 산술, 변환 오차 |
| `analysis/plot_figures.py`, `figures/` | 직접 그린 그래프 두 장 |

## 재실행

```bash
pip install torch matplotlib pytest
python3 -m pytest analysis -q
cd analysis
python3 run_checks.py
python3 plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 2305.13245v3, CC BY 4.0. 논문 그림은 쓰지 않았습니다.
- config 값은 각 모델의 공개 config.json에서 읽었습니다(가중치 아님).
- 공식 구현 후보 `google/flaxformer`(Apache-2.0)는 복사하거나 실행하지 않았습니다.
