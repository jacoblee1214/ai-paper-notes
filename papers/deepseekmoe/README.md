# DeepSeekMoE (arXiv:2401.06066) 분석 노트

Dai 외(ACL 2024 본회의)의 DeepSeekMoE를 구현 모드로 분석한 노트입니다. 세분화 전문가(mN개 중 mK개 활성), 공유 전문가 격리, 전문가 단위·장치 단위 균형 손실을 PyTorch로 짜서(CPU, pytest 55개) 무작위 초기화한 작은 MoE 층에서 **학습 없이** 확인했습니다. 분석 기준은 ACL 출판본이고, 출판본에 없는 내용(장치 단위 손실, 대화 모델, 145B)은 arXiv v1의 위치로 따로 표시했습니다. 논문 원문 PDF는 넣지 않았고, 논문 그림은 CC BY 4.0인 ACL Anthology 출판본의 그림 1, 3, 4만 출처와 함께 넣었습니다(arXiv 판 그림은 넣지 않음). 공식 모델 코드(Hugging Face `modeling_deepseek.py`)는 읽기만 했고 이 폴더에 넣지 않았습니다.

## 결과 요약

- 조합 수 C(16, 2) = 120, C(64, 8) = 4,426,165,368은 맞지만 공유 전문가 하나를 쓰면 라우팅이 고르는 조합은 C(63, 7) = 553,270,671로 8분의 1입니다. 표준 top-K MoE는 세분 MoE의 특수 경우입니다.
- 균형 손실의 로짓 기울기는 autograd와 5.8e-22 안에서 일치합니다. "균등에서 최소"는 보정된 라우터에서만 하한이며, K'가 2 이상이면 허브 전문가 구성이 손실을 N'/(K'(N'-K'+1))(16B 설정 0.181)까지 낮추고 그때 기울기는 1e-14입니다. 허브 평균 확률이 1/N'보다 작으면 이 구성에는 이탈 장벽이 있습니다(닫힌 식, 실제 학습 도달은 미확인).
- 같은 계산량에서 세분화는 토큰이 닿는 장치 수를 1.93개에서 5.43개(m = 4, D = 8)로 늘립니다. 장치 제한 라우팅 M = 3은 이를 약 3.0으로 자르지만 점수가 교환 가능하다는 가정에서는 제한 없는 상위 K'의 약 27%를 선택 밖으로 밀어내고, 인기 전문가가 한 장치에 몰리면 균등 식은 최대 18% 과대 추정입니다. 용량을 둔다면 버림 비율은 K'/N'가 같으면 m과 무관합니다.
- 16B의 총 파라미터는 Hugging Face 파일 합과 차이 0입니다. 논문의 FLOPs 열은 이상화 식으로 재현되지만 표 안에서 관례가 다르고 67B 분모가 실제보다 큽니다(145B의 "28.5%"는 실제 구성으로 32.7%).
- 표 1을 문항 단위로 다시 검정하면 DeepSeekMoE 대 GShard는 10칸 중 5칸만 Holm 보정 후 유의하고, GShard x1.5와 Dense x16 대비는 10칸 모두 차이가 검출되지 않습니다(문항 수는 표준 분할 가정, 시드 한 번).

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석(두 판 차이 포함), 계보, 검산과 표 재계산, 주장 C1-C10과 대조 D1-D11 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 55개(표준 top-1 MoE 분석 폴더가 없는 환경에서는 54개 + 건너뜀 1개) |
| `analysis/run_experiments.py`, `balance_floor_search.py`, `followup_r2_r3.py`, `*.json` | 산술, 균형 손실, 통신·버림, 문항 단위 검정, 하한 탐색과 결과 |
| `analysis/plot_figures.py`, `figures/` | 직접 그린 그래프 세 장과 ACL 출판본 그림 세 장 |

## 재실행

```bash
pip install torch scipy matplotlib pytest
python -m pytest analysis/test_minimal_impl.py -q
cd analysis
python run_experiments.py
python balance_floor_search.py
python plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 2401.06066v1(arXiv 비독점 배포 라이선스, CC 아님)과 ACL Anthology 2024.acl-long.70(CC BY 4.0). 그림 1, 3, 4는 후자에서 가져왔고 나머지 그래프는 직접 계산해 그렸습니다.
- 공식 코드는 복사하거나 실행하지 않았고, 이 폴더의 구현은 논문 식과 코드 읽기로 직접 짰습니다(구성 상수만 공개 설정 파일에서 옮김).
