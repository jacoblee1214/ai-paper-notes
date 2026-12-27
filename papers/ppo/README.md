# PPO (arXiv:1707.06347) 분석 노트

Schulman et al.의 Proximal Policy Optimization Algorithms를 구현 모드로 분석한 노트입니다. 클립 목적(식 7), 적응 KL 벌점(식 8), 가치·엔트로피 결합 손실(식 9), 절단 GAE(식 10–12)를 PyTorch로 짜서(CPU, float64, pytest 26개) 기울기와 하한 성질을 확인했습니다. 학습은 하지 않았고(무작위 초기화한 작은 모듈, 고정 텐서, 닫힌 식, 정확한 기댓값 토이, 갱신 최대 10스텝) 환경 실험과 공식 코드 실행도 하지 않았습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC가 아니라서).

## 결과 요약

- L^CLIP의 비율 기울기는 A > 0이고 r > 1+ε, A < 0이고 r < 1−ε인 두 구역에서만 0이고, 반대 방향으로 벗어난 구역은 기울기가 A로 남습니다.
- θold에서 L^CLIP, L^CPI, L^KLPEN의 기울기가 모두 정책 기울기와 같고 KL 벌점의 기울기는 0입니다. KL의 헤시안은 피셔 행렬과 같습니다.
- 하한은 L^CPI의 원소별 하한으로만 성립하고, 정책 성능의 하한이라는 서술은 논문에서 증명되지 않습니다.
- 정확한 기댓값 토이에서 클립은 비율을 가두지 못합니다(ε = 0.2에서 r이 1.97까지).
- 적응 β 규칙은 한 스텝 2차 모형에서 불감대(2.25배)보다 큰 4배 점프로 순환할 수 있습니다(모형 안의 결과).
- 식 (10)·(11)의 지수 T−t+1은 인쇄 오류이고 T−t−1이 맞습니다.
- 표 6에서 표 2(2)를 재계산: 반올림 안에서 일치. PPO 대 ACER 20–27(p = 0.38), PPO 대 A2C 40–8(p = 3.3e-6). 표 1은 분산이 없어 검정 불가.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보, 식 유도·표 재계산, 이후 문헌 C1-C10과 공식 계열 코드 정적 대조 D1-D12 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 26개 |
| `analysis/run_checks.py`, `results.json` | 표 재계산, 클립 포화 토이, Adam 10스텝, 적응 β 순환, TRPO 2차 근사 |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 세 장 |

## 재실행

```bash
pip install torch numpy scipy matplotlib pytest
python3 -m pytest analysis/test_minimal_impl.py -q
# run_checks.py 는 논문 원문 텍스트(paper/paper.txt)가 있을 때 표 6 재계산을 한다. 없으면 그 부분만 건너뛰고 results.json 의 나머지를 다시 쓴다.
cd analysis
python3 run_checks.py
python3 plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 1707.06347v2, arXiv 비독점 배포 라이선스(CC 아님). 그래프는 모두 우리가 그렸습니다.
- 구현 참고로 OpenAI의 `openai/baselines`(MIT)를 정적으로만 읽었고 복사하거나 실행하지 않았습니다. 이 폴더의 구현은 논문 설명으로 직접 짰습니다.
