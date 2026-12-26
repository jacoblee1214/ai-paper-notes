# GKD (arXiv:2306.13649) 분석 노트

Agarwal 외, *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes* (Google DeepMind 외, ICLR 2024 포스터)를 구현 모드로 분석한 노트입니다. 어휘 3, 길이 2-3의 표 형태 자기회귀 교사·학생(PyTorch, float64, CPU)에서 모든 시퀀스를 열거해 시퀀스 수준 발산, 식 (2)의 토큰 단위 합, GKD 손실과 기울기(autograd 한 번, 가중치 갱신 없음)를 정확한 합으로 계산하고 pytest 64개로 확인했습니다. 학습, 데이터셋, 사전학습 가중치, 표본 평균(몬테카를로)은 없습니다. 논문 결과가 모두 그림이라 그림 6, 7의 히트맵 값을 옮겨 순서 주장과 표본 오차를 재계산했고, 논문에 공식 코드 링크가 없어 제3자 구현(Hugging Face TRL `GKDTrainer`)을 정적으로 읽어 대조했습니다. 논문 원문 PDF는 넣지 않았습니다(원문은 arXiv:2306.13649).

## 검증 결과 (요약)

- 토큰 단위 합 = 시퀀스 발산: 접두사를 교사에서 뽑은 순방향 KL의 합은 시퀀스 KL(pT||pS), 학생에서 뽑은 역 KL의 합은 시퀀스 KL(pS||pT)와 같습니다(오차 2.2e-16). GKD의 주력인 온정책 순방향 KL의 값은 어느 시퀀스 KL도 아닙니다(0.9667 대 0.9522, 1.0138). 일반화 JSD는 연쇄 법칙이 없습니다.
- 시퀀스 역 KL 기울기 = GKD(lambda=1, 역 KL) 기울기 + 미래 항(잔차 2.8e-16). 학생 표본 추출을 미분하지 않는 것은 점수 함수 항을 버리는 것입니다(잔차 1e-12).
- JSD(beta)의 로짓 기울기 닫힌 식 `(1-beta) log(Q_i/M_i)`, beta -> 0과 1에서 순방향·역 KL 기울기로 가는 극한(기울기 크기는 극한에서 (1-beta)배).
- 문맥을 보지 못하는 학생과 이봉 교사: 시퀀스 역 KL은 한 모드(0.629), 순방향은 주변 곱(0.515)을 고르지만 GKD(lambda=1, 역 KL) 기울기장의 영점은 주변 곱과 0.0042 이내이고 시퀀스 역 KL에서는 안장점입니다(토이 한 가지).
- 그림 6, 7: 온정책 >= 혼합 >= 지도가 15열 모두 성립하나 GSM8K에서 문항 표본 오차(n=1319 가정)로 구분되는 것은 온정책 대 지도(z=2.81)뿐이고 발산 사이 차이는 구분되지 않습니다. 지도 변형은 GSM8K에서 약 241 에포크 돕니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 판본 차이, 문제, 방법, 실험, 한계와 논문 안의 불일치 |
| `analysis/02_prior_work.md` | 계보, 구성 요소 출처, 후속 연구(arXiv 초록 수준), 자료 표 |
| `analysis/03_analysis.md` | 식 유도 검산, 열거 계산, 그림 수치 재계산 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C10, 제3자 구현 대조 D1-D6 |
| `analysis/minimal_impl.py` | 최소 구현 (PyTorch) |
| `analysis/test_minimal_impl.py` | pytest 64개 (약 1초) |
| `analysis/recompute.py`, `recompute_results.json` | 재계산 |
| `analysis/plot_figs.py`, `figures/` | 우리가 그린 차트 1장과 논문 그림 6, 7+8(CC BY 4.0, 잘라냄) |

## 재실행

```bash
pip install torch numpy scipy matplotlib pytest
cd analysis
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -p no:cacheprovider test_minimal_impl.py -q    # 64 passed
python3 recompute.py                           # recompute_results.json
python3 plot_figs.py                           # ../figures/gkd_blind_student_modes.png
```

## 출처와 라이선스

- 논문: arXiv 2306.13649, CC BY 4.0(abs 페이지 확인). 논문 그림 6, 7+8을 일부 잘라 넣었습니다(Agarwal 외, CC BY 4.0). 나머지 차트는 직접 그렸습니다.
- 학회: ICLR 2024 포스터(iclr.cc 2024 공식 목록에서 확인).
- 제3자 구현 huggingface/trl `GKDTrainer`는 Apache-2.0이며 이 노트에는 포함하지 않았습니다.
