# VQ-VAE (arXiv:1711.00937) 분석 노트

van den Oord, Vinyals, Kavukcuoglu, *Neural Discrete Representation Learning* (DeepMind, NeurIPS 2017 포스터)를 구현 모드로 분석한 노트입니다. 무작위 초기화한 작은 모듈(PyTorch, float64, CPU, 학습·데이터셋·사전학습 가중치·표본 평균 없음)에 최근접 코드 양자화, straight-through, 식 (3)의 세 항, 죽은 코드, 손실 정규화, 부록 A.1의 EMA(논문 식과 공식 구현의 두 브랜치)를 구현해 pytest 26개로 결정적 성질을 확인했습니다. 논문 4.1-4.3절 수치를 재계산했고, 공식 구현(DeepMind Sonnet)은 정적으로만 읽었습니다(실행 안 함). 논문 원문 PDF와 논문 그림, 공식 코드는 넣지 않았습니다(원문은 arXiv:1711.00937).

## 검증 결과 (요약)

- 식 (3)의 세 항은 기울기 경로가 정확히 분리됩니다: 재구성은 디코더와(STE로) 인코더, 코드북 항은 코드북만, commitment 항은 인코더만. STE의 인코더 기울기는 디코더 입력 기울기와 비트 단위로 같습니다(autograd 한 번). 코드북 항과 commitment 항은 순전파 값이 같고 기울기가 beta배 차이이며 방향이 반대입니다.
- STE는 진짜 기울기가 아닙니다: 보로노이 셀 안에서 손실은 변하지 않는데 기울기는 0이 아닙니다. 배정되지 않은 코드의 기울기는 정확히 0이라 코드북 붕괴의 기계적 원인입니다.
- 공식 구현은 손실을 N*D개 원소 평균으로 정규화해 논문(D 합, N 평균)의 정확히 1/D배이고, 예제 노트북은 VQ 항이 논문 식을 가우스 우도로 읽은 것의 d/(2D) = 24배입니다.
- EMA 식은 영 초기화에서 모든 스텝에 군집 평균이고(gamma=0이면 K-means 한 스텝), 공식 v1 브랜치는 과도항 gamma^t/(1-gamma^t)*e0/n과 평활(eps=1e-5)로 배정 안 된 코드가 첫 갱신에서 약 99,066배 먼 곳으로 가며, v2 브랜치는 과도항이 없고 같은 코드를 원점으로 보냅니다.
- 4.1절 bits/dim: VAE 4.51, VQ-VAE 4.67, VIMCO 5.14. VQ-VAE는 VAE보다 +3.55% 나쁩니다(단일 실행, K와 하한 정의 없음). 압축비 128*128*3*8/(32*32*9) = 42.667(논문 "42.6"은 버림).

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험 표, 한계, 판본 차이 |
| `analysis/02_prior_work.md` | 구성 요소 출처, 계보, 후속 연구(arXiv 초록 수준), 자료 표 |
| `analysis/03_analysis.md` | 식 유도 검산, 기울기 경로, 손실 정규화, EMA, 비트율 산술, 표 재계산 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C15, 공식 구현 대조 D1-D13 |
| `analysis/minimal_impl.py` | 최소 구현 (PyTorch) |
| `analysis/test_minimal_impl.py` | pytest 26개 (약 1초) |
| `analysis/recompute.py`, `recompute_results.json` | 표 재계산 |
| `analysis/plot_figs.py`, `figures/vq_vae_ema_transient_rate.png` | EMA 과도항과 압축비 차트 (우리가 그림) |

## 재실행

```bash
pip install torch numpy matplotlib pytest
cd analysis
python3 -m pytest test_minimal_impl.py -q    # 26 passed
python3 recompute.py                           # recompute_results.json
python3 plot_figs.py                           # ../figures/vq_vae_ema_transient_rate.png
```

## 출처와 라이선스

- 논문: arXiv 1711.00937, arXiv 비독점 배포 라이선스(abs 페이지 확인, CC BY 아님). 이 노트에는 논문 그림을 넣지 않았고 차트는 직접 그렸습니다.
- 학회: NeurIPS 2017 포스터(nips.cc 일정 페이지와 proceedings 페이지에서 확인).
- 공식 구현 google-deepmind/sonnet은 Apache-2.0이며 이 노트에는 포함하지 않았습니다.
