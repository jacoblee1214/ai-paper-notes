# Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention (arXiv:2605.22791) 분석 노트

Hatamizadeh, Choi, Kautz(NVIDIA, NeurIPS 2026 포스터)를 검증 모드로 분석한 노트입니다. 공식 코드(NVlabs/GatedDeltaNet-2, NVIDIA Source Code License-NC)는 정적으로만 읽었고 이 폴더에는 넣지 않았습니다. 논문의 식과 표 2-6, 부록 표를 다시 계산했습니다. 작은 무작위 텐서(차원 <= 128, 길이 <= 512, float64, CPU, 시드 고정)의 결정적 검산만 했고 **모델 추론, 학습, 합성 시뮬레이션, 가중치 다운로드, 설치는 하지 않았습니다.** 논문 라이선스가 CC BY-SA 4.0이라 도식과 차트인 논문 그림 1, 2(`paper_fig*`)를 출처와 라이선스를 적어 넣었고, 나머지 그림은 직접 그린 것입니다. 원문 PDF는 넣지 않았습니다. 원문은 arxiv.org/abs/2605.22791 에서 받을 수 있습니다.

## 검증 결과 (요약)

- 식 (9) = (10), 식 (13)-(15)의 최소해, 청크 WY 알고리즘(식 18-25)은 7개 설정에서 순환식과 1.4e-15 안에서 같고, 게이트를 묶으면 KDA(2e-15), 스칼라 감쇠까지 묶으면 Gated DeltaNet(1.3e-15)으로 환원합니다. 공식 커널은 식 (19)의 gamma^-1 대신 상대 감쇠를 씁니다.
- 채널별 erase 게이트 b가 한 걸음 전이 I - k(b*k)^T의 최대 특이값을 sigma1 = (sqrt(nu) + sqrt(nu + 4(1-a)))/2 > 1로 만들고(b in {0,1}의 최악은 2/sqrt(3)), 공식 코드의 `beta_guard`(기본 켜짐)는 논문에 없습니다. 판정식이 sigma1 <= 1/alpha_max와 정확히 같고 수축이 고유값 1-a를 보존합니다. 이후 문헌 본문(KDA+, Flash-GDN2)이 같은 놈 식과 정확한 안정 영역 Q(b) <= 1을 주는 것을 3,000행에서 확인했지만, 학습 발산의 실측은 한 연구진의 64K 학습 한 곳이고 논문의 학습 길이는 4K입니다.
- 부록 B 식 (54)-(83)의 역전파를 한 청크의 순전파 식에 대한 torch float64 autograd와 비교하면 6개 설정에서 기울기 상대 오차가 6.1e-16 이하이고 식 인쇄 오류는 없습니다. 공식 Triton 역전파 커널은 확인하지 않았습니다.
- "1.3B"는 비임베딩 파라미터입니다(config의 1,302,638,112를 층 구성에서 정확히 재현, 총 1.450B).
- 표 2-6은 거의 단일 실행입니다. 재귀형 평균 정확도 우위(+0.72-1.04)는 항목 표본 오차 안(z 1.3-1.9)이고, 하이브리드의 RULER 간섭 칸 8개는 모두 |z| < 1입니다. 세 시드 비교(부록 G)는 Welch t 7.6-18, 델타 보정 대조는 표본 오차 밖입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험 표, 한계, 판본 차이 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌(KDA+, Flash-GDN2, QED는 본문), 자료 표 |
| `analysis/03_analysis.md` | 식 검산, 코드 수식 확인, 표 재계산과 통계 |
| `analysis/04_code_verification.md` | 코드 대조 D1-D13, 주장 검증 C1-C17 |
| `analysis/gdn2_checks.py`, `gdn2_checks_results.json` | 검산 스크립트와 결과 |
| `analysis/gdn2_backward_check.py`, `gdn2_backward_check_results.json` | 부록 B 식 54-83의 역전파를 torch float64 autograd와 대조(한 청크) |
| `analysis/gdn2_later_lit_check.py`, `gdn2_later_lit_check_results.json` | 이후 문헌(KDA+, Flash-GDN2, QED) 본문의 식과 우리 검산 대조(numpy) |
| `analysis/plot_figs.py` | 그래프 |
| `report/figures/` | 논문 그림 1, 2(CC BY-SA 4.0)와 직접 그린 그림 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/gdn2_checks.py && python3 -I analysis/plot_figs.py
python3 -I analysis/gdn2_backward_check.py   # torch 필요
```

검산은 CPU에서 2초이고 메모리는 약 110 MB입니다(numpy, scipy, matplotlib 필요).

## 출처와 라이선스

논문은 CC BY-SA 4.0입니다. `report/figures/paper_fig1.png`, `paper_fig2.png`는 논문 그림 1, 2(도식과 차트)를 원문 PDF(arXiv v2)에서 잘라 온 것으로 같은 조건(CC BY-SA 4.0)으로 공유됩니다. 이 폴더의 분석과 스크립트는 논문의 식과 표 수치를 다시 계산한 것이고 NVIDIA 코드를 포함하지 않습니다.
