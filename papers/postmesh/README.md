# PostMesh (arXiv:2611.34319) 분석 노트

*PostMesh: Self-Rewarded Preference Post-Training for Flow-Based Artist Mesh Generation*(Gihyun Kwon, arXiv v1)의 보상 설계, 다중 음성 flow 선호 손실, 보상 해킹 위험, 평가 통계를 논문의 인쇄된 표와 식으로 검증한 자료입니다. PostMesh의 코드와 체크포인트는 공개되어 있지 않아 **코드 대조는 하지 못했고, 기반 모델 MeshFlow의 공개 코드는 정적으로만 읽었습니다. 학습, 모델 추론, 설치, 공식 코드 실행, 가중치 다운로드는 하지 않았습니다.** 논문은 CC BY 4.0이지만 모든 논문 그림이 메시 렌더라 넣지 않았고, 그림은 모두 직접 그린 차트입니다. 원문은 arxiv.org/abs/2611.34319(v1)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법(보상, 게이팅, 손실), 결과, 주장 대 근거 위치, 한계, 판본과 학회 |
| `analysis/02_prior_work.md` | 계보, 구성 요소별 출처, 가까운 대안, 이 저장소 분석과의 관계, 코드·자료 표 |
| `analysis/03_analysis.md` | 표 합치성, 보상 식 점검, 손실 유도(sympy), 보상 해킹 점검, VLM 판정 통계, 절제 해석, 속도·비용 산술 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C11, 논문 내부 불일치 N1-N8, 기반 코드 정적 대조 D1-D4 |
| `analysis/pm_recompute.py`, `pm_results.json` | 표 재계산, sympy 유도, 통계 스크립트와 결과 |
| `analysis/plot_figures.py`, `report/figures/` | 차트 다섯 장 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/pm_recompute.py
python3 -I analysis/plot_figures.py
```

스크립트는 CPU에서 각 1초 안팎이고 메모리는 약 12 MB입니다(numpy, scipy, sympy, matplotlib 필요). 입력은 스크립트에 옮겨 적은 논문 표와 식이고 난수, 재표집, 학습 반복은 쓰지 않습니다(구간은 Wilson과 이항, 정규 해석식).

## 출처와 라이선스

논문은 CC BY 4.0입니다. 기반 모델 MeshFlow의 코드는 FAIR Noncommercial Research License(github.com/facebookresearch/meshflow)이고 이 폴더에는 코드를 넣지 않았습니다. 이 폴더의 분석과 스크립트는 논문 표와 식을 다시 계산한 것이며 원문 PDF는 포함하지 않습니다.
