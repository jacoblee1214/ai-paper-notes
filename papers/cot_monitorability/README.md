# Chain of Thought Monitorability (arXiv:2507.11473) 분석 노트

*Chain of Thought Monitorability: A New and Fragile Opportunity for AI Safety*(Korbak, Balesni 외 41명)는 추론 모델의 chain of thought를 감시하면 오작동 의도를 잡을 기회가 있으나 학습·구조 선택에 쉽게 깨진다는 입장문입니다. 실험이 없어 **인용된 근거가 그 문장을 받치는지**를 13개 주장(C1–C13)으로 확인했습니다. 그림 1의 정보 흐름 논거는 그래프로 검산했고, 핵심 근거인 Baker 외 2025 표 1의 구조(가중 평균)와 표본 오차 민감도를 계산했으며, 참고문헌 43개의 근거 종류를 집계했습니다. 후속 문헌은 arXiv 초록만 읽었습니다. **모델 호출, 추론, 학습, 설치는 하지 않았습니다.** 원문은 arxiv.org/abs/2507.11473(v2)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 입장문의 구조, 논거와 근거 위치, 한계 |
| `analysis/02_prior_work.md` | 계보, 후속 문헌, 관련 분석 |
| `analysis/03_analysis.md` | 그림 1 그래프 검산, Baker 표 1·2 검산, 참고문헌 집계 |
| `analysis/04_claim_verification.md` | 주장별 판정 C1–C13 |
| `analysis/verify_claims.py`, `verify_claims_results.json` | 결정적 계산(난수 없음, numpy만) |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 |
| `report/crop_figures.py` | 논문 그림 1 자르기(원문 PDF 필요) |

## 재실행

```bash
curl -L -o paper/paper.pdf https://arxiv.org/pdf/2507.11473v2
pdftotext -layout paper/paper.pdf paper/paper.txt
OMP_NUM_THREADS=1 python3 -I analysis/verify_claims.py
OMP_NUM_THREADS=1 python3 -I analysis/plot_figures.py
```

`verify_claims.py`의 참고문헌 집계는 `paper/paper.txt`가 필요합니다. Baker 외 표 1·2 값은 스크립트 안의 상수로, 원문(arXiv:2503.11926) 6쪽과 부록 E에서 옮겼습니다.

## 출처와 라이선스

논문은 arXiv CC BY 4.0이고 원문 PDF에 저작권 고지가 없어 도식인 그림 1만 넣었습니다(`report/figures/paper_fig1.png`). 공식 코드는 없습니다. 이 글은 저자 개인의 견해를 담은 입장문(표지 각주)을 다루며 소속 기관의 입장이 아닙니다.
