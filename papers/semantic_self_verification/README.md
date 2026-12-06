# NP-Hard Lower Bound Complexity for Semantic Self-Verification (arXiv:2501.15446, EACL 2026) 분석 노트

이론 논문(실험 없음)의 정의, 3-SAT 환원, 추론을 검산한 자료입니다. 작은 파이썬 토이(표준 라이브러리, 약 25초)로 환원의 양방향 정확성, 논문 §5 예시가 2-SAT임, 의미적 유일성 추측의 정의 문제, 최악 대 전형 비용, 인증서 검사의 선형성을 확인했습니다. 논문에는 그림이 없고 이 폴더의 그래프는 우리가 토이 결과로 그린 것입니다. 원문 PDF는 넣지 않았습니다.

## 구현 가능성 (요약)

- **공식 코드가 없습니다.** 모델 호출, 설치는 하지 않았습니다.
- **재현:** 토이는 CPU 수십 초, 표준 라이브러리. 그래프는 matplotlib.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 판본, 형식화, 환원, 논의의 주장, 주장 목록 |
| `analysis/02_prior_work.md` | 계보, 이웃 이론, 경험적 문헌과의 대응, 자료 표 |
| `analysis/03_analysis.md` | 환원 검산, §5 예시의 2-SAT, SU 추측, 최악 대 전형, 검증자 부재 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C11 |
| `analysis/ssv_toy.py`, `ssv_toy_results.json` | 토이와 결과 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 |

## 재실행

```bash
cd analysis
OMP_NUM_THREADS=1 python3 -I ssv_toy.py       # ssv_toy_results.json
python3 -I plot_figures.py                     # matplotlib
```

## 출처와 라이선스

- 논문: Robin Young, EACL 2026(ACL Anthology 2026.eacl-long.60). arXiv abs는 CC BY-SA 4.0이고 Anthology는 CC BY 4.0이라는 사이트 고지가 있습니다. 이 폴더에는 논문 그림이 없고 원문 PDF도 넣지 않았습니다.
