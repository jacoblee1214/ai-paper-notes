# WSM: Decay-Free Learning Rate Schedule via Checkpoint Merging for LLM Pre-training (arXiv:2507.17634) 분석 노트

Tian 외(ICLR 2026 구두)를 검증 모드로 분석한 노트입니다. 학습률 감쇠를 상수 학습률 + 사후 체크포인트 병합으로 대체한다는 주장을, 식 검산(식 4, 정리 3.1), 그림 2 재현, 1차원 이차 모형의 닫힌 선형 재귀, 그림 3·4의 벡터 마커에서 읽은 값, 표 1–4·7–9와 초록의 재계산으로 점검했습니다. 공식 코드와 저자 결과 파일은 공개되어 있지 않습니다. **모델 학습, 추론, 표본 추출, 다운로드, 설치는 하지 않았습니다.** 논문은 arXiv 배포 라이선스라 논문 그림은 넣지 않았고 그래프는 모두 직접 그렸습니다. 원문 PDF는 넣지 않았습니다(arxiv.org/abs/2507.17634).

## 검증 결과 (요약)

- 식 4와 정리 3.1은 28개 조합에서 오차 8.9e-15로 맞고 그림 2의 막대 40개가 모두 재현됩니다. 임의의 갱신 수열에서 성립하는 대수 항등식입니다.
- "감쇠와 같다"는 1차 근사입니다. 1차원 모형에서 느린 방향은 같고 빠른 방향에서는 병합의 최종 분산이 Σc²(0.077–0.126)에서 멈추는 반면 감쇠는 0.002까지 내려갑니다. 평균 병합의 최종 학습률은 1/(k+1)(k = 12에서 7.7%)입니다.
- 그림 5(병합 대 감쇠 차이 −0.56–+0.24, 결합 이득 평균 +0.03)와 그림 8·9(병합의 조건수와 엔트로피는 상수와 감쇠 사이)도 읽었습니다. 그림 3·4에서 읽은 값(표 1·3의 최고값과 정확히 일치)으로 같은 400B에서 평균 병합(창 16) 63.85 대 WSD 62.67(+1.18), 선택 부풀림은 약 0.1점입니다. 병합 모델의 손실은 오히려 높습니다(표 5).
- WSM의 핵심 결과를 같은 설정에서 재현한 후속은 찾지 못했습니다(인용 20편 중 3편의 본문을 읽음). arXiv:2612.40275는 520M에서 균등 병합이 선형 감쇠에 모든 예산에서 진다고 보고합니다(손실 1.9141 대 1.8006. 균등 평균이고 평가가 손실이라 WSM의 가중 병합·점수 비교와 같지는 않음).
- 41과제 평균 +1.29(28승 13패)이나 GPQA 한 과제(198문항)가 전문 지식 이득의 54%이고 HumanEval은 164문항 중 +3문항입니다. 실행 1회.
- 표 4의 Language 열과 Overall, 표 9의 Multi-LogiEval 0.27과 Reasoning 평균, 초록의 세 수치, 최대 학습률(4.78e-4 대 3.74e-4)이 맞지 않습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 설정, 결과, 한계 |
| `analysis/02_prior_work.md` | 계보, 구성 요소별 출처, 가까운 대안, 자료 표 |
| `analysis/03_analysis.md` | 식 검산, 그림 2 재현, 계단 근사, 닫힌 재귀, 표 재계산, 읽은 값, 통계, 조건 대조 |
| `analysis/04_claim_verification.md` | 주장 검증 C1–C12 |
| `analysis/wsm_checks.py`, `wsm_checks_results.json` | 검증 스크립트(part: theorem, fig2, stairs, quad, tables, fig4, fig3, sft, stats)와 결과 |
| `analysis/make_figures.py` | 직접 그린 그래프 |
| `report/figures/` | 직접 그린 그래프 3개 |

## 재실행

```bash
mkdir -p paper && curl -L -o paper/paper.pdf https://arxiv.org/pdf/2507.17634v2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 analysis/wsm_checks.py all && python3 analysis/make_figures.py
```

검증은 CPU에서 수 초이고 메모리는 최대 약 120 MB입니다(numpy, scipy, matplotlib 필요, `fig3`·`fig4` part는 pymupdf와 원문 PDF가 있어야 돕니다). 나머지 part는 PDF 없이 돕니다.

## 출처와 라이선스

논문은 arXiv 배포 라이선스(nonexclusive-distrib 1.0)입니다. 이 노트의 문장과 직접 그린 그래프, 스크립트는 분석 결과이고 논문 그림은 포함하지 않습니다. 표 값은 논문 표를 옮겨 적었습니다.
