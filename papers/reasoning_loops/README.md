# Wait, Wait, Wait... Why Do Reasoning Models Loop? (arXiv:2512.12895) 분석 노트

Pipis 외(ICML 2026 스포트라이트)를 검증 모드로 분석한 노트입니다. 열린 추론 모델의 응답 파일과 평가 코드가 공개되어 있지 않아 표 1·2와 그림 6·11·12의 인쇄값으로 표본 오차와 검정을 계산하고, 합성 별 그래프 과제는 흡수 마르코프 연쇄로 정확히 계산했습니다. 공식 코드(`microsoft/llm-looping`, 커밋 `373e845`, MIT)는 합성 실험만 담고 있어 정적으로만 읽었습니다. 구간은 닫힌 식(윌슨)이고 부트스트랩은 쓰지 않았습니다. **모델 추론, 학습, 가중치 다운로드, API 호출, 설치는 하지 않았습니다.** 논문은 arXiv 비독점 배포 라이선스라 논문 그림은 넣지 않았고 그래프는 모두 직접 그렸습니다. 원문 PDF는 넣지 않았습니다(arxiv.org/abs/2512.12895). 모델 출력 원문과 프롬프트도 넣지 않았습니다.

## 검증 결과 (요약)

- 온도 0 반복 비율 OpenThinker3-1.5B 0.30 대 교사 QwQ-32B 0.04는 문항 단위로도 성립합니다(Fisher p = 1e-4). AIME 60문항에서 학생 7B 대 교사(0.10 대 0.04)와 Qwen 7B 대 32B는 p = 0.27로 구분되지 않고 GPQA(198문항)에서는 성립합니다.
- 표 1 45칸 중 22칸이 k/60 격자 밖이라 온도 0 응답이 문항 안에서 완전히 같지 않고, 유효 표본은 60과 1,200 사이입니다. Phi-4의 RL 영향이 작다는 서술은 동등성이 성립하지 않습니다(90% 반폭 0.149).
- 반복 정의 (10,10)에서는 교사도 49%이고 학생/교사 비가 7.5에서 1.7로 줄어듭니다. 어려운 문항 효과는 R1-Distill 4개 모델만 Holm 보정 후 유의합니다.
- 교사 길이 24.5(논문 24.6), 구분 불가 마르코프 학생의 온도 1 길이 69.7(논문 학습 모형 67.4)로 2.74배가 산술의 결과임을 보였습니다.
- v2에서 v3로 패딩 오류를 고쳐 합성 모델을 다시 학습한 뒤 길이 비가 4.4배에서 2.74배, top 일치율이 98.7%에서 80.5%로 바뀌었습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 이웃 분석, 코드·자료 표 |
| `analysis/03_analysis.md` | 표본 오차, 정의 민감도, 합성 과제의 정확한 계산, 판본 비교 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C14 |
| `analysis/loops_checks.py`, `*_results.json` | 재계산 스크립트와 결과 |
| `analysis/r1_margin_phase.py`, `r3_repetition_accuracy.py` | margin 걷기·위상도의 정확한 계산, 반복·정확도 합산(결과 JSON 포함) |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 직접 그린 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 analysis/loops_checks.py && python3 analysis/plot_figs.py
```

재계산은 CPU 1초 안팎, 메모리 약 12 MB입니다(numpy, scipy, matplotlib). 입력은 논문 표·그림에서 읽은 값과 본문 수치뿐이라 별도 자료 파일이 필요 없습니다.

## 출처와 라이선스

논문은 arXiv 비독점 배포 라이선스입니다. 공식 코드 저장소는 MIT 라이선스이고 이 노트에는 코드를 넣지 않았습니다.
