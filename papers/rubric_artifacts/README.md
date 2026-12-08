# Judging LLM-as-a-Judge: Concerning Rubric Artifacts (arXiv:2609.02942, EMNLP 2026) 분석 노트

Bagaria, Sundaram, Krishnan, Ravindran(EMNLP 2026 본회의, ACL Anthology 2026.emnlp-main.2612)의 주장 "루브릭 문구만으로 소형 판정자의 판정을 예측할 수 있다"를 논문에 인쇄된 그림 7의 혼동 행렬 8개와 표 2-6으로 다시 계산했습니다. 공식 코드·데이터가 없어(각주 1이 자리표시자) 인쇄값만 썼고, 상류 HealthBench Hard 공개 파일로 루브릭 극성을 셌습니다. 판정 호출, 학습, 설치, 시뮬레이션은 하지 않았습니다. 논문은 `https://aclanthology.org/2026.emnlp-main.2612/`와 `https://arxiv.org/abs/2609.02942`에서 받을 수 있습니다.

## 요약

- 예측기는 루브릭 문구만 입력받는 분류기이고 판정자는 Qwen2.5-7B 하나입니다. 표의 Gemma, LLaMA 등은 응답 생성기입니다.
- 균형 정확도(BAcc)는 0.705-0.836(그림 7 재계산)이나 정확도는 Eval에서만 항상-최빈 상수를 넘고(+3.3~13.2%p) Hard 4칸 중 2칸은 상수 이하입니다.
- 표 2의 홀드아웃과 5겹 평균이 20칸 모두 같고, 그림 7의 행 합계가 네 코호트에서 같고 표 4와 맞지 않으며, 식 (2)의 고착률은 44.4%입니다(인쇄 39.6%).
- 타당한 판정자도 루브릭별 통과율로 루브릭만으로 예측되므로 인공물의 크기는 식별되지 않습니다. 반사실 뒤집기는 독립 판정의 기대와 0.2-1.8점 차이이고 응답 반전의 짝 Youden J는 0.199 [0.135, 0.262]입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 결과, 판본과 학회 |
| `analysis/02_prior_work.md` | 계보, 관련 연구, 자료 표 |
| `analysis/03_analysis.md` | 재계산과 검증 |
| `analysis/04_code_verification.md` | 코드·데이터 부재 확인, 논문 내부 차이, 주장 검증 |
| `analysis/recompute.py`, `hard_polarity.py`, `plot_figures.py`, `*_results.json` | 재계산, 극성 집계, 그래프, 결과 |
| `report/figures/` | 우리가 그린 그래프 3장 |

## 재실행

```bash
# numpy, scipy, matplotlib 필요
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/recompute.py          # 0.1초, 인쇄값만 사용
mkdir -p data && curl -sL https://huggingface.co/datasets/openai/healthbench/resolve/main/hard_2025-05-08-21-00-10.jsonl -o data/hard.jsonl   # 12.6 MB, MIT
python3 -I analysis/hard_polarity.py
python3 -I analysis/plot_figures.py
```

`recompute.py` 안의 그림 7·표 2-6 값은 논문 PDF에서 손으로 옮겼고, 그림 9 막대는 눈으로 읽은 값(±0.01)이니 원문과 대조해 쓰세요.

## 출처와 라이선스

논문 그림은 쓰지 않았습니다(분석한 Anthology PDF 첫 쪽에 학회 저작권 표기가 있음). 결과 JSON은 인쇄값과 HealthBench Hard 공개 파일(MIT)에서 우리가 계산한 집계이며 데이터 원문은 포함하지 않습니다.
