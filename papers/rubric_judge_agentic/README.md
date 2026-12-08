# Can LLM-as-a-Judge Reliably Verify Rubrics in Agentic Scenarios? (arXiv:2606.29920, EMNLP 2026) 분석 노트

RuVerBench(Peng, Qi, Xia 외, EMNLP 2026 본회의, ACL Anthology 2026.emnlp-main.2192)의 공개 결과 파일(판정자별 범주 재현율, 금본위 라벨)에서 판정자 18개 x 2 도메인의 혼동 행렬을 정수로 복원해 정확도, 민감도, FPR, Youden J, 상수 바닥, 범주별 성능, 판정자 쌍의 구분 가능 범위(짝 정보 없이 계산한 양 끝, Holm), 오류 겹침, 프롬프트·배치·투표 표를 다시 계산했습니다. 판정자 호출, 설치, 시뮬레이션은 하지 않았습니다. 논문은 `https://aclanthology.org/2026.emnlp-main.2192/`와 `https://arxiv.org/abs/2606.29920`에서 받을 수 있습니다.

## 요약

- 보고서(DR)에서 상위 판정자의 J는 0.82-0.90, 궤적(AC)에서 상위 4개는 J 0.70-0.76, FPR 17-26%이고 AC에서 18개 중 7개가 항상-충족 상수(정확도 0.828)보다 낮습니다.
- AC의 범주 병목(Tools, Planning)은 미충족 11-12개에 기대 표본이 지탱하지 못하고, 이웃 순위 16쌍은 모두 구분되지 않습니다.
- 판정자 오류는 독립 가정의 2-4배 겹치고, 프롬프트·배치·투표 효과는 모델과 지표에 따라 갈립니다.
- **판정자별 문항 예측은 공개되지 않아** 같은 문항 짝 McNemar와 군집 부트스트랩은 계산하지 못하고 가능 범위만 냈습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 구성, 평가 설정, 결과, 판본과 학회 |
| `analysis/02_prior_work.md` | 계보, 관련 연구, 자료 표 |
| `analysis/03_analysis.md` | 재계산과 검증 |
| `analysis/04_code_verification.md` | 공식 코드·데이터 대조(K1-K6, D1-D9)와 주장 검증(C1-C10) |
| `analysis/recompute.py`, `plot_figures.py`, `recompute_results.json` | 재계산, 그래프, 결과 |
| `report/figures/` | 우리가 그린 그래프 5장 |

## 재실행

```bash
# 공식 저장소를 이 폴더의 data/RuVerBench/ 에 받아 둡니다 (THU-KEG/RuVerBench 커밋 0af0256, 데이터는 CC BY-NC 4.0 + 상류 조건)
mkdir -p data && git clone --depth 1 https://github.com/THU-KEG/RuVerBench data/RuVerBench
# numpy, scipy, matplotlib 필요
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/recompute.py      # 약 1초
python3 -I analysis/plot_figures.py
```

`recompute.py` 안의 표 2·15 값은 논문 PDF에서 손으로 옮겼으니 원문과 대조해 쓰세요.

## 출처와 라이선스

논문 그림은 쓰지 않았습니다(arXiv 라이선스는 비독점 배포이고 Anthology PDF 첫 쪽에 학회 저작권 표기가 있음). 결과 JSON은 공식 저장소 집계에서 우리가 계산한 값이며 데이터 원문은 포함하지 않습니다.
