# Thought Branches (arXiv:2510.27484) 분석 노트

*Thought Branches: Interpreting LLM Reasoning Requires Resampling*(Macar, Bogdan, Rajamanoharan, Nanda; ICLR 2026 포스터)은 추론 모델의 CoT를 한 번이 아니라 부분 CoT 뒤를 재표집한 분포로 해석하자는 방법론 논문입니다. 저자가 코드 저장소에 올린 결과 CSV(이력서 군집·매개 입력, 이식 재표집 47문항)로 그림 5·6과 §4의 수치를 다시 계산했고, 표 1·5의 산술과 표본 수 민감도, 공개 코드의 KL 평활화를 닫힌 식으로 점검했으며, 공식 코드(MIT)는 정적으로만 읽어 14개 항목(D1–D14)을 논문과 대조했습니다. **모델 추론, 학습, 설치, API 호출, 공식 코드 실행은 하지 않았고 협박·내부고발 롤아웃(12.8 GB, 1.6 GB)은 받지 않았습니다.** 협박 시나리오 프롬프트와 CoT 원문은 옮기지 않았습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법(식 1–3, 알고리즘 1), 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 자료 표 |
| `analysis/03_analysis.md` | 표 1·5 산술과 표본 수 민감도, KL 평활화, 그림 2·3 읽기값, 이식 재표집, 이력서 재계산 |
| `analysis/04_code_verification.md` | 논문 대 공식 코드 D1–D14 |
| `analysis/resume_recompute.py`, `resume_recompute_results.json` | 이력서 상관·순열·매개 재계산 |
| `analysis/fig5_selection_kl.py`, `fig5_selection_kl_results.json` | 이식 곡선, 선별 통과 확률, KL 평활화, 표 산술 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 |
| `report/crop_figures.py` | 논문 그림 2–5 자르기(원문 PDF 필요) |

## 재실행

```bash
curl -L -o paper/paper.pdf https://arxiv.org/pdf/2510.27484v2
git clone --depth 1 https://github.com/interp-reasoning/thought-branches repo   # 커밋 9e2bba4
mkdir -p data && cp -r repo/resume_analysis/bias_csvs data/resume_bias_csvs
cp repo/faithfulness/dfs/faith_counterfactual_qwen-14b.csv repo/faithfulness/dfs/faithfulness_results_with_token_counts.csv data/
OMP_NUM_THREADS=1 python3 -I analysis/resume_recompute.py
OMP_NUM_THREADS=1 python3 -I analysis/fig5_selection_kl.py
OMP_NUM_THREADS=1 python3 -I analysis/plot_figures.py
```

## 출처와 라이선스

논문은 arXiv CC BY 4.0이고 원문 PDF에 저작권 고지가 없어 차트인 그림 2–5만 넣었습니다(`report/figures/paper_fig2–5.png`). 그림 1(만화 아이콘과 CoT 문장)과 그림 6(CoT 문장 예시)은 넣지 않았습니다. 공식 코드(github.com/interp-reasoning/thought-branches)는 MIT입니다.
