# DataComp-LM (arXiv:2406.11794, NeurIPS 2024 D&B 포스터) 분석 노트

*DataComp-LM: In search of the next generation of training sets for language models* (arXiv v4, 2025-04-21)를 저자 공개 평가 JSON 156개와 416행 실험 DB 재계산, PDF 벡터 그림 3·9의 점 판독, 공개 사람 라벨 재계산, 공식 코드·설정 정적 대조로 분석한 자료입니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(그래프는 모두 우리가 그렸습니다). 모델 학습·추론, 데이터셋 다운로드는 하지 않았습니다.

## 결과 요약

- 논문 표 66행이 공개 JSON의 v1 CORE와 모두 일치합니다. 저장소가 2025-09에 무작위 기준선(12개 과제)을 고쳐 모든 CORE가 평균 2.33점(0.98–2.64) 내려가고 서열은 보존됩니다(Spearman 0.9996).
- fastText 필터는 기본 필터·PageRank·SemDedup·BGE보다 +2.7–4.1점(SD 0.9에서도 z 2.1–3.2)이지만 AskLLM·perplexity·top-k와의 차이(+1.0–1.6)는 SD 0.9에서 유의하지 않습니다. 공개 자료에 시드 반복이 없습니다.
- 그림 3의 점에서 규모 간 상관 r 0.837, 0.955, 0.982를 재현했으나 약한 기준 4개와 변형 6개의 격차에서 옵니다. 변형 6개만 보면 r -0.23(400M), 0.44(1B), 0.39(3B)이고 구간이 0을 포함합니다.
- 그림 9의 R² 0.292를 재현했으나 패널 (a)는 p 0.031의 음의 상관이고 AskLLM 한 점이 만든 것입니다.
- BoolQ(기준선 62)가 7B-1x CORE 이득의 26%입니다. BFF 최소 n-gram 5는 CORE -1.3인데 MMLU -11.8입니다.
- 최종 7B 모델은 계산량이 맞고 CORE는 Llama 3 8B와 같지만 MMLU는 2.5점 낮습니다(z 4.4).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트(게시용, 논문 그림 없음) |
| `analysis/01_paper_analysis.md` | 문제, 벤치마크 설계, DCLM-Baseline 구성, 주장 P1–P14, 한계 |
| `analysis/02_prior_work.md` | 구성 요소의 출처, FineWeb와의 비교, 이후 문헌(초록 수준), 자료 표 |
| `analysis/03_analysis.md` | 검증 V1–V13 |
| `analysis/04_code_verification.md` | 논문 ↔ 코드·자료 대조 D1–D9, 논문 내부 소견 E1–E9, 주장 판정, 이후 문헌 C1–C4, 학회 확인 |
| `analysis/run_checks.py`, `results.json` | 모든 재계산과 결과 |
| `analysis/extract_fig_points.py`, `fig_points.json` | PDF 벡터 그림 3·9에서 점을 읽는 스크립트와 결과 |
| `analysis/plot_figures.py`, `figures/` | 그래프 세 장 |

## 재실행

원문 PDF와 공개 평가 결과는 이 폴더에 없으므로 아래처럼 받습니다. 스크립트는 `data/`와 `paper/`를 이 폴더 루트 기준으로 찾습니다.

```bash
pip install numpy pandas scipy matplotlib pymupdf     # CPU, 수 초
mkdir -p paper data/eval_meta data/human
curl -L -o paper/paper.pdf https://arxiv.org/pdf/2406.11794v4
git clone --depth 1 https://github.com/mlfoundations/dclm repo   # 커밋 361714bdd60b, 294 MB
cp -r repo/exp_data/evals repo/exp_data/models data/
cp repo/assets/DCLM_model_database.csv data/
cp repo/eval/eval_meta_data.csv repo/eval/eval_meta_data_v1.csv repo/eval/additional_aggregation.json data/eval_meta/
cp repo/data/majority_data.jsonl repo/data/agreement_data.jsonl data/human/
cd analysis
python3 extract_fig_points.py ../paper/paper.pdf fig_points.json
python3 run_checks.py
python3 plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 공개되어 있습니다(arXiv 라이선스 페이지 확인). 데이터셋은 CC-BY-4.0, 코드는 MIT. 원문 PDF 부록의 웹 문서 예시에는 제3자 저작권 표기가 있어 논문 그림은 넣지 않았습니다.
- 공식 코드 `github.com/mlfoundations/dclm`(MIT)은 정적으로만 읽었고 이 폴더에 넣지 않았습니다.
- 공개 평가 결과·설정 파일·사람 라벨은 위 저장소에서 받으며 이 폴더에 넣지 않았습니다.
