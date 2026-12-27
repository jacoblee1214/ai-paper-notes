# OLMo (arXiv:2402.00838, ACL 2024 Best Theme Paper) 분석 노트

*OLMo: Accelerating the Science of Language Models* (arXiv v4, 2024-06-07)를 표 재계산, 문항 표본 오차 검정, arXiv 4개 판 비교, PDF 벡터 그림 1·2·4의 점 판독, Dolma 논문과 구성표 대조, 공식 설정 정적 대조로 분석한 자료입니다. 원문 PDF와 공식 코드는 넣지 않았습니다. 모델 학습·추론, 데이터셋·가중치 다운로드는 하지 않았습니다.

## 결과 요약

- 구성에서 다시 센 파라미터 수가 HF 메타데이터와 정확히 같습니다(7B 6,888,095,744, 1B 1,176,764,416). 표 6 탄소 8행, 표 3 평균 11행도 재계산과 일치합니다. 69.78 tCO2eq은 A100 실행 한 줄의 값입니다.
- 평균은 Pythia 6.9B(+6.3)·RPJ-INCITE(+2.6)보다 높고 LLaMA·MPT와 구별되지 않으며 Falcon·Llama 2에는 -1.1~-1.2(경계)입니다. arc_e와 boolq는 유의하게 낮고 7B급 평균 순위는 5/7입니다.
- 비교 모델 점수가 arXiv 판마다 바뀌어(v1 → v2 Llama 2 arc_e 57.7 → 69.5, boolq 73.5 → 80.2) OLMo-7B(69.3, 전 판 동일)의 평균 순위가 2위에서 5위가 됐고 이유는 논문에 없습니다.
- 보조 6과제(표 7)로 "합산 기준 앞선다"는 근거가 없습니다(평균 차 |z| 최대 1.3, mrpc 68.4와 wnli 56.3은 다수 클래스 비율과 일치).
- 표 1의 1B "2T"는 설정·HF 카드·Dolma 논문에서 3.1T이고, 1B 스케줄은 코사인, 7B 설정에는 논문에 없는 초기 클리핑 완화와 임베딩 감쇠 제외가 있습니다. 2.46T 실행 설정은 저장소에 없습니다.
- 어닐링 이득은 8과제 평균 +0.28(6/8 상승, arc_e -2.5). Paloma는 11개 출처 중 4곳 공동 1위, 3곳 5위입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트(게시용) |
| `analysis/01_paper_analysis.md` | 문제, 구조·학습 설정, 주장 P1–P11, 한계 |
| `analysis/02_prior_work.md` | 구성 요소의 출처, Dolma 분석, 이후 문헌(초록 수준), 자료 표 |
| `analysis/03_analysis.md` | 검증 V1–V11 |
| `analysis/04_code_verification.md` | 논문 ↔ 설정 대조 D1–D13, 내부 일관성 E1–E10, 주장 판정, 학회 확인 |
| `analysis/run_checks.py`, `results.json` | 모든 재계산과 결과 |
| `analysis/extract_fig_points.py`, `fig_points.json` | PDF 벡터 그림 1·2·4에서 점을 읽는 스크립트와 결과 |
| `analysis/plot_figures.py`, `figures/` | 그래프 네 장 |

## 재실행

원문 PDF, 공식 설정, 보조 자료는 이 폴더에 없으므로 아래처럼 받습니다. 스크립트는 `paper/`, `repo/`, `data/`를 이 폴더 루트 기준으로 찾습니다.

```bash
pip install numpy scipy matplotlib pymupdf pyyaml     # CPU, 수 초
mkdir -p paper data/dolma_urls
curl -L -o paper/paper.pdf https://arxiv.org/pdf/2402.00838v4
git clone --depth 1 https://github.com/allenai/OLMo repo   # 커밋 090253dac6688f2532509daa7aa2eb5fae50e956, 401 MB (configs/official-0724만 필요)
for v in v1_5-sample v1_5; do curl -L -o data/dolma_urls/$v.txt https://huggingface.co/datasets/allenai/dolma/resolve/main/urls/$v.txt; done
cd analysis
python3 extract_fig_points.py ../paper/paper.pdf fig_points.json
python3 run_checks.py
python3 plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 공개되어 있습니다. 코드와 모델은 Apache-2.0, Dolma 데이터는 ODC-BY입니다.
- 공식 코드 `github.com/allenai/OLMo`는 정적으로만 읽었고 이 폴더에 넣지 않았습니다.
- 문항 수와 다수 클래스 비율은 HF datasets-server 메타데이터(2026-12-04)에서 가져왔습니다. PIQA, HeadQA, LogiQA의 문항 수는 조회에 실패해 공개 통계값을 썼습니다.
