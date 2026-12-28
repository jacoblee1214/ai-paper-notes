# Perception Test: A Diagnostic Benchmark for Multimodal Video Models (arXiv:2305.13786) 분석 노트

Pătrăucean 외(NeurIPS 2023 Datasets and Benchmarks 포스터)를 검증 모드로 분석한 노트입니다. 저자가 공개한 객관식 질문 주석(학습, 검증, 시험)과 공식 노트북으로 규모, 영역×추론 표, 기준선, 표본 오차를 다시 계산했습니다. **영상, 모델, 시험 정답은 받지 않았고 모델 추론과 학습은 하지 않았습니다.** 학습 분할의 전체 주석 zip(26 MB, 물체·행동·소리 구간 포함)은 받아 집계만 냈습니다. 논문은 arXiv 비독점 배포 라이선스라 논문 그림은 넣지 않았고 그림은 모두 직접 그린 차트입니다. 문항 원문은 넣지 않고 집계 수치만 넣었습니다. 원문 PDF는 넣지 않았습니다(arxiv.org/abs/2305.13786).

## 검증 결과 (요약)

- 영상 10,361개, 객관식 38,060문항(7,392 / 19,140 / 11,528), 고유 질문 132개, 모두 3지선다로 논문 표 3과 같습니다. 표 3의 영역별 수는 질문 수가 아니라 태그 출현 수입니다(문항당 1.80개, 공개 주석 비율 0.696-0.698).
- 독립 단위는 질문 132개입니다. 반사실 칸 357문항은 질문 5개에서 나오고 질문 군집 설계 효과는 21입니다.
- 영상을 안 보는 기준선이 55%입니다(노트북 정의 55.11%, 선택지 텍스트 선행 확률 55.9%). 채우기 선택지 때문에 우연은 36.7%이고 영역별 기준선은 기억 39.3, 물리 56.2입니다.
- 사람 91.4%는 126문항 표본이고 질문 단위 Wilson 95% [85.0, 95.1]입니다. 영역·추론별 사람 값은 공식 노트북에만 있습니다.
- 큰 Flamingo가 더 나쁘다는 서술은 질문 군집 보정에서 구별되지 않습니다. 학습 분할은 후속 모델의 학습에 쓰였습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 설계, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 후속 문헌의 점수, 자료 표 |
| `analysis/03_analysis.md` | 재계산, 기준선, 표본 오차, 사람 기준선 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C14, 공개 자료 차이 D1-D6 |
| `analysis/pt_checks.py`, `pt_checks_results.json` | 주석 집계 스크립트와 결과 |
| `analysis/freq8_expected.py`, `freq8_expected_results.json` | 8-shot 빈도 기준선 기댓값(초기하 열거) |
| `analysis/train_annotation_counts.py`, `train_annotation_counts_results.json` | 학습 주석 전체의 주석 수 집계(표 3 대조) |
| `analysis/read_figure3.py`, `figure3_read_results.json` | 논문 그림 3 막대 판독(그림에서 읽은 값, 원문 PDF 필요) |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 직접 그린 그래프 세 장 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p data && cd data
for s in train valid test; do curl -sLO https://storage.googleapis.com/dm-perception-test/zip_data/mc_question_${s}_annotations.zip; mkdir -p mc_question_${s}_annotations; bsdtar -xf mc_question_${s}_annotations.zip -C mc_question_${s}_annotations; done
cd .. && python3 -I analysis/pt_checks.py && python3 -I analysis/freq8_expected.py && python3 -I analysis/plot_figs.py
# 학습 전체 주석(26 MB zip, 132 MB JSON): curl -sLO https://storage.googleapis.com/dm-perception-test/zip_data/train_annotations.zip; mkdir -p data/train_annotations; bsdtar -xf train_annotations.zip -C data/train_annotations; python3 -I analysis/train_annotation_counts.py
```

검산은 CPU에서 1초 안팎이고 메모리는 약 17 MB입니다(표준 라이브러리, 그래프는 matplotlib). 주석 zip은 deflate64라 `bsdtar`로 풉니다.

## 출처와 라이선스

공식 저장소(github.com/google-deepmind/perception_test)는 코드 Apache-2.0, 나머지 자료 CC BY 4.0입니다. 인용한 후속 점수는 각 논문의 보고값입니다.
