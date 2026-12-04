# Training Compute-Optimal Large Language Models (Chinchilla) (arXiv:2203.15556) 분석 노트

Hoffmann 외(2022)의 계산 최적 배분 논문을 구현 모드로 분석한 노트입니다. 논문에 코드와 원자료가 없어서, Besiroglu 외(2024)가 논문 그림 4에서 읽어 공개한 점 245개로 접근 3의 모수 적합(Huber, L-BFGS, 초기값 격자 4500개)을 다시 하고, 접근 2를 점에서 재구성하고, 표 2·3·A3과 식 4를 재계산하고, 신뢰구간 지적을 부트스트랩으로 확인하고, 최적화 설정에 따른 흔들림, Kaplan과의 불일치 후보, Chinchilla 대 Gopher(계산량, MMLU 표본 오차)를 정리했습니다. 최소 구현(`analysis/minimal_impl.py`, numpy와 scipy)과 테스트 24개가 있습니다. 신경망 학습, 모델 추론, API 호출은 하지 않았습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 비독점 배포 라이선스). **Besiroglu 외의 데이터 파일은 그 저장소에 라이선스 표기가 없어 넣지 않았습니다.** 아래 명령으로 받으면 데이터가 필요한 계산과 테스트가 돕니다(없으면 그 테스트는 건너뜁니다).

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 세 접근(식 번호), 결과 표, 한계 |
| `analysis/02_prior_work.md` | 이전·이후 문헌(읽은 범위 표시), 식 형태 비교 |
| `analysis/03_analysis.md` | 식 4 유도, 표 재계산, 접근 3 재적합, 부트스트랩, 설정 민감도, 접근 2 재구성, Kaplan 불일치 후보, Chinchilla 대 Gopher |
| `analysis/04_claim_verification.md` | 이후 문헌이 확인·수정·반박한 주장 C1-C13 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 최소 구현과 테스트 24개 |
| `analysis/minimal_impl_results.json` | 모든 part의 결과 |
| `analysis/make_figures.py`, `report/figures/own_refits.png` | 우리가 그린 그래프 |

## 재실행

이 폴더의 루트에서 실행합니다.

```bash
mkdir -p data
# Besiroglu 외가 그림 4에서 읽은 점(라이선스 표기 없음, 커밋 92258837, 23 KB)
curl -L -o data/svg_extracted_data.csv https://raw.githubusercontent.com/epoch-research/analyzing-chinchilla/92258837425e1b5f2851d624287f0120583a3d0e/data/svg_extracted_data.csv
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 analysis/minimal_impl.py all   # numpy, scipy. 약 31초 (part: fit boot sens iso tables toy mmlu)
python3 analysis/make_figures.py       # matplotlib
python3 -m pytest analysis -q          # 24개
```

## 출처와 라이선스

- 논문: arXiv 비독점 배포 라이선스 1.0(abs 페이지 확인). 그림은 넣지 않았습니다. 논문 코드와 원자료는 공개되지 않았습니다.
- 학회: NeurIPS 2022 Outstanding Paper(공식 목록 확인). NeurIPS 제목은 An empirical analysis of compute-optimal large language model training.
- MMLU 과제별 문항 수는 논문에 없는 외부 값입니다(합 14,042와 표 6의 평균 일치로 점검).
