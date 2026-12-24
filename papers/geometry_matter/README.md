# GeoSR (arXiv:2603.26639) 분석 노트

*Make Geometry Matter for Spatial Reasoning*(Zhang, Shen, Wang, Pan, Wang, ECCV 2026 구두)의 **인쇄된 표를 다시 계산**하고, 공개 벤치마크의 문항 수(DSR-Bench 1450, VSI-Bench 5130)로 표본 오차 민감도를 계산하고, 공식 저장소(github.com/SuhZhang/GeoSR, master cac5017, static d245535, dynamic 122e869)를 **정적으로만** 읽어 논문과 대조한 자료입니다. **모델 추론, 학습, 체크포인트·영상 다운로드, 설치, 공식 코드 실행은 하지 않았습니다.** 분석 판은 arXiv v1(2026-03-27)입니다. 논문은 arXiv 비독점 배포 라이선스라 논문 그림은 싣지 않았고 직접 그린 그래프만 있습니다. 원문은 arxiv.org/abs/2603.26639에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 주장별 근거 위치, 한계 |
| `analysis/02_prior_work.md` | 계보, 구성 요소별 출처, 자료 표(라이선스, 별, 마지막 push) |
| `analysis/03_analysis.md` | 표 재계산, "쓰이지 않는다"의 근거, 표본 오차 민감도, 통제 점검, 분해, 벤치마크 구성, 비용 산술 |
| `analysis/04_code_verification.md` | 논문 대 코드 차이 D1-D12, 일치 K1-K6, 주장 검증 C1-C8 |
| `analysis/table2_data.py` | 논문 표 1-5 수치 옮김과 공개 문항 수 |
| `analysis/recompute.py`, `*_results.json` | 평균 재계산, 문항 격자 점검, 표본 오차 민감도, 분해, 파라미터·학습량 산술 |
| `analysis/dsr_choice_bias.py`, `*_results.json` | DSR-Bench 정답 위치·선택지 구조 편향 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 세 장 |

## 재실행

`recompute.py`는 논문 표 인쇄값과 코드에 적은 공개 값만 쓰므로 입력 파일이 없습니다. `dsr_choice_bias.py`만 `data/benchmark.parquet`(HF `TencentARC/DSR_Suite-Data`, 190 KB)이 필요합니다(pandas, pyarrow).

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p data && curl -L -o data/benchmark.parquet https://huggingface.co/datasets/TencentARC/DSR_Suite-Data/resolve/main/benchmark.parquet
python3 -I analysis/recompute.py
python3 -I analysis/dsr_choice_bias.py
python3 -I analysis/plot_figures.py
```

각 스크립트는 CPU에서 수 초이고 메모리는 20 MB 이하입니다(numpy 없이 표준 라이브러리, 그래프만 matplotlib). 난수는 쓰지 않고 시뮬레이션은 없습니다.

## 출처와 라이선스

논문은 arXiv 비독점 배포 라이선스입니다. 공식 코드와 체크포인트, DSR Suite 자료는 Apache-2.0이지만 이 폴더에는 넣지 않았고, 원문 PDF도 포함하지 않습니다. 이 폴더의 분석과 스크립트는 논문의 인쇄된 표와 공개 자료, 공개 코드의 읽은 내용을 바탕으로 다시 계산한 것입니다.
