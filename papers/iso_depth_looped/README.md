# How Much Is One Recurrence Worth? (arXiv:2604.21106, NeurIPS 2026 스포트라이트) 분석 노트

*How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models*(Schwethelm, Rückert, Kaissis, arXiv v4)의 핵심 수치, 반복 한 번의 가치 φ(결합 스케일링 법칙의 지수)와 두 사례 연구의 Δφ를 **그림 3과 5의 벡터 마커에서 읽은 점으로 다시 맞춘** 자료입니다. 논문은 CC BY 4.0이며 차트인 그림 1, 3, 5만 넣었고 나머지 그래프는 모두 우리가 그렸습니다. 논문은 arXiv:2604.21106에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **학습, 모델 추론, 합성 자료 시뮬레이션, 공식 코드 실행, 설치는 하지 않았습니다.** 입력은 arXiv 소스의 그림 PDF에서 읽은 점(`analysis/points_*.csv`)과 논문 표이고 `numpy`·`scipy`·`pymupdf`로 실행 하나가 2분 이내(최대 RSS 약 100 MB)입니다.
- **저자 저장소와 보관본에 실행별 손실 표와 법칙 적합 코드가 없어** 저자 입력으로 재현하지 못했고, 읽은 점(정밀도 약 0.0005 nats)으로 표 1, 2, 3, 8을 맞췄습니다. φ는 논문 0.459, 이 재적합 0.433입니다.
- **학습 재현에는 A100/H100 약 5,000 GPU-시간과 119 GB 사전 포장 데이터가 필요합니다**(논문 부록 B, 저자 README). 이 폴더는 학습을 재현하지 않습니다.
- **저자 코드와 데이터는 이 폴더에 넣지 않았습니다.**

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법(식 1–7), 실험 설계, 주요 결과 위치, 한계, v1–v4 |
| `analysis/02_prior_work.md` | 계보, 구성 요소별 출처, 이 저장소의 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 점 읽기 검증, 산술 검산, 표 1·2·8 재적합, φ 구간, 함수 꼴, 민감도, 외삽, 간격, 사례 연구 Δφ, 표 10 |
| `analysis/04_code_verification.md` | 논문 대 공식 코드 정적 대조(D1–D9)와 주장 검증(C1–C9) |
| `analysis/extract_points.py`, `extract_case_points.py`, `export_points.py`, `points_*.csv` | 그림 3, 5의 벡터 마커에서 점 읽기 |
| `analysis/lawlib.py`, `refit_joint.py`, `bootstrap_phi.py`, `case_studies.py`, `robust_variants.py`, `checks.py`, `table10_check.py`, `*_results.json` | 재적합, 부트스트랩, 사례 연구, 민감도, 산술 검산, 표 10 검정과 결과 |
| `analysis/make_figures.py`, `report/crop_figures.py`, `report/figures/` | 우리가 그린 그래프 네 장과 논문 그림 세 장 |

## 재실행

```bash
# 원문 PDF(crop_figures.py가 paper/paper.pdf를 읽음)와 arXiv 소스(그림 PDF가 들어 있음, 3.4 MB)
mkdir -p paper && curl -L -o paper/paper.pdf https://arxiv.org/pdf/2604.21106v4
mkdir -p .scratch/src && curl -L -o .scratch/src.tgz https://arxiv.org/e-print/2604.21106 && tar -xzf .scratch/src.tgz -C .scratch/src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/extract_points.py
python3 -I analysis/refit_joint.py formula     # 그다음 t7 (각각 약 1.5분)
python3 -I analysis/bootstrap_phi.py
python3 -I analysis/case_studies.py
python3 -I analysis/robust_variants.py
python3 -I analysis/checks.py
python3 -I analysis/table10_check.py
python3 -I analysis/make_figures.py
```

각 스크립트는 자기 폴더에 결과 JSON을 씁니다.

## 출처와 라이선스

- 논문은 arXiv에서 CC BY 4.0입니다. 차트인 그림 1, 3, 5는 그대로 잘라 넣었고 출처는 위 arXiv 번호입니다. 읽은 점 CSV는 이 그림에서 옮긴 파생 자료입니다.
- 저자 저장소(MIT)의 파일은 읽기만 했고 이 폴더에 복사하지 않았습니다.
