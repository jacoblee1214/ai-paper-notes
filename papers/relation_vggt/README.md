# RelationVGGT (arXiv:2610.00970) 분석 노트

*RelationVGGT: Visual Geometry Transformers for 3D Spatial Relation Segmentation*(Kim, Choe, Lee, Wang, Kim, NeurIPS 2026 포스터)의 **인쇄된 표를 다시 계산**하고, 저자가 공개한 벤치마크 주석(2.7 MB, 이미지 없음)으로 구성을 분석하고, 공식 저장소(github.com/minsu1206/RelationVGGT, 커밋 1e0cdd0)를 **정적으로만** 읽어 논문과 대조한 자료입니다. **학습, 모델 추론, 설치, 공식 코드 실행은 하지 않았습니다.** 분석 판은 arXiv v2(2026-10-05)입니다. 논문은 arXiv 비독점 배포 라이선스라 논문 그림은 싣지 않았고 직접 그린 그래프만 있습니다. 원문은 arxiv.org/abs/2610.00970(v2)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 주장별 근거 위치, 한계, 판본 v1 대 v2 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 자료 표(라이선스, 별, 마지막 push) |
| `analysis/03_analysis.md` | 벤치마크 구성, 표 재계산과 표 사이 일치, 표본 오차 민감도, 계산량과 26 ms 검산, 부록 감사 재계산 |
| `analysis/04_code_verification.md` | 논문 대 코드 차이 D1-D10, 일치 K1-K10, 주장 검증 C1-C11 |
| `analysis/benchmark_stats.py`, `*_results.json` | 공개 주석 zip에서 질의·장면·관계 가족·마스크 면적 통계 |
| `analysis/recompute.py`, `*_results.json` | 표 1·2·3·4·5·11·12 재계산, 평균, mAcc 격자, 부록 감사, 민감도 |
| `analysis/compute_check.py`, `*_results.json` | 파라미터 수, 순전파 FLOPs, 26 ms 검산 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장 |

## 재실행

`benchmark_stats.py`만 입력 파일이 필요합니다(HF `minsu1206/RelationVGGT-benchmark`의 `relationvggt_benchmark_annotations.zip`, 2.7 MB를 `data/ann.zip`으로). 나머지는 표에 인쇄된 숫자와 공개 config 값만 씁니다.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p data && curl -L -o data/ann.zip https://huggingface.co/datasets/minsu1206/RelationVGGT-benchmark/resolve/main/relationvggt_benchmark_annotations.zip
python3 -I analysis/benchmark_stats.py
python3 -I analysis/recompute.py
python3 -I analysis/compute_check.py
python3 -I analysis/plot_figures.py
```

각 스크립트는 CPU에서 수 초이고 메모리는 200 MB 이하입니다(numpy, matplotlib 필요). 압축 해제 시 마스크가 1 GB를 넘으므로 풀지 않고 zip에서 하나씩 읽습니다. 난수는 쓰지 않고 시뮬레이션은 없습니다.

## 출처와 라이선스

논문은 arXiv 비독점 배포 라이선스입니다. 공식 코드는 PanSt3R 비상업 라이선스라 이 폴더에 넣지 않았습니다. 이 폴더의 분석과 스크립트는 논문의 인쇄된 표와 공개 주석, 공개 코드의 읽은 내용을 바탕으로 다시 계산한 것이며 원문 PDF는 포함하지 않습니다.
