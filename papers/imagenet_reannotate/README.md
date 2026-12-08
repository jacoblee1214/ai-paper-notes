# Doomed to Re-Annotate, Forever: The ImageNet Story (arXiv:2608.13783, NeurIPS 2026 E&D 스포트라이트) 분석 노트

ImageNet-1k 검증 5만 장을 새 클래스 정의로 처음부터 다시 주석한 ReImageNet 논문의 그림 4와 표 1–4, 8의 인쇄값을 다시 계산하고, 저자 저장소에 있는 선행 재주석 라벨(ReaL, Shankar, Tsipras, Northcutt)로 표 8과 선행 오류율을 대조했습니다. ReImageNet 라벨 파일은 Hugging Face에서 접근 제한이라 받지 못했고, 그래서 이미지·문항별 재계산(순위 짝 검정 등)은 하지 못했습니다. 순위 영향은 표 1의 모델별 집계 정확도에서 구한 한계값입니다. 모델 호출, 이미지 다운로드, 설치는 하지 않았습니다. 논문 그림은 arXiv 라이선스 CC BY 4.0에 따라 도식·차트인 그림 4, 5, 16만 넣었고 그래프 세 장은 우리가 그렸습니다. 원문은 `https://arxiv.org/abs/2608.13783`에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **모델 호출, 이미지 다운로드, 설치는 하지 않았습니다.** 입력은 논문 표를 옮겨 적은 값과 선행 CSV(약 10 MB)이고 수 초(최대 RSS 76 MB) 안에 돕니다.
- **ReImageNet 라벨(`vrg-prague/ReImageNet`, 25.4 MB, cc-by-4.0)은 접근 제한**이라 약관 동의와 로그인이 필요합니다. 저자 코드 저장소에는 표 1·3·4를 만드는 스크립트와 모델 예측이 없습니다.
- **재현하려면** 라벨 접근과 모델 10개의 문항별 예측(ImageNet 검증 이미지, MLLM은 API)이 필요합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 재주석 절차, 결과, "Forever" 논거, 한계 |
| `analysis/02_prior_work.md` | 계보, 새로 보탠 것, 공개 자료 표 |
| `analysis/03_analysis.md` | 정의별 오류율, 표 1 가중 평균·b/c 분해, 순위 상관, 선행 수치 대조, 표 3·4 검산 |
| `analysis/04_claim_verification.md` | 주장 검증 C1–C10 |
| `analysis/recompute.py`, `plot_figures.py`, `recompute_results.json` | 재계산과 그래프 |
| `report/figures/` | 그래프 세 장과 논문 도식·차트 세 장 |

## 재실행

```bash
# 이 폴더에서. 선행 재주석 CSV 받기 (약 5 MB, 커밋 038a6fbb)
mkdir -p data/repo_files
B=https://raw.githubusercontent.com/klarajanouskova/ImageNet/038a6fbb0bf93c38a35c364eec3c97eed7629fc9/eval_corrections/load_data/validation_correction
curl -sL $B/imagenet_real/real.csv -o data/repo_files/real.csv
curl -sL $B/imagenet_multilabel/multilabel.csv -o data/repo_files/multilabel.csv
curl -sL $B/imagenet_finegrained/finegrained.csv -o data/repo_files/finegrained.csv
curl -sL $B/imagenet_label_errors/label_errors_og_met.csv -o data/repo_files/label_errors_og_met.csv
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/recompute.py
python3 -I analysis/plot_figures.py
```

## 출처와 라이선스

논문은 CC BY 4.0(arXiv abs 확인)입니다. 라벨 데이터셋은 접근 제한이며 재배포하지 않습니다. 선행 재주석 CSV는 저자 저장소(라이선스 표기 없음)에 있어 재배포하지 않고 위 명령으로 받습니다.
