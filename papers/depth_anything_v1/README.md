# Depth Anything (arXiv:2401.10891) 분석 노트

Yang 외(CVPR 2024 포스터)를 검증 모드로 분석한 노트입니다. 논문의 표를 다시 계산하고, 평가 표본 수 대비 민감도를 구하고, 기준선(MiDaS v3.1, ZoeDepth)의 자기 보고와 대조하고, 식 5-9를 구현해 성질을 확인했고, 공식 코드를 정적으로 읽어 논문과 대조했습니다. **모델 추론, 학습, 데이터·가중치 다운로드, 설치는 하지 않았습니다.** 논문의 arXiv 라이선스가 CC BY가 아니라 논문 그림은 넣지 않았고 모든 그래프는 직접 그렸습니다. 원문 PDF와 공식 코드는 넣지 않았습니다(arxiv.org/abs/2401.10891, github.com/LiheYoung/Depth-Anything).

## 검증 결과 (요약)

- 표 9: 의사 라벨을 단순히 더한 이득은 평균 AbsRel -0.6%(세 칸은 악화), 강한 증강 -3.5%p, 특징 정렬 -3.2%p(ViT-L, 시드 1개). 무라벨 학습의 몫은 MiDaS 대비 개선의 35%이고 평균 개선의 43%는 Sintel 한 칸입니다.
- 표 2의 MiDaS 행은 MiDaS v3.1 논문 값과 다른 저자 재측정입니다(ETH3D 0.066 대 0.139, Sintel 0.237 대 0.587). "ViT-B가 MiDaS보다 분명히 우월"은 NYU에서 성립하지 않고, 가정한 편차에서 DA-L은 ETH3D를 뺀 5칸에서 MiDaS와 구별되며 L 대 B의 순서는 구별되지 않습니다.
- 표 5의 SUN RGB-D: 재현 ZoeDepth 0.520 대 ZoeDepth 논문 0.119, Depth Anything 0.500도 자기 보고보다 나쁩니다. 표 3 NYU에서도 재현 ZoeDepth가 6개 지표 중 5개에서 자기 보고보다 나쁩니다.
- 식 9의 허용 여백과 정규화 분모가 식에 없어 손실 규모가 두 배(0.2316 대 0.4707) 갈립니다. 표 12에서 α = 1.00은 L_feat를 쓰지 않은 경우보다 4.4% 나쁩니다.
- 공식 코드에는 상대 깊이 학습 코드와 평가 스크립트가 없습니다. 메트릭 미세조정과 분할 설정, 파라미터 수(24.79M, 97.47M, 335.32M)는 논문과 일치합니다. 표 1의 라벨 합은 1.599M입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법(식 1-9), 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 후속 판이 바꾼 것, 자료 표 |
| `analysis/03_analysis.md` | 표 재계산, 민감도, 기준선 대조, 손실식 검산, 학습 산술 |
| `analysis/04_code_verification.md` | 논문 대 공식 코드(M1-M6, D1-D10), 주장 검증 C1-C9 |
| `analysis/table_check.py`, `table_check_results.json` | 재계산 스크립트와 결과 |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 직접 그린 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd analysis && python3 table_check.py && python3 plot_figs.py
```

CPU에서 수 초이고 메모리는 약 12 MB입니다(numpy, matplotlib 필요).

## 출처와 한계

논문 표 값은 pdftotext 전사이고 ZoeDepth(arXiv:2302.12288), MiDaS v3.1(arXiv:2307.14460)의 값은 해당 논문에서 옮겼습니다. 평가 이미지 수는 논문에 없어 공식 저장소의 파일 목록(KITTI 697, NYU 654)과 ZoeDepth 표 7로 채웠고 Sintel, ETH3D, DIODE는 확인하지 못했습니다. 이미지별 결과가 공개되어 있지 않아 z 값은 편차를 가정한 민감도입니다.
