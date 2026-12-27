# DINOv3 (arXiv:2508.10104) 분석 노트

Siméoni, Vo, Seitzer, Baldassarre, Oquab 외(TMLR 2026 논문, Featured 인증, NeurIPS 2026 저널 트랙 포스터)를 검증 모드로 분석한 노트입니다. 표·식 재계산, 공식 코드(`facebookresearch/dinov3`)의 정적 대조, 통계 점검을 했습니다. **모델 추론, 학습, 가중치 다운로드, 설치는 하지 않았습니다.** 표 원문 대조용 arXiv HTML과 ReaL 라벨 파일만 받아 읽었습니다. 논문은 arXiv 비독점 배포 라이선스라 논문 그림은 넣지 않았고 직접 다시 그린 차트만 넣었습니다. 원문 PDF와 공식 코드도 넣지 않았습니다(arxiv.org/abs/2508.10104).

## 검증 결과 (요약)

- ADE20k 향상 6.4점(DINOv2 g 대비) 중 5.4점이 Gram 단계에서 옵니다. Gram 없는 7B 기준선은 50.3으로 DINOv2 g(49.5)와 0.8점 차이입니다(그림 9b, 표 3; 평가 설정이 같다는 가정).
- 식 2(Frobenius 제곱 합)와 코드(`MSELoss`, 평균)는 P² = 65,536배 다릅니다. 그림 7c의 척도와 `w_Gram = 2`는 평균 척도를 전제합니다. 직교 불변성과 기울기 식은 성립합니다.
- 본문 서술 31개 중 3개가 표와 어긋나고, 표 9와 표 23, 표 15, 표 22에 복사 오류로 보이는 불일치가 있습니다.
- 증류 ViT-L은 ADE20k, IN-ReAL에서 7B 교사에 근접하지만 ObjectNet, IN-R, NYU에서는 격차가 있고 Oxford-H, SPair에서는 앞섭니다.
- 모든 결과가 단일 실행이고 구간이 없으며 비교 대상 대부분이 1.1B입니다. 비용 산술(매개변수 6716.1M, 토큰 3.703M, 탄소 18.2 t)은 맞습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 코드·라이선스 표 |
| `analysis/03_analysis.md` | 산술 검산, Gram 식 검산, 표 재계산, 통계 |
| `analysis/04_code_verification.md` | 코드 대조 D1-D11, 주장 검증 C1-C8 |
| `analysis/dinov3_checks.py`, `dinov3_checks_results.json` | 재계산 스크립트와 결과 |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 직접 그린 그래프 세 장 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 analysis/dinov3_checks.py && python3 analysis/plot_figs.py
```

검산은 CPU에서 1초 안팎이고 메모리는 약 15 MB입니다(numpy, matplotlib 필요).

## 출처와 라이선스

논문 수치와 표는 arXiv:2508.10104 v1에서 옮겼습니다. 이미지넷 계열 데이터셋의 표본 수는 논문에 없어 공개 표준 크기를 가정했습니다. 공식 코드는 Meta의 DINOv3 License(OSI 승인 아님) 아래 있고 이 폴더에는 코드를 복사하지 않았습니다.
