# Depth Anything V2 (arXiv:2406.09414, NeurIPS 2024 포스터) 분석 노트

*Depth Anything V2* (arXiv v2, 2024-10-20)를 파이프라인 규모 산술, 표 2의 V1 대비 비교, 벤치마크 DA-2K의 표본 오차(Wilson, 군집 효과, 쌍 선별 편향 상한), 파라미터·FLOPs 재계산, 공식 코드 정적 대조로 분석한 자료입니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC BY가 아님. 논문은 arXiv:2406.09414에서 받을 수 있습니다). 그래프는 모두 우리가 그린 것입니다.

## 구현 가능성 (요약)

- **논문 파이프라인(교사 학습, 6,200만 장 의사 라벨, 학생 학습)은 재현하지 않았습니다.** 계산량 추정 약 10^20–10^21 FLOPs이고 공식 저장소에 학습 코드가 없습니다 (`analysis/04`).
- **모델 추론과 가중치 다운로드는 하지 않았습니다.** 표 2·3의 이미지별 재평가에는 모델 추론이 필요합니다.
- **재계산은 모두 CPU로 수 초입니다.**

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용, 논문 그림 없음) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 후속, GitHub·자료 표(라이선스) |
| `analysis/03_analysis.md` | 손실식 검산, 표 2, DA-2K, 데이터 산술, 파라미터·FLOPs |
| `analysis/04_code_verification.md` | 논문 대 공식 코드 대조(D1–D7), 주장 검증(C1–C9) |
| `analysis/table_check.py` | 재계산·검정 (numpy) |
| `analysis/fetch_da2k_annotations.py` | DA-2K.zip에서 주석 파일만 HTTP Range로 받음 (이미지 미수신) |
| `analysis/plot_figures.py` | 그래프 세 장 생성 (matplotlib) |

## 재실행

```bash
pip install numpy matplotlib
python3 analysis/fetch_da2k_annotations.py   # data/da2k_annotations.json (약 0.2 MB)
cd analysis && python3 table_check.py && python3 plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 비독점 배포 라이선스로 올라 있고 CC BY가 아니라서 논문 그림과 원문 PDF를 넣지 않았습니다.
- 공식 코드 `github.com/DepthAnything/Depth-Anything-V2` (Apache-2.0, 커밋 a561b849)는 읽기만 했고 이 폴더에 코드를 넣지 않았습니다. 가중치 라이선스는 크기별로 다릅니다(Small Apache-2.0, Base 이상 CC-BY-NC-4.0).
- DA-2K 주석은 `huggingface.co/datasets/depth-anything/DA-2K`(Apache-2.0)에서 받습니다. 이 폴더에는 넣지 않았습니다.
