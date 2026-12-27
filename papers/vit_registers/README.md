# Vision Transformers Need Registers (arXiv:2309.16588, ICLR 2024 구두) 분석 노트

*Vision Transformers Need Registers* (arXiv v2, 2024-04-12)를 고노름 토큰 주장의 근거 점검, 표 2·3의 표본 오차 검정, FLOPs 재계산, 공개 코드 정적 대조로 분석한 자료입니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC BY가 아님. 논문은 arXiv:2309.16588에서 받을 수 있습니다). 그래프는 모두 우리가 그린 것입니다.

## 구현 가능성 (요약)

- **논문의 학습 재현은 이 분석에서 하지 않았습니다.** 세 학습법(ViT-L ImageNet-22k 등)이 GPU를 요구하고 register 학습 설정이 공개되지 않았습니다.
- **공식 저장소 `facebookresearch/dinov2`에는 register 구현과 모델은 있으나 고노름 분석·탐침·LOST 코드는 없습니다.** 공개 non-reg 모델은 antialias 없는 보간이라 공개 쌍 비교에는 두 요인이 섞입니다 (`analysis/04`).
- **재계산은 모두 CPU로 수 초입니다.**

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용, 논문 그림 없음) |
| `analysis/01_paper_analysis.md` | 문제, 관찰, 방법, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 후속 문헌, sink와의 연결, GitHub·자료 표 |
| `analysis/03_analysis.md` | 노름 주장, 표 1·2·3 통계, 그림 8 값, FLOPs 재계산 |
| `analysis/04_code_verification.md` | 논문 대 공개 코드 대조, 주장 검증 |
| `analysis/table_check.py` | 표 재계산, 이항 표본 오차, FLOPs (표준 라이브러리만) |
| `analysis/plot_figures.py` | 그래프 세 장 생성 (matplotlib) |
| `report/figures/` | 그래프 세 장 |

## 재실행

```bash
pip install matplotlib
cd analysis && python3 table_check.py && python3 plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 비독점 배포 라이선스로 올라 있고 CC BY가 아니라서 논문 그림과 원문 PDF를 넣지 않았습니다.
- 공식 코드 `github.com/facebookresearch/dinov2` (Apache-2.0, 커밋 7764ea0f)는 읽기만 했고 이 폴더에 코드를 넣지 않았으며 실행하거나 설치하지 않았습니다.
- 가중치와 데이터셋은 받지 않았습니다.
