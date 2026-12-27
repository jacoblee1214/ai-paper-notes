# VGGT: Visual Geometry Grounded Transformer (arXiv:2503.11651, CVPR 2025 구두·최우수 논문상) 분석 노트

*VGGT* (arXiv v1, 2025-03-14)를 표 재계산, 장면·영상 수 기반 표본 오차 민감도, 파라미터·계산량 근사식, 공개 코드 정적 대조로 분석한 자료입니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC BY가 아님. 논문은 arXiv:2503.11651에서 받을 수 있습니다). 그래프는 모두 우리가 그린 것입니다.

## 구현 가능성 (요약)

- **모델 추론, 체크포인트·데이터셋 다운로드, 공식 코드 실행은 이 분석에서 하지 않았습니다.** 표 재계산과 근사식은 수 초에 돕니다.
- **논문의 사전학습은 공개 자료로 재현되지 않습니다.** 64 A100 x 9일이고 공개 학습 코드는 Co3D와 Virtual KITTI만 지원하며 기본 설정은 미세조정입니다 (`analysis/04`).
- **평가 장면 수는 논문에 없어 외부 지식(미확인)과 민감도 격자를 썼고, 표본 오차는 짝지음 차이의 표준편차를 가정한 근사입니다.**

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용, 논문 그림 없음) |
| `analysis/01_paper_analysis.md` | 문제, 구조, 학습, 실험표 요약, 한계 |
| `analysis/02_prior_work.md` | 계보, 후속 문헌, GitHub·자료 표 |
| `analysis/03_analysis.md` | 파라미터·계산량 근사식, 표 재계산, 표본 오차, 척도 질문 |
| `analysis/04_code_verification.md` | 논문 대 공개 코드 대조, 라이선스, 학회 확인, 주장 검증 |
| `analysis/verify_tables.py` | 표 재계산과 표본 오차 민감도 (표준 라이브러리만) |
| `analysis/arch_cost.py` | 파라미터, MAC, 메모리 근사식 (numpy) |
| `analysis/plot_figures.py` | 그래프 다섯 장 생성 (matplotlib) |
| `report/figures/` | 그래프 다섯 장 |

## 재실행

```bash
pip install matplotlib numpy
cd analysis && python3 verify_tables.py && python3 arch_cost.py && python3 plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 비독점 배포 라이선스로 올라 있고 CC BY가 아니라서 논문 그림과 원문 PDF를 넣지 않았습니다.
- 공식 코드 `github.com/facebookresearch/vggt`(VGGT License, 커밋 a288dd0f14786c93483e45524328726ab7b1b4ce)는 읽기만 했고 이 폴더에 코드를 넣지 않았으며 실행하거나 설치하지 않았습니다. 원 체크포인트는 CC BY-NC 4.0, 상업 사용은 별도 체크포인트입니다 (`analysis/04`).
- 가중치와 데이터셋은 받지 않았습니다.
