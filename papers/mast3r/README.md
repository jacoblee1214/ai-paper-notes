# Grounding Image Matching in 3D with MASt3R (arXiv:2406.09756, ECCV 2024 구두) 분석 노트

*MASt3R* (arXiv v1, 2024-06-14)를 InfoNCE 식과 공개 코드의 대조, 빠른 상호 최근접 매칭의 계산량 산술과 정리 확인, 표 재계산, Map-free 표 2의 비교 조건과 표 4의 표본 수 점검, 공개 코드 정적 대조로 분석한 자료입니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC BY가 아님. 논문은 arXiv:2406.09756에서 받을 수 있습니다). 그래프는 모두 우리가 그린 것입니다.

## 구현 가능성 (요약)

- **모델 추론, 체크포인트·데이터셋 다운로드, 공식 코드 실행은 이 분석에서 하지 않았습니다.** 검산과 표 재계산은 수 초에 돕니다.
- **논문 표의 대부분은 공개 코드로 독립 재현되지 않습니다.** 공개 코드에 Map-free, DTU, CO3D, RealEstate 평가 코드가 없고, 공개 학습 명령이 논문 서술과 여러 곳 다릅니다 (`analysis/04`).
- **평가 질의·장면별 값이 논문에 없어 표본 오차는 닫힌 식의 조건으로만 판정했습니다.**

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 방법(식 1–17), 학습, 실험표 요약, 한계 |
| `analysis/02_prior_work.md` | 구성 요소별 출처, 후속 계보, 다른 분석과의 관계 |
| `analysis/03_analysis.md` | 식 검산, 빠른 매칭 산술, 정리 확인, 표 재계산, 표본과 짝 검정 조건 |
| `analysis/04_code_verification.md` | 논문 대 공개 코드 대조, 라이선스, 학회 확인, 주장 검증 |
| `analysis/mast3r_checks.py` | 표 재계산, 표본·McNemar 조건, 산술, 정리 확인, InfoNCE 대조 (numpy) |
| `analysis/plot_figures.py` | 그래프 세 장 생성 (matplotlib) |
| `report/figures/` | 그래프 세 장 |

## 재실행

```bash
pip install matplotlib numpy
cd analysis && python3 mast3r_checks.py && python3 plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 비독점 배포 라이선스로 올라 있고 CC BY가 아니라서 논문 그림과 원문 PDF를 넣지 않았습니다.
- 공식 코드 `github.com/naver/mast3r`(CC BY-NC-SA 4.0, 커밋 f5209afc300cec36239a7ac992263f36847bbba0)는 읽기만 했고 이 폴더에 코드를 넣지 않았으며 실행하거나 설치하지 않았습니다. 체크포인트 학습 데이터 일부에는 비상업 조건이 있고 Map-free 데이터 라이선스는 매우 제한적이라고 README가 적습니다.
- 가중치와 데이터셋은 받지 않았습니다.
