# Grounding DINO (arXiv:2303.05499, ECCV 2024 포스터) 분석 노트

*Grounding DINO* (arXiv v5, 2024-07-19)를 제로샷 표의 비교 조건(사전학습 데이터), ODinW 35개 데이터셋의 짝 비교 재계산, LVIS 표의 일관성 점검, 언어-영상 융합 단계(특징 강화기, 언어 유도 질의 선택, 교차 모달 디코더)의 파라미터·계산량 산술, 무작위 텐서 토이 확인, 공개 코드 정적 대조로 분석한 자료입니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC BY가 아님. 논문은 arXiv:2303.05499에서 받을 수 있습니다). 그래프는 모두 우리가 그린 것입니다. 이름이 비슷한 자기 증류 DINO, DINOv2와는 다른 계열입니다.

## 구현 가능성 (요약)

- **모델 추론, 체크포인트·데이터셋 다운로드, 공식 코드 실행은 이 분석에서 하지 않았습니다.** 재계산, 산술, 토이는 수 초에 돕니다.
- **공개 코드는 추론 전용입니다.** 학습 코드와 LVIS, ODinW, RefCOCO 평가 코드가 없어 논문 표의 대부분은 공식 저장소로 독립 재현되지 않습니다 (`analysis/04`). 학습 재현은 MMDetection의 재구현을 써야 합니다.
- **표본 수와 시드가 논문에 없어 차이는 닫힌 식과 정확 검정의 조건으로만 판정했습니다.**

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 판 차이, 문제, 방법, 학습 설정, 실험표 요약, 한계 |
| `analysis/02_prior_work.md` | 이름이 비슷한 계열 구분, 구성 요소별 출처, 후속, 다른 분석과의 관계 |
| `analysis/03_analysis.md` | 비교 조건, ODinW 재계산과 짝 비교, 표 일관성, 융합 단계 산술, 토이 확인 |
| `analysis/04_code_verification.md` | 논문 대 공개 코드 대조, 라이선스, 학회 확인, 주장 검증 |
| `analysis/extract_tables.py`, `odinw_tables.json` | 부록 표 12–14, 18을 논문 텍스트에서 읽는 스크립트와 결과(논문 텍스트는 넣지 않음) |
| `analysis/grounding_dino_checks.py` | 표 재계산, 짝 비교, LVIS 일관성, 파라미터·MAC 산술 (numpy) |
| `analysis/odinw_stats.py`, `prompt_tokens.py`, `dino_baseline_bound.py` | ODinW 데이터셋별 표본 수, 프롬프트 토큰 수, DINO 기준선 대응 민감도(입력 파일은 저장소에 없고 각 스크립트 머리말에 출처가 있음) |
| `analysis/toy_fusion_checks.py` | 부분 문장 마스크, 질의 선택, 양방향 교차어텐션 토이 (torch, 무작위 텐서) |
| `analysis/plot_figures.py` | 그래프 세 장 생성 (matplotlib) |
| `report/figures/` | 그래프 세 장 |

## 재실행

```bash
pip install matplotlib numpy torch
cd analysis && python3 grounding_dino_checks.py && python3 toy_fusion_checks.py && python3 plot_figures.py
# extract_tables.py는 paper/paper.txt가 있을 때만 쓴다 (curl -L https://arxiv.org/pdf/2303.05499v5 -o paper/paper.pdf; pdftotext -layout paper/paper.pdf paper/paper.txt)
```

## 출처와 라이선스

- 논문은 arXiv에 비독점 배포 라이선스로 올라 있고 CC BY가 아니라서 논문 그림과 원문 PDF를 넣지 않았습니다.
- 공식 코드 `github.com/IDEA-Research/GroundingDINO`(Apache-2.0, 커밋 856dde20aee659246248e20734ef9ba5214f5e44)는 읽기만 했고 이 폴더에 코드를 넣지 않았으며 실행하거나 설치하지 않았습니다.
- 가중치와 데이터셋은 받지 않았습니다.
