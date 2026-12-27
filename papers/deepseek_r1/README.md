# DeepSeek-R1 (arXiv:2501.12948, Nature 645) 분석 노트

*DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning* (arXiv v2, 2026-01-04 기준)를 인쇄된 표·그림의 값, 벤치마크 문항 수, PDF 벡터 그림의 점 판독으로 검증한 자료입니다. 논문 원문 PDF는 넣지 않았습니다 (arXiv:2501.12948에서 받을 수 있습니다). 논문 그림은 arXiv 라이선스가 CC BY가 아니어서 넣지 않았고, 그래프 세 장은 우리가 점을 읽어 다시 그린 것입니다.

## 구현 가능성 (요약)

- **학습, 모델 추론, 가중치 다운로드는 하지 않았습니다.** 학습 코드, 평가 결과 파일, RL 데이터가 공개되지 않았습니다(공개: 가중치와 README).
- **GRPO 식 검산, 표 산술, 벤치마크 통계, 그림 점 판독은 수 초에 재현됩니다** (numpy, scipy, pymupdf).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용, 우리가 그린 그래프 세 장 포함) |
| `analysis/01_paper_analysis.md` | 방법(식 1-13), 평가 설정, 주장과 근거 위치, 판(v1, Nature, v2) 차이 |
| `analysis/02_prior_work.md` | 계보, 구성 요소별 출처, 공개 자료 표 |
| `analysis/03_analysis.md` | GRPO 식 검산, R1-Zero 곡선 판독, 벤치마크 통계, 증류 대 RL, 실패 시도 절 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C16과 판정 |
| `analysis/grpo_check.py` | 이점 표, 신호 없는 그룹 확률, KL 추정기, GAE, 클립, 부록 산술 |
| `analysis/benchmark_stats.py` | AIME 군집 구간, 최소 검출 차이, McNemar, cons@64 격자, 표 간 일치 |
| `analysis/digitize_figures.py`, `analysis/plot_figures.py` | 그림 1, 9의 벡터 점 판독과 그래프 세 장 |
| `report/figures/` | 우리가 그린 그래프 세 장 |

## 재실행

```bash
pip install numpy scipy matplotlib pymupdf
mkdir -p paper
curl -sL -o paper/paper.pdf https://arxiv.org/pdf/2501.12948v2
python3 -I analysis/grpo_check.py
python3 -I analysis/benchmark_stats.py
python3 -I analysis/digitize_figures.py
python3 -I analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv의 non-exclusive 배포 라이선스로 공개되어 있고, Nature 판(Nature 645, 633-638, DOI 10.1038/s41586-025-09422-z)은 CC BY 4.0입니다. 이 노트는 arXiv v2 기준이며 논문 그림은 싣지 않았습니다.
- 저장소 `github.com/deepseek-ai/DeepSeek-R1`(MIT)은 README와 v1 PDF뿐이고 코드는 없습니다. 가중치는 받지 않았습니다.
