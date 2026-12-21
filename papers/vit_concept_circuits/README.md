# "World Knowledge" in the Weights: Reading Concept Circuits of Vision Transformers (arXiv:2609.09055, ECCV 2026 구두) 분석 노트

Chen, Li, Peng의 논문(arXiv v1, 2026-09-08)이 교차층 트랜스코더(CLT)로 ViT의 전역·인스턴스 개념 회로를 읽는다는 주장을 검증한 자료입니다. 표 1(무작위 절제 대조), 표 2(Waterbirds, Wilson 구간과 비짝 z)를 다시 계산하고, 식 (2)–(3)의 의미, CLT 크기와 노트북 메모리를 산술로 검산하고, 공식 코드(`deep-real/VisionCLT`, 커밋 `b0806cd`)를 정적으로 읽어 논문과 대조했습니다(차이 D1–D8, 주장 C1–C7). **모델 실행, 학습, 합성 몬테카를로, 가중치·데이터 다운로드, API 호출은 하지 않았습니다.** 논문 PDF와 그림은 넣지 않았습니다(arxiv.org/abs/2609.09055에서 받을 수 있습니다).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법(식 번호), 실험(표·그림 번호), 주장 지도 |
| `analysis/02_prior_work.md` | 계보, 새로운 것과 아닌 것, 자료 표 |
| `analysis/03_analysis.md` | 표 1·2 재계산, 식 검산, 크기, 무작위 초기화 관점 |
| `analysis/04_code_verification.md` | 논문 대 코드 D1–D8, 주장 검증 C1–C7 |
| `analysis/recompute.py`, `recompute_results.json` | 결정적 검산(numpy, scipy, 수 초) |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 두 장 |

## 재실행

```bash
pip install numpy scipy matplotlib
python3 -I analysis/recompute.py
python3 -I analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv 비독점 배포 라이선스(arxiv.org/licenses/nonexclusive-distrib/1.0/)라 논문 그림을 넣지 않았습니다.
- 공식 코드 저장소에는 루트 LICENSE 파일이 없고(포함된 SAELens, circuit-tracer는 각각 MIT), 이 저장소에는 코드를 넣지 않았습니다.
