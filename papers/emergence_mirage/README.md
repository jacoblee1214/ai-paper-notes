# Are Emergent Abilities of LLMs a Mirage? (arXiv:2304.15004, NeurIPS 2023 구두) 분석 노트

Schaeffer, Miranda, Koyejo의 논문(arXiv v2, 2023-05-22)을 닫힌 식 검산, PDF 벡터 그림 3·8의 점 판독, BIG-bench 공개 점수 4,920개로 분석한 자료입니다. 논문 원문 PDF와 그림은 넣지 않았습니다(논문 라이선스 CC BY-NC-ND 4.0, arXiv:2304.15004에서 받을 수 있습니다). 모델 추론, 학습, 몬테카를로, API 호출은 하지 않았습니다. 저자 코드는 찾지 못했습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트(게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법(식 번호), 실험, 주장 P1–P10, 한계 |
| `analysis/02_prior_work.md` | 계보, 후속·반론(초록 수준), 자료 표 |
| `analysis/03_analysis.md` | 검증 V1–V17: 닫힌 식, 그림 점 재계산, BIG-Bench 메타 분석 |
| `analysis/04_claim_verification.md` | 주장 판정, 내부 일관성 E1–E7, 후속 C1–C4, 학회 확인 |
| `analysis/closed_forms.py` | 수식 모형, 해상도, 편집 거리 전수 열거, 베타 이항(난수 없음, 수 초) |
| `analysis/extract_fig_points.py`, `fig_points.json` | PDF 벡터 그림 3에서 곡선 점을 읽는 스크립트와 결과 |
| `analysis/fig_checks.py` | 읽은 점으로 예측 3과 창발 점수 재계산, 그림 8 판독 |
| `analysis/fetch_scores.py` | BIG-bench 점수 파일 4,920개(약 70 MB) 받기 |
| `analysis/bigbench_meta.py` | 그림 5C·6 재계산, 기저율, 창발 점수 분포 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 세 장(우리가 그림) |

## 재실행

```bash
pip install numpy scipy matplotlib pymupdf
curl -L -o paper.pdf https://arxiv.org/pdf/2304.15004v2    # 쪽 5, 8의 벡터 그림이 필요
mkdir -p data
curl -L https://www.jasonwei.net/blog/emergence -o data/wei_137_blog.html
python3 analysis/fetch_scores.py          # data/bigbench_scores/ (약 70 MB)
python3 analysis/extract_fig_points.py paper.pdf analysis/fig_points.json
python3 analysis/closed_forms.py
python3 analysis/fig_checks.py paper.pdf
python3 analysis/bigbench_meta.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문: CC BY-NC-ND 4.0(arXiv 확인). 논문 그림은 넣지 않았습니다.
- BIG-bench(github.com/google/BIG-bench)는 Apache-2.0입니다. 점수 파일은 이 저장소에 넣지 않고 받는 스크립트만 둡니다.
- Wei의 목록은 블로그 한 쪽에서 과제 이름만 읽었고 저장소에 넣지 않았습니다.
