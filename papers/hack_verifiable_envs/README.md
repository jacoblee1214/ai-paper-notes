# Hack-Verifiable Environments (arXiv:2605.20744, NeurIPS 2026 E&D 포스터) 분석 노트

*Hack-Verifiable Environments: Towards Evaluating Reward Hacking at Scale* (arXiv v1, 2026-05-20)를 표 재계산과 통계 검정, 그림 값 복원, 공식 코드 정적 대조로 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다 (arXiv:2605.20744에서 받을 수 있습니다). 논문 그림은 차트 다섯 장(그림 3, 4, 5, 9, 11)만 넣었고 출처를 적었습니다.

## 구현 가능성 (요약)

- **논문 수치 재현은 하지 않았습니다.** 에이전트 실행(모델 API)이 필요하고, 저자는 trajectory와 결과 파일을 공개하지 않았습니다.
- **표 2와 그림 값의 재계산, 구간·검정은 약 40초에 재현됩니다** (numpy, scipy, statsmodels).
- **공식 코드는 실행하지 않았습니다.** 저장소를 정적으로만 읽었습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용, 논문 차트 다섯 장 포함) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 주장과 근거, 논문이 적지 않은 것 |
| `analysis/02_prior_work.md` | 계보, 사후 판정·모순 테스트·통계 상한·로그 규칙과의 설계 비교, 자료 표 |
| `analysis/03_analysis.md` | 표 2의 산술과 표본 수 복원, 구간과 쌍별 검정, 순위·파레토 불확실성, 프롬프트·난이도·노출·지속 문맥, 규모 산술, 검출력 |
| `analysis/04_code_verification.md` | 공식 코드 대조(D1–D8), 주장 판정 C1–C8 |
| `analysis/recompute.py`, `recompute_results.json` | 재계산과 검정 (numpy, scipy, statsmodels, 약 40초) |
| `analysis/digitize_figures.py`, `fig4_digitized.json` | 그림 4·9의 값을 PDF 픽셀에서 읽기 (pymupdf) |
| `analysis/plot_figures.py` | 그래프 세 장 생성 (matplotlib) |
| `report/crop_figures.py` | 논문 차트 다섯 장을 PDF에서 자르기 (pymupdf) |
| `report/figures/` | 그래프 세 장 (우리가 그림)과 논문 차트 다섯 장 (© 저자, CC BY 4.0) |

## 재실행

```bash
pip install numpy scipy statsmodels matplotlib pymupdf pillow
mkdir -p paper
curl -sL -o paper/paper.pdf https://arxiv.org/pdf/2605.20744v1
python3 analysis/digitize_figures.py
python3 analysis/recompute.py
python3 analysis/plot_figures.py
python3 report/crop_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 공개되어 있습니다 (arXiv abs 페이지 확인). 원문 PDF에 저작권 표시는 찾지 못했습니다.
- 논문 차트 다섯 장은 저작자 표기와 함께 실었습니다 ("© 저자, CC BY 4.0, 출처 arXiv:2605.20744 (v1)").
- 공식 코드는 `github.com/MajoRoth/hack-verifiable-environments`(MIT)입니다. 이 저장소에는 코드를 넣지 않았고 실행하거나 설치하지 않았습니다.
