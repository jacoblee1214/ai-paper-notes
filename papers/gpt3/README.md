# GPT-3 (arXiv:2005.14165, NeurIPS 2020 Outstanding Paper) 분석 노트

Brown et al.의 *Language Models are Few-Shot Learners*(arXiv v4)를 구현 모드로 분석한 자료입니다. 논문의 표 2.1·2.2·C.1·D.1·H.1을 PDF에서 읽어 파라미터 수·학습 계산량·데이터 혼합 산술을 다시 계산하고, 그림 3.1(래스터)에서 점을 읽어 멱법칙을 다시 적합하고, 문항 수 표본 오차로 zero/one/few-shot 차이와 오염 분석을 검정했습니다. 최소 구현은 numpy·scipy와 torch(meta 장치로 파라미터 개수만 셈)이고 pytest 14개가 있습니다. 모델 추론·학습, API 호출, 데이터셋·가중치 다운로드는 하지 않았습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 비독점 배포 라이선스라 CC가 아님). 공식 코드는 없습니다(`openai/gpt-3`는 샘플·모델 카드뿐).

## 결과 요약

- 파라미터 수(12 L d² + 임베딩, torch meta 모듈 개수와 일치)가 표 D.1과 7개 모델에서 0.4% 안, 6ND가 17개 행에서 0.3% 안으로 재현됩니다(175B 3.14e23 flop = 3,638 PF-days). 표 2.1의 13B d_model 5140은 5120이어야 맞고, XL 헤드 24 x 128 ≠ 2048이며, 표 2.2는 가중치 합 101%에 WebText2 에폭이 3.47이어야 합니다(보고 2.9).
- 그림 3.1의 하한 곡선을 읽어 다시 적합하면 L = 2.61 C^-0.0478(b의 블록 부트스트랩 95% 구간 [0.0454, 0.0488])로 논문의 2.57, 0.048을 재현하고, 175B 곡선의 끝은 점선보다 3.6% 위입니다.
- 175B에서 39개 과제 중 few > zero가 유의한 것 27개, 표본 오차 안 11개, few > one은 24개만 유의합니다. SuperGLUE zero-shot 평균에 WiC 0.00이 모든 크기에 들어 있어 보정하면 few-zero 격차가 15.0 → 8.7입니다.
- 표 H.1에 MultiRC zero = one(16개 값), Small에서 one = few가 51행 중 27개 같은 이상 징후가 있고, 같은 문항에서 예시 시드만 다른 두 실행이 35개 중 16개에서 다릅니다(WiC 3.9점).
- 오염 분석은 표 내부 산술은 맞지만 SE를 붙이면 29개 중 6개가 |z| > 1.96이고, 자연 과제 10개는 점수 부풀림 95% 상한이 2점을 넘어 "영향이 작다"가 아니라 "이 표본으로는 못 본다"입니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보, 검증 V1–V9, 이후 문헌(초록 수준) C1–C8 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 최소 구현과 pytest 14개 |
| `analysis/extract_tables.py` | 논문 텍스트에서 표 H.1·C.1·D.1을 읽음 |
| `analysis/extract_fig31.py`, `fig31_points.json` | 그림 3.1 래스터에서 하한 곡선을 읽는 스크립트와 결과 |
| `analysis/run_checks.py`, `results.json` | 모든 재계산과 결과 |
| `analysis/plot_figures.py`, `figures/` | 그래프 세 장 |

## 재실행

원문 PDF는 이 폴더에 없으므로 받아서 텍스트로 바꿉니다. 스크립트는 `paper/`, `data/`를 이 폴더 루트 기준으로 찾습니다.

```bash
pip install numpy scipy matplotlib pymupdf pillow torch pytest   # CPU, 수 초
mkdir -p paper data .scratch
curl -L -o paper/paper.pdf https://arxiv.org/pdf/2005.14165v4
pdftotext -layout paper/paper.pdf paper/paper.txt
export OMP_NUM_THREADS=1
python3 analysis/extract_tables.py paper/paper.txt data/tables.json
python3 analysis/extract_fig31.py paper/paper.pdf analysis/fig31_points.json .scratch/fig31.png
python3 analysis/run_checks.py data/tables.json analysis/fig31_points.json analysis/results.json
python3 analysis/plot_figures.py analysis/results.json analysis/fig31_points.json figures
python3 -m pytest analysis -q
```

## 출처와 라이선스

- 논문: arXiv 2005.14165v4, arXiv 비독점 배포 라이선스(CC 아님). 그래프는 모두 우리가 그렸습니다.
- 표의 숫자는 논문에서 읽은 사실이고 이 폴더의 결과 파일에는 우리가 다시 계산한 값과 그림에서 읽은 점만 있습니다.
