# Deduplicating Training Data Makes Language Models Better (arXiv:2107.06499) 분석 노트

Lee et al.(ACL 2022)의 두 중복 제거 도구를 구현 모드로 분석한 노트입니다. 접미사 배열+LCP의 ExactSubstr와 MinHash 5-gram(해시 9,000개, 20개씩 450 밴드 LSH)·편집 유사도 검증의 NearDup을 순수 파이썬(numpy)으로 짜서 150만 토큰 합성 말뭉치에 심은 중복의 회수율을 확인하고(pytest 25개), 논문의 표와 그림(PDF의 벡터 막대)을 다시 계산하고, 저자가 공개한 Wiki-40B 군집 CSV로 그림 8을 재계산하고, 공식 코드(`google-research/deduplicate-text-datasets`, Apache-2.0)를 정적으로 읽어 논문과 대조했습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC가 아니라서). 공식 코드는 넣지 않았고 빌드도 실행도 하지 않았습니다. 모델 학습·추론과 데이터셋 다운로드는 하지 않았습니다.

## 결과 요약

- ExactSubstr는 독립 롤링 해시 구현과 150만 토큰에서 한 위치도 다르지 않고, 길이 50 이상 문구만 지워집니다(길이 49의 절반은 이웃 토큰이 같아 지워짐). 흩어진 치환 복사본은 p = 0.04에서 31%만 잡습니다.
- NearDup의 후보 확률 1 - (1 - s^20)^450은 임계 근사 0.7368, Jaccard 0.8에서 누락 0.54%. Jaccard >= 0.8이면 편집 유사도는 0.92 이상이라 편집 유사도 검사는 구속력이 없습니다. 합성 쌍 104개의 후보 수는 관측 67 대 예측 68.9 +- 2.1.
- 논문 표 1·8의 NearDup 예시 8쌍은 5-gram Jaccard 0.29-0.59로 서술된 설정의 후보가 될 확률이 1e-9-1e-2입니다(NearDup 구현은 비공개).
- 표 13의 ExactSubstr 예시 수(C4, RealNews)와 LM1B 토큰 수가 부록 C·표 3과 맞지 않습니다. 암기 감소 "약 10배"는 에폭 1에서만 성립(NearDup 에폭 2는 5.95배). 퍼플렉시티 개선은 Wiki-40B의 ExactSubstr만 기본 모델 시드 폭을 넘습니다.
- 공식 코드(v1.0.0)는 논문 시점 코드가 아니고 NearDup이 없으며 반복 서열을 첫 복사본까지 모두 지우고 길이를 바이트로 받습니다(D1-D8).

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보, 검증 V1-V10과 공식 코드 대조 D1-D8, 이후 문헌 C1-C9 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 25개 |
| `analysis/run_checks.py`, `results.json` | 모든 재계산과 합성 말뭉치 실험 |
| `analysis/extract_fig_bars.py`, `fig_bars.json` | 그림 2·3·7의 막대를 PDF에서 읽는 스크립트와 결과 |
| `analysis/plot_figures.py`, `figures/` | 그래프 세 장(직접 그림) |

## 재실행

논문 PDF는 `curl -L -o paper/paper.pdf https://arxiv.org/pdf/2107.06499`로 받습니다(`paper/` 폴더를 만들고). Wiki-40B 군집 CSV는 `curl -L -O https://storage.googleapis.com/gresearch/data_deduplication/wiki40b.tar.gz`를 `data/wiki40b_dl/`에 풀어 둡니다(없으면 그 절은 건너뜀). `analysis/`가 PDF 경로를 `../paper/paper.pdf`로 찾습니다.

```bash
pip install numpy scipy matplotlib pymupdf pytest
python analysis/extract_fig_bars.py
python analysis/run_checks.py     # 약 50초, 메모리 피크 약 620 MB
python analysis/plot_figures.py
python -m pytest analysis -q      # 25개
```
