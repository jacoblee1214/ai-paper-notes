# CAA (Steering Llama 2 via Contrastive Activation Addition, arXiv:2312.06681) 분석 노트

Rimsky, Gabrieli, Schulz, Tong, Hubinger, Turner, *Steering Llama 2 via Contrastive Activation Addition* (ACL 2024)을 구현 모드로 분석한 노트입니다. 식 (1)(대조 쌍 평균 차이 벡터)과 지시문 이후 모든 위치에 배수를 곱해 더하는 조향을 유도해 검산하고, 고정 시드 4층 4헤드 디코더(PyTorch float64, CPU, 학습·사전학습 가중치 없음)에서 구현해 pytest 63개로 결정적 성질을 확인했습니다. 저자 공개 요약 파일과 데이터셋 글자 통계로 논문 표를 다시 계산했습니다. 논문 원문 PDF와 논문 그림, 저자 코드, 데이터셋 문항은 넣지 않았습니다 (원문은 arXiv:2312.06681 또는 ACL Anthology 2024.acl-long.828, 저자 코드는 github.com/nrimsky/CAA).

## 검증 결과 (요약)

- 평균 차이 벡터는 쌍 순서·복제에 불변이고 역할을 바꾸면 정확히 부호만 바뀝니다(비트 단위). 배수 0이면 출력이 비트 단위로 같습니다.
- 더한 효과는 지시문 끝(포함) 이후 위치에서 정확히 base + m v이고, 앞 위치와 앞 층은 인과적으로 그대로입니다. 로짓에 대한 효과는 배수에 선형이 아니고 2차 항이 같은 부호로 더해집니다.
- 정답 글자가 A와 B에 균형이 아니면 벡터에 글자 성분이 c_A = 2P(정답 = A) − 1배로 섞입니다. 공개 자료에서 Survival Instinct만 불균형(정답=A 61.8%)이고 생성 쌍의 9.7%는 정답 글자가 C–H이며, 공식 점수 코드는 이를 0점으로 세어 객관식 점수 상한이 0.92입니다.
- 인쇄된 표 3·4·5·10·12는 공개 파일과 일치합니다(0.005 이내). "7개 행동 모두 일관된 조향"은 객관식 Sycophancy와 공개된 열린 응답 점수의 Refusal 등에서 ±1 배수로는 단조가 아닙니다.
- MMLU "유의하지 않음"은 범주 단위 부트스트랩으로 −1 배수 6개 행동에서 구간이 0을 제외합니다(−0.02에서 −0.06). 무작위 방향·글자 섞기 같은 통제가 논문에 없습니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 방법(식·절 번호), 실험, 한계, 판 사이 차이 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌, 이 저장소의 관련 분석, 공식 코드와 자료 표 |
| `analysis/03_analysis.md` | 식 유도 검산, 글자 혼입, 최소 구현과 테스트, 인쇄 수치 재계산 |
| `analysis/04_claim_verification.md` | 주장 검증 C1–C17, 공식 코드 대조 D1–D8 |
| `analysis/minimal_impl.py` | 최소 구현 (PyTorch) |
| `analysis/test_minimal_impl.py` | pytest 63개 (약 1초) |
| `analysis/recompute.py`, `recompute_results.json` | 표 대조, 단조성, 범주 부트스트랩, 글자 통계 (저자 저장소의 요약 파일과 데이터셋을 `repo/`, `data/`에 받았을 때만 실행) |

## 재실행

```bash
pip install torch pytest
cd analysis
python3 -m pytest test_minimal_impl.py -q    # 63 passed
```

`recompute.py`는 저자 저장소 `nrimsky/CAA`(커밋 5dabbbd)의 `analysis/*/*.txt`를 `repo/analysis/`에, 데이터셋 json을 `data/{generate,test}/`에 받아 두었을 때 `python3 analysis/recompute.py`로 실행합니다.

## 출처와 라이선스

- 논문: arXiv 2312.06681, CC BY 4.0(arXiv abs 페이지 확인). 분석한 ACL Anthology 판 PDF에 ACL 저작권 고지가 있어 이번 게시본에는 논문 그림을 넣지 않았습니다.
- 학회: ACL 2024 (aclanthology.org/2024.acl-long.828/).
