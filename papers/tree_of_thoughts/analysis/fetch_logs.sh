#!/bin/bash
# 저자 공개 실행 로그(문항별 결과)를 data/logs/ 에 받는다. 합계 약 14 MB, 파일당 50 MB 미만.
# 공식 저장소 커밋 8050e67 (MIT). 캐시 파일(env_*_cache.json, 8 MB)은 받지 않는다.
set -e
cd "$(dirname "$0")/.."
B=https://raw.githubusercontent.com/princeton-nlp/tree-of-thought-llm/8050e67d0e3a0fddc424d7fa5801538722a4c4cc
mkdir -p data/logs/game24 data/logs/text data/logs/crosswords
for f in game24/gpt-4_0.7_naive_cot_sample_100_start900_end1000 game24/gpt-4_0.7_naive_standard_sample_100_start900_end1000 game24/gpt-4_0.7_propose1_value3_greedy5_start900_end1000 \
  text/gpt-4_1.0_generate_sample_select_greedy_sample5_start0_end100 text/gpt-4_1.0_naive_cot_sample_10_start0_end100 text/gpt-4_1.0_naive_standard_sample_10_start0_end100 \
  crosswords/gpt-4_0.7_naive_cot_sample_10_start0_end20 crosswords/gpt-4_0.7_naive_standard_sample_10_start0_end20 crosswords/infoss_dfs_prune crosswords/infoss_dfs_no_prune; do
  curl -sL -o data/logs/$f.json $B/logs/$f.json
done
curl -sL -o data/24.csv $B/src/tot/data/24/24.csv
