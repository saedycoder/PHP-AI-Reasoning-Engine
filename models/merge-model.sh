#!/usr/bin/env bash
# 把 Gitee 上的分卷重新合并成完整的 Qwen2.5-0.5B Q2_K GGUF
set -e
cd "$(dirname "$0")/../release-parts"
cat qwen2.5-0.5b-q2_k.gguf.part* > ../models/qwen2.5-0.5b-q2_k.gguf
echo "merged -> models/qwen2.5-0.5b-q2_k.gguf"
echo "verifying parts..."
cd ../release-parts
sha256sum -c SHA256SUMS.txt
cd ../models
ls -lh qwen2.5-0.5b-q2_k.gguf
