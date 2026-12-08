<?php

declare(strict_types=1);

namespace PhpLlm;

/**
 * Qwen2 model inference in pure PHP.
 *
 * Loads GGUF weights, dequantizes to float arrays, and runs the decoder
 * stack: embedding -> [RMSNorm -> GQA attention (RoPE + KV cache) -> residual
 * -> RMSNorm -> SwiGLU FFN -> residual] x layers -> final norm -> logits.
 */
final class QwenModel
{
    private GgufLoader $gguf;
    private BpeTokenizer $tokenizer;
    private array $config = [];
    private array $weights = [];
    private int $hidden;
    private int $layers;
    private int $nHeads;
    private int $nKvHeads;
    private int $headDim;
    private int $intermediate;
    private float $ropeTheta;
    private float $rmsEps;
    private int $vocabSize;

    public function __construct(string $ggufPath, string $tokenizerPath)
    {
        $this->gguf = new GgufLoader($ggufPath);
        $this->tokenizer = BpeTokenizer::fromFile($tokenizerPath);
        $this->config = [
            'layers' => $this->gguf->getMeta('qwen2.block_count'),
            'hidden' => $this->gguf->getMeta('qwen2.embedding_length'),
            'intermediate' => $this->gguf->getMeta('qwen2.feed_forward_length'),
            'heads' => $this->gguf->getMeta('qwen2.attention.head_count'),
            'kvHeads' => $this->gguf->getMeta('qwen2.attention.head_count_kv'),
            'ropeTheta' => $this->gguf->getMeta('qwen2.rope.freq_base', 1000000.0),
            'rmsEps' => $this->gguf->getMeta('qwen2.attention.layer_norm_rms_epsilon', 1e-6),
        ];
        $this->layers = (int) $this->config['layers'];
        $this->hidden = (int) $this->config['hidden'];
        $this->intermediate = (int) $this->config['intermediate'];
        $this->nHeads = (int) $this->config['heads'];
        $this->nKvHeads = (int) $this->config['kvHeads'];
        $this->headDim = intdiv($this->hidden, $this->nHeads);
        $this->ropeTheta = (float) $this->config['ropeTheta'];
        $this->rmsEps = (float) $this->config['rmsEps'];
        // This GGUF has no qwen2.vocab_size metadata; the embedding shape is authoritative.
        $this->vocabSize = (int) $this->gguf->getTensor('token_embd.weight')['dims'][1];
    }

    public function config(): array
    {
        return [
            'layers' => $this->layers, 'hidden' => $this->hidden,
            'heads' => $this->nHeads, 'kvHeads' => $this->nKvHeads,
            'headDim' => $this->headDim, 'intermediate' => $this->intermediate,
            'ropeTheta' => $this->ropeTheta, 'vocab' => $this->vocabSize,
        ];
    }

    /** Load a named tensor into a dequantized flat float array (no cache: memory bound). */
    private function tensor(string $name): array
    {
        $t = $this->gguf->getTensor($name);
        if ($t === null) {
            throw new \RuntimeException("Tensor not found: $name");
        }
        $elements = GgufLoader::tensorElements($t);
        $raw = $this->gguf->readTensorData($t);
        $vals = Dequantizer::dequantize($raw, $t['type'], $elements);
        unset($raw);
        return $vals;
    }

    /**
     * Extract a weight matrix. ggml stores 2D tensors with ne[0]=in_features
     * contiguous, i.e. flat[out*in + in] — equivalently a row-major [out, in]
     * matrix. matmul needs B(in, out), so we view flat as [out, in] and
     * transpose it.
     */
    private function matrix(string $name, int $outFeatures, int $inFeatures): Tensor
    {
        $flat = $this->tensor($name);
        $view = new Tensor($outFeatures, $inFeatures, array_slice($flat, 0, $inFeatures * $outFeatures));
        return $view->transpose();
    }

    private function vector(string $name, ?int $size = null): array
    {
        $flat = $this->tensor($name);
        return $size === null ? $flat : array_slice($flat, 0, $size);
    }

    /**
     * Run a single forward pass for the last token with a KV cache.
     * @param array<int, float> $tokenEmbedding 1×hidden
     * @param array<int, array> $kvCache [layer][k|v][head][token][dim]
     * @return array{logits: array, kvCache: array}
     */
    public function forward(int $tokenId, int $position, array $kvCache): array
    {
        $h = $this->hidden;

        // Embedding: read just this token's row (no full dequantization).
        $x = $this->embeddingRow($tokenId);

        for ($layer = 0; $layer < $this->layers; $layer++) {
            $prefix = "blk.$layer.";
            if (getenv('QWEN_DEBUG')) {
                $nanCount = count(array_filter($x, fn ($v) => is_nan($v) || is_infinite($v)));
                fwrite(STDERR, "layer $layer: nan=$nanCount x[0]=" . $x[0] . "\n");
            }

            // Pre-attention RMSNorm
            $normW = $this->vector($prefix . 'attn_norm.weight', $h);
            $xn = ModernLayers::rmsNorm(Tensor::fromRows([$x]), $normW, $this->rmsEps)->row(0);

            // QKV projections
            $qW = $this->matrix($prefix . 'attn_q.weight', $h, $h);
            $kW = $this->matrix($prefix . 'attn_k.weight', $this->nKvHeads * $this->headDim, $h);
            $vW = $this->matrix($prefix . 'attn_v.weight', $this->nKvHeads * $this->headDim, $h);
            $qb = $this->vector($prefix . 'attn_q.bias', $h);
            $kb = $this->vector($prefix . 'attn_k.bias', $this->nKvHeads * $this->headDim);
            $vb = $this->vector($prefix . 'attn_v.bias', $this->nKvHeads * $this->headDim);

            $xTensor = Tensor::fromRows([$xn]);
            $q = $xTensor->matmul($qW)->row(0);
            $k = $xTensor->matmul($kW)->row(0);
            $v = $xTensor->matmul($vW)->row(0);
            for ($i = 0; $i < $h; $i++) $q[$i] += $qb[$i];
            for ($i = 0; $i < count($k); $i++) { $k[$i] += $kb[$i]; $v[$i] += $vb[$i]; }

            // Apply RoPE per head
            $qHeads = [];
            for ($head = 0; $head < $this->nHeads; $head++) {
                $seg = array_slice($q, $head * $this->headDim, $this->headDim);
                $qHeads[$head] = ModernLayers::rope(Tensor::fromRows([$seg]), $position, $this->headDim, $this->ropeTheta)->row(0);
            }
            $kHeads = [];
            for ($head = 0; $head < $this->nKvHeads; $head++) {
                $seg = array_slice($k, $head * $this->headDim, $this->headDim);
                $kHeads[$head] = ModernLayers::rope(Tensor::fromRows([$seg]), $position, $this->headDim, $this->ropeTheta)->row(0);
            }

            // KV cache: append current token's K/V per head
            if (!isset($kvCache[$layer])) {
                $kvCache[$layer] = ['k' => [], 'v' => []];
            }
            foreach ($kHeads as $head => $kv) $kvCache[$layer]['k'][$head][] = $kv;
            for ($head = 0; $head < $this->nKvHeads; $head++) {
                $seg = array_slice($v, $head * $this->headDim, $this->headDim);
                $kvCache[$layer]['v'][$head][] = $seg;
            }

            // GQA attention: each Q head maps to a KV head group
            $attnOut = [];
            $groupSize = intdiv($this->nHeads, $this->nKvHeads);
            for ($head = 0; $head < $this->nHeads; $head++) {
                $kvHead = intdiv($head, $groupSize);
                $kSeq = Tensor::fromRows($kvCache[$layer]['k'][$kvHead]);
                $vSeq = Tensor::fromRows($kvCache[$layer]['v'][$kvHead]);
                $qHead = Tensor::fromRows([$qHeads[$head]]);
                $attnOut[$head] = ModernLayers::attentionHead($qHead, $kSeq, $vSeq, $this->headDim, true)->row(0);
            }
            $attnFlat = array_merge(...array_values($attnOut));

            // Output projection + residual
            $oW = $this->matrix($prefix . 'attn_output.weight', $h, $h);
            $attnProjected = Tensor::fromRows([$attnFlat])->matmul($oW)->row(0);
            for ($i = 0; $i < $h; $i++) $x[$i] += $attnProjected[$i];

            // Post-attention RMSNorm
            $ffnNormW = $this->vector($prefix . 'ffn_norm.weight', $h);
            $xn2 = ModernLayers::rmsNorm(Tensor::fromRows([$x]), $ffnNormW, $this->rmsEps)->row(0);

            // SwiGLU FFN
            $gW = $this->matrix($prefix . 'ffn_gate.weight', $this->intermediate, $h);
            $uW = $this->matrix($prefix . 'ffn_up.weight', $this->intermediate, $h);
            $dW = $this->matrix($prefix . 'ffn_down.weight', $h, $this->intermediate);
            $gate = Tensor::fromRows([$xn2])->matmul($gW);
            $up = Tensor::fromRows([$xn2])->matmul($uW);
            $ffnOut = ModernLayers::swiglu($gate, $up, $dW)->row(0);
            for ($i = 0; $i < $h; $i++) $x[$i] += $ffnOut[$i];
        }

        // Final norm + logits (output layer computed in chunks to bound memory)
        $finalNormW = $this->vector('output_norm.weight', $h);
        $x = ModernLayers::rmsNorm(Tensor::fromRows([$x]), $finalNormW, $this->rmsEps)->row(0);
        $logits = $this->outputLogitsChunked($x);

        return ['logits' => $logits, 'kvCache' => $kvCache];
    }

    /**
     * Read one embedding row. ggml stores token_embd as [hidden, vocab] with
     * hidden contiguous, so token v's embedding is the contiguous slice
     * data[v*hidden .. v*hidden+hidden-1]. Verified against the FP16 GGUF
     * (cosine 0.997); the old strided access scored 0.01.
     */
    private function embeddingRow(int $tokenId): array
    {
        $t = $this->gguf->getTensor('token_embd.weight');
        $h = $this->hidden;
        $type = $t['type'];
        [$blockElems, $blockBytes] = GgufLoader::blockSpec($type);

        $start = $tokenId * $h;
        $firstBlock = intdiv($start, $blockElems);
        $lastBlock = intdiv($start + $h - 1, $blockElems);
        $nBlocks = $lastBlock - $firstBlock + 1;
        $raw = $this->gguf->readRaw(
            $this->gguf->dataOffset() + $t['offset'] + $firstBlock * $blockBytes,
            $nBlocks * $blockBytes
        );
        $vals = Dequantizer::dequantize($raw, $type, $nBlocks * $blockElems);
        return array_slice($vals, $start - $firstBlock * $blockElems, $h);
    }

    /**
     * Compute vocab logits from output.weight, which uses a [vocab, hidden]
     * flat layout with hidden contiguous: logit[v] = sum_i x[i] * data[v*h+i].
     * Tokens are processed in chunks to bound peak memory.
     *
     * Q8_0 has an llama.cpp-friendly layout: 32 int8 values per 34-byte block.
     * When hidden is block-aligned we fuse dequantization into the dot product,
     * avoiding a 512*896 float array allocation per chunk.
     */
    private function outputLogitsChunked(array $x): array
    {
        $t = $this->gguf->getTensor('output.weight');
        $h = $this->hidden;
        $vocab = $this->vocabSize;
        $type = $t['type'];
        [$blockElems, $blockBytes] = GgufLoader::blockSpec($type);
        $logits = array_fill(0, $vocab, 0.0);
        $chunkTokens = 512;
        $q8Fast = (
            $type === GgufLoader::TYPE_Q8_0
            && $blockElems === 32
            && $blockBytes === 34
            && ($h % $blockElems) === 0
        );

        for ($vStart = 0; $vStart < $vocab; $vStart += $chunkTokens) {
            $vCount = min($chunkTokens, $vocab - $vStart);
            $start = $vStart * $h;
            $count = $vCount * $h;
            $firstBlock = intdiv($start, $blockElems);
            $lastBlock = intdiv($start + $count - 1, $blockElems);
            $nBlocks = $lastBlock - $firstBlock + 1;
            $raw = $this->gguf->readRaw(
                $this->gguf->dataOffset() + $t['offset'] + $firstBlock * $blockBytes,
                $nBlocks * $blockBytes
            );
            $skip = $start - $firstBlock * $blockElems;

            if ($q8Fast && $skip === 0) {
                $blocksPerToken = intdiv($h, $blockElems);
                for ($v = 0; $v < $vCount; $v++) {
                    $sum = 0.0;
                    $offBase = $v * $blocksPerToken * $blockBytes;
                    for ($bk = 0; $bk < $blocksPerToken; $bk++) {
                        $off = $offBase + $bk * $blockBytes;
                        $d = Dequantizer::f16ToFloat(
                            ord($raw[$off]) | (ord($raw[$off + 1]) << 8)
                        );
                        $qOff = $off + 2;
                        $xBase = $bk * $blockElems;
                        for ($j = 0; $j < $blockElems; $j++) {
                            $q = ord($raw[$qOff + $j]);
                            if ($q >= 128) $q -= 256;
                            $sum += $x[$xBase + $j] * ($q * $d);
                        }
                    }
                    $logits[$vStart + $v] = $sum;
                }
            } else {
                $vals = Dequantizer::dequantize($raw, $type, $nBlocks * $blockElems);
                for ($v = 0; $v < $vCount; $v++) {
                    $sum = 0.0;
                    $base = $skip + $v * $h;
                    for ($i = 0; $i < $h; $i++) {
                        $sum += $x[$i] * $vals[$base + $i];
                    }
                    $logits[$vStart + $v] = $sum;
                }
                unset($vals);
            }

            unset($raw);
        }
        return $logits;
    }

    /** Generate text from a prompt. */
    public function generate(string $prompt, int $maxTokens = 32, float $temperature = 0.7): string
    {
        $promptIds = $this->tokenizer->encode($prompt, false);
        $kvCache = [];
        $logits = [];

        foreach ($promptIds as $pos => $id) {
            $result = $this->forward($id, $pos, $kvCache);
            $kvCache = $result['kvCache'];
            $logits = $result['logits'];
        }

        $outIds = [];
        for ($i = 0; $i < $maxTokens; $i++) {
            // Greedy decoding — deterministic and avoids RNG dependency
            $nextId = array_search(max($logits), $logits, true);
            if ($nextId === 151643 || $nextId === 151645) break;
            $outIds[] = $nextId;
            $pos = count($promptIds) + $i;
            $result = $this->forward($nextId, $pos, $kvCache);
            $kvCache = $result['kvCache'];
            $logits = $result['logits'];
        }

        return $this->tokenizer->decode($outIds);
    }

    public function tokenizer(): BpeTokenizer
    {
        return $this->tokenizer;
    }
}
