<?php

declare(strict_types=1);

namespace PhpLlm;

/**
 * Modern Transformer building blocks, hand-written in PHP:
 * RMSNorm, RoPE, GQA (grouped-query attention), SwiGLU FFN.
 */
final class ModernLayers
{
    /**
     * RMSNorm: x / sqrt(mean(x^2) + eps) * weight.
     * Operates on the last dimension of a (rows × dim) tensor.
     */
    public static function rmsNorm(Tensor $x, array $weight, float $eps = 1e-6): Tensor
    {
        $rows = $x->rows;
        $dim = $x->cols;
        $out = array_fill(0, $rows * $dim, 0.0);
        for ($r = 0; $r < $rows; $r++) {
            $base = $r * $dim;
            $sum = 0.0;
            for ($i = 0; $i < $dim; $i++) {
                $v = $x->data[$base + $i];
                $sum += $v * $v;
            }
            $scale = 1.0 / sqrt($sum / $dim + $eps);
            for ($i = 0; $i < $dim; $i++) {
                $out[$base + $i] = $x->data[$base + $i] * $scale * $weight[$i];
            }
        }
        return new Tensor($rows, $dim, $out);
    }

    /**
     * Rotary Position Embedding (RoPE), Qwen2 style.
     * Rotates pairs (i, i+head_dim/2) by angle pos * theta^(-2i/head_dim).
     * Applies to a (seq × head_dim) tensor in-place-ish (returns new).
     */
    /**
     * Rotary Position Embedding, Qwen2 / GPT-NeoX style (split-half).
     * rotate_half(q) = concat(-q2, q1) where q1/q2 are the two halves.
     * So: out1 = q1*cos - q2*sin, out2 = q2*cos + q1*sin.
     */
    public static function rope(Tensor $x, int $startPos, int $headDim, float $theta): Tensor
    {
        $rows = $x->rows;
        $out = $x->data;
        $half = intdiv($headDim, 2);
        for ($r = 0; $r < $rows; $r++) {
            $pos = $startPos + $r;
            $base = $r * $headDim;
            for ($i = 0; $i < $half; $i++) {
                $freq = 1.0 / pow($theta, (2.0 * $i) / $headDim);
                $angle = $pos * $freq;
                $cos = cos($angle);
                $sin = sin($angle);
                $a = $x->data[$base + $i];
                $b = $x->data[$base + $half + $i];
                $out[$base + $i] = $a * $cos - $b * $sin;
                $out[$base + $half + $i] = $b * $cos + $a * $sin;
            }
        }
        return new Tensor($rows, $headDim, $out);
    }

    /**
     * Grouped-query attention for a single head.
     * Q: (seq × headDim), K/V: (kvSeq × headDim), causal mask optional.
     * Returns (seq × headDim) attention output.
     */
    public static function attentionHead(
        Tensor $q,
        Tensor $k,
        Tensor $v,
        int $headDim,
        bool $causal = true,
    ): Tensor {
        $seq = $q->rows;
        $kvSeq = $k->rows;
        $scale = 1.0 / sqrt($headDim);
        $out = array_fill(0, $seq * $headDim, 0.0);

        $kT = $k->transpose(); // headDim × kvSeq

        for ($i = 0; $i < $seq; $i++) {
            $qRow = $q->row($i);
            $scores = array_fill(0, $kvSeq, 0.0);
            for ($j = 0; $j < $kvSeq; $j++) {
                $dot = 0.0;
                $kOff = $j * $headDim;
                for ($d = 0; $d < $headDim; $d++) {
                    $dot += $qRow[$d] * $k->data[$kOff + $d];
                }
                $scores[$j] = $dot * $scale;
            }

            // Causal: query at position i can only see keys at positions <= i.
            if ($causal) {
                $allowed = $i + ($kvSeq - $seq) + 1;
                for ($j = $allowed; $j < $kvSeq; $j++) {
                    $scores[$j] = -1e9;
                }
            }

            $max = max($scores);
            $exp = [];
            $sum = 0.0;
            foreach ($scores as $s) {
                $e = exp($s - $max);
                $exp[] = $e;
                $sum += $e;
            }

            $outRow = $i * $headDim;
            for ($d = 0; $d < $headDim; $d++) {
                $acc = 0.0;
                for ($j = 0; $j < $kvSeq; $j++) {
                    $acc += ($exp[$j] / $sum) * $v->data[$j * $headDim + $d];
                }
                $out[$outRow + $d] = $acc;
            }
        }

        return new Tensor($seq, $headDim, $out);
    }

    /**
     * SwiGLU feed-forward: (silu(gate) * up) @ down.
     * gate, up: (seq × intermediate); down: (intermediate × hidden).
     */
    public static function swiglu(Tensor $gate, Tensor $up, Tensor $down): Tensor
    {
        $seq = $gate->rows;
        $inter = $gate->cols;
        $activated = array_fill(0, $seq * $inter, 0.0);
        for ($i = 0; $i < $seq * $inter; $i++) {
            $g = $gate->data[$i];
            $silu = $g / (1.0 + exp(-$g));
            $activated[$i] = $silu * $up->data[$i];
        }
        $act = new Tensor($seq, $inter, $activated);
        return $act->matmul($down);
    }

    /** Softmax over a flat vector. */
    public static function softmax(array $logits): array
    {
        $max = max($logits);
        $exp = [];
        $sum = 0.0;
        foreach ($logits as $l) {
            $e = exp($l - $max);
            $exp[] = $e;
            $sum += $e;
        }
        return array_map(fn (float $e) => $e / $sum, $exp);
    }
}
