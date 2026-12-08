<?php

declare(strict_types=1);

/**
 * Compare dequantized Q2_K tensors against the FP16 reference of the same
 * model. Both files use the same ggml tensor layout, so this isolates the
 * correctness of the dequantizers from any matrix-orientation question.
 */

require __DIR__ . '/../src/GgufLoader.php';
require __DIR__ . '/../src/Dequantizer.php';

use PhpLlm\Dequantizer;
use PhpLlm\GgufLoader;

$dir = __DIR__ . '/../models/';
$f16 = new GgufLoader($dir . 'qwen2.5-0.5b-fp16.gguf');
$q2 = new GgufLoader($dir . 'qwen2.5-0.5b-q2_k.gguf');

function reference(GgufLoader $g, string $name): array
{
    $t = $g->getTensor($name);
    if ($t === null) throw new RuntimeException("missing $name");
    $n = GgufLoader::tensorElements($t);
    $raw = $g->readTensorData($t);
    return match ($t['type']) {
        0 => Dequantizer::f32($raw, $n),
        1 => Dequantizer::f16($raw, $n),
        default => throw new RuntimeException("unexpected ref type {$t['type']} for $name"),
    };
}

function candidate(GgufLoader $g, string $name): array
{
    $t = $g->getTensor($name);
    if ($t === null) throw new RuntimeException("missing $name");
    $n = GgufLoader::tensorElements($t);
    $raw = $g->readTensorData($t);
    return Dequantizer::dequantize($raw, $t['type'], $n);
}

function compare(array $a, array $b, string $label, int $type): void
{
    $n = min(count($a), count($b));
    $dot = $na = $nb = $sq = 0.0;
    $absmax = 0.0;
    for ($i = 0; $i < $n; $i++) {
        $dot += $a[$i] * $b[$i];
        $na += $a[$i] * $a[$i];
        $nb += $b[$i] * $b[$i];
        $d = $a[$i] - $b[$i];
        $sq += $d * $d;
        $absmax = max($absmax, abs($a[$i]));
    }
    $cos = $dot / sqrt($na * $nb + 1e-30);
    $rmse = sqrt($sq / $n);
    $rel = $rmse / (sqrt($na / $n) + 1e-30);
    printf("%-28s type=%-3d n=%-8d cos=%.5f rmse=%.6f rel=%.4f refmax=%.4f\n",
        $label, $type, $n, $cos, $rmse, $rel, $absmax);
}

$names = [
    'blk.0.attn_norm.weight',
    'blk.0.attn_q.weight',
    'blk.0.attn_k.weight',
    'blk.0.attn_v.weight',
    'blk.0.attn_output.weight',
    'blk.0.ffn_norm.weight',
    'blk.0.ffn_down.weight',
    'blk.0.ffn_gate.weight',
    'blk.0.ffn_up.weight',
];

foreach ($names as $name) {
    $t = $q2->getTensor($name);
    $ref = reference($f16, $name);
    $cand = candidate($q2, $name);
    compare($ref, $cand, $name, $t['type']);
    unset($ref, $cand);
    gc_collect_cycles();
}
