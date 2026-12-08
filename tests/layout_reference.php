<?php

declare(strict_types=1);

/**
 * Use the FP16 GGUF as an independent reference to decide the true on-disk
 * layout of token_embd.weight / output.weight in QwenModel.
 */

require __DIR__ . '/../src/GgufLoader.php';
require __DIR__ . '/../src/Dequantizer.php';

use PhpLlm\Dequantizer;
use PhpLlm\GgufLoader;

$dir = __DIR__ . '/../models/';
$f16 = new GgufLoader($dir . 'qwen2.5-0.5b-fp16.gguf');
$q2 = new GgufLoader($dir . 'qwen2.5-0.5b-q2_k.gguf');

function blockSpec(int $type): array
{
    return match ($type) {
        20 => [32, 18], 8 => [32, 34], 6 => [32, 22], 11 => [256, 110],
        default => [1, 2],
    };
}

function readElements(GgufLoader $g, array $t, int $start, int $count): array
{
    [$be, $bb] = blockSpec($t['type']);
    $fb = intdiv($start, $be);
    $lb = intdiv($start + $count - 1, $be);
    $raw = $g->readRaw($g->dataOffset() + $t['offset'] + $fb * $bb, ($lb - $fb + 1) * $bb);
    $all = Dequantizer::dequantize($raw, $t['type'], ($lb - $fb + 1) * $be);
    return array_slice($all, $start - $fb * $be, $count);
}

function cosine(array $a, array $b): float
{
    $dot = $na = $nb = 0.0;
    foreach ($a as $i => $v) {
        $dot += $v * $b[$i];
        $na += $v * $v;
        $nb += $b[$i] * $b[$i];
    }
    return $dot / sqrt($na * $nb + 1e-30);
}

$teF = $f16->getTensor('token_embd.weight');
$teQ = $q2->getTensor('token_embd.weight');
$hidden = (int) $teF['dims'][0];
$vocab = (int) $teF['dims'][1];
echo "hidden=$hidden vocab=$vocab\n";

foreach ([785, 14990, 220, 0] as $v) {
    // FP16 ground truth under ggml column-major: data[v*hidden + h]
    $ref = readElements($f16, $teF, $v * $hidden, $hidden);

    // A: current QwenModel layout data[h*vocab + v]
    $a = [];
    for ($h = 0; $h < $hidden; $h++) {
        $a[] = readElements($q2, $teQ, $h * $vocab + $v, 1)[0];
    }

    // B: data[v*hidden + h]
    $b = readElements($q2, $teQ, $v * $hidden, $hidden);

    printf("token %-6d  A=%.5f  B=%.5f\n", $v, cosine($ref, $a), cosine($ref, $b));
}
