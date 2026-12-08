<?php

declare(strict_types=1);

/**
 * Compare every Q2_K tensor against the FP16 reference. Large tensors are
 * sampled (first 65536 elements) to keep memory bounded.
 */

require __DIR__ . '/../src/GgufLoader.php';
require __DIR__ . '/../src/Dequantizer.php';

use PhpLlm\Dequantizer;
use PhpLlm\GgufLoader;

$dir = __DIR__ . '/../models/';
$f16 = new GgufLoader($dir . 'qwen2.5-0.5b-fp16.gguf');
$q2 = new GgufLoader($dir . 'qwen2.5-0.5b-q2_k.gguf');

function sampleCompare(string $name): array
{
    $tf = $GLOBALS['f16']->getTensor($name);
    $tq = $GLOBALS['q2']->getTensor($name);
    if ($tf === null || $tq === null) return [0, 0, 'missing'];
    $n = GgufLoader::tensorElements($tq);
    $take = min($n, 65536);
    // align down to the quantization block to keep raw reading simple
    [$be] = GgufLoader::blockSpec($tq['type']);
    $take = intdiv($take, $be) * $be;
    if ($take < $be) $take = $be;

    $refBytes = $GLOBALS['f16']->readRaw(
        $GLOBALS['f16']->dataOffset() + $tf['offset'],
        $take * ($tf['type'] === 0 ? 4 : 2)
    );
    $ref = $tf['type'] === 0
        ? Dequantizer::f32($refBytes, $take)
        : Dequantizer::f16($refBytes, $take);
    [$bElems, $bBytes] = GgufLoader::blockSpec($tq['type']);
    $blocks = intdiv($take, $bElems);
    $raw = $GLOBALS['q2']->readRaw($GLOBALS['q2']->dataOffset() + $tq['offset'], $blocks * $bBytes);
    $cand = Dequantizer::dequantize($raw, $tq['type'], $take);

    $dot = $na = $nb = $sq = 0.0;
    for ($i = 0; $i < $take; $i++) {
        $dot += $ref[$i] * $cand[$i];
        $na += $ref[$i] * $ref[$i];
        $nb += $cand[$i] * $cand[$i];
        $d = $ref[$i] - $cand[$i];
        $sq += $d * $d;
    }
    return [$dot / sqrt($na * $nb + 1e-30), sqrt($sq / $take), $tq['type']];
}

$bad = [];
$count = 0;
foreach ($q2->tensors() as $name => $t) {
    [$cos, $rmse, $type] = sampleCompare($name);
    $count++;
    if ($cos < 0.95) {
        $bad[] = [$name, $cos, $rmse, $type];
    }
}
echo "checked $count tensors\n";
echo "bad (cos < 0.95): " . count($bad) . "\n";
foreach (array_slice($bad, 0, 30) as [$name, $cos, $rmse, $type]) {
    printf("  %-34s type=%-3d cos=%8.5f rmse=%.6f\n", $name, $type, $cos, $rmse);
}
