<?php
/**
 * Compare: dequantize-to-array + dot  vs  fused dequant+dot (llama.cpp style).
 * Target: output.weight (Q8_0), the 15s logits bottleneck.
 *
 * Q8_0 block = [f16 d][32 x int8], 34 bytes. We compute logits[v] = sum_i x[i]*W[i,v].
 * On disk W is [hidden, vocab] with hidden contiguous, so W[i,v] = data[i*vocab+v].
 * For a chunk of tokens v, read the contiguous slice i*vocab+vStart .. vStart+vCount.
 */

require __DIR__ . '/../src/GgufLoader.php';
require __DIR__ . '/../src/Dequantizer.php';

use PhpLlm\Dequantizer;
use PhpLlm\GgufLoader;

$g = new GgufLoader(__DIR__ . '/../models/qwen2.5-0.5b-q2_k.gguf');
$t = $g->getTensor('output.weight');
$h = 896;
$vocab = 151936;
$type = $t['type']; // 8 = Q8_0
$blockElems = 32;
$blockBytes = 34;

// x: hidden vector, deterministic
$x = [];
for ($i = 0; $i < $h; $i++) $x[$i] = sin($i * 0.01) * 0.5;

$vCount = 512; // tokens per chunk
$vStart = 0;
$start = $vStart * $h;
$count = $vCount * $h;
$firstBlock = intdiv($start, $blockElems);
$lastBlock = intdiv($start + $count - 1, $blockElems);
$nBlocks = $lastBlock - $firstBlock + 1;
$raw = $g->readRaw($g->dataOffset() + $t['offset'] + $firstBlock * $blockBytes, $nBlocks * $blockBytes);
$skip = $start - $firstBlock * $blockElems;

// ---- Method A: current (dequantize whole slice into PHP array, then dot) ----
$t0 = microtime(true);
$vals = Dequantizer::dequantize($raw, $type, $nBlocks * $blockElems);
$logitsA = [];
for ($v = 0; $v < $vCount; $v++) {
    $sum = 0.0;
    $base = $skip + $v * $h;
    for ($i = 0; $i < $h; $i++) {
        $sum += $x[$i] * $vals[$base + $i];
    }
    $logitsA[$v] = $sum;
}
$timeA = microtime(true) - $t0;

// ---- Method B: fused dequant+dot, no intermediate float array ----
// For each hidden row i, walk its Q8_0 blocks and accumulate directly into logits.
$t0 = microtime(true);
$logitsB = array_fill(0, $vCount, 0.0);
// raw covers elements [firstBlock*32, ...). Each element index e maps to byte block b=e/32.
// We iterate over the raw block-by-block, and for each of the 32 elements in the block,
// determine which token v and hidden i it belongs to: e = skip + v*h + i.
for ($b = 0; $b < $nBlocks; $b++) {
    $off = $b * $blockBytes;
    $d = Dequantizer::f16ToFloat(ord($raw[$off]) | (ord($raw[$off + 1]) << 8));
    $eBase = ($firstBlock + $b) * $blockElems - $skip; // element index relative to chunk start
    for ($j = 0; $j < 32; $j++) {
        $e = $eBase + $j;
        if ($e < 0 || $e >= $count) continue;
        $v = intdiv($e, $h);
        $i = $e % $h;
        if ($i >= $h) continue;
        $q = ord($raw[$off + 2 + $j]);
        if ($q >= 128) $q -= 256;
        $logitsB[$v] += $x[$i] * ($q * $d);
    }
}
$timeB = microtime(true) - $t0;

// ---- Method C: aligned fused dot, token -> block -> 32 values ----
// When h and chunk start are block-aligned, no per-element intdiv/mod is needed.
$t0 = microtime(true);
$logitsC = array_fill(0, $vCount, 0.0);
if (($h % $blockElems) === 0 && $skip === 0) {
    $blocksPerToken = intdiv($h, $blockElems);
    for ($v = 0; $v < $vCount; $v++) {
        $sum = 0.0;
        $offBase = $v * $blocksPerToken * $blockBytes;
        for ($bk = 0; $bk < $blocksPerToken; $bk++) {
            $off = $offBase + $bk * $blockBytes;
            $d = Dequantizer::f16ToFloat(ord($raw[$off]) | (ord($raw[$off + 1]) << 8));
            $qOff = $off + 2;
            $xBase = $bk * $blockElems;
            for ($j = 0; $j < $blockElems; $j++) {
                $q = ord($raw[$qOff + $j]);
                if ($q >= 128) $q -= 256;
                $sum += $x[$xBase + $j] * ($q * $d);
            }
        }
        $logitsC[$v] = $sum;
    }
} else {
    $logitsC = $logitsB;
}
$timeC = microtime(true) - $t0;

// ---- verify numerically ----
$maxDiffB = 0.0;
$maxDiffC = 0.0;
for ($v = 0; $v < $vCount; $v++) {
    $maxDiffB = max($maxDiffB, abs($logitsA[$v] - $logitsB[$v]));
    $maxDiffC = max($maxDiffC, abs($logitsA[$v] - $logitsC[$v]));
}
printf("A dequant+dot : %.3fs\n", $timeA);
printf("B fused       : %.3fs  speedup=%.2fx\n", $timeB, $timeA / $timeB);
printf("C aligned     : %.3fs  speedup=%.2fx\n", $timeC, $timeA / $timeC);
printf("max |A-B|     : %.6g (should be ~0)\n", $maxDiffB);
printf("max |A-C|     : %.6g (should be ~0)\n", $maxDiffC);
