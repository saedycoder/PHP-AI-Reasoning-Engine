<?php
require __DIR__ . '/../src/Tensor.php';
require __DIR__ . '/../src/BpeTokenizer.php';
require __DIR__ . '/../src/GgufLoader.php';
require __DIR__ . '/../src/Dequantizer.php';
require __DIR__ . '/../src/ModernLayers.php';
require __DIR__ . '/../src/RandomNumberGenerator.php';
require __DIR__ . '/../src/QwenModel.php';

use PhpLlm\QwenModel;

$path = __DIR__ . '/../models/qwen2.5-0.5b-q2_k.gguf';
$tok = __DIR__ . '/../models/q25-tokenizer.json';

$m = new QwenModel($path, $tok);
echo "Generating...\n";

// Use a simple prompt; Qwen2.5-Instruct expects chat template but let's test raw completion first.
$prompt = 'The capital of France is';
$ids = $m->tokenizer()->encode($prompt, false);
echo "prompt tokens: " . json_encode($ids) . "\n";

$kv = [];
$logits = [];
foreach ($ids as $pos => $id) {
    $r = $m->forward($id, $pos, $kv);
    $kv = $r['kvCache'];
    $logits = $r['logits'];
}

$out = [];
$t0 = microtime(true);
for ($i = 0; $i < 5; $i++) {
    // Greedy: take highest logit (deterministic, no RNG needed)
    $next = array_search(max($logits), $logits, true);
    $out[] = $next;
    echo "  token $next => " . json_encode($m->tokenizer()->decode([$next])) . "\n";
    $r = $m->forward($next, count($ids) + $i, $kv);
    $kv = $r['kvCache'];
    $logits = $r['logits'];
}
echo "generated: " . json_encode($m->tokenizer()->decode($out)) . "\n";
echo "time for 5 tokens: " . round(microtime(true) - $t0, 1) . "s\n";
echo "peak memory: " . round(memory_get_peak_usage(true) / 1024 / 1024) . "MB\n";
