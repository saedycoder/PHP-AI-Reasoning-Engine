<?php
require __DIR__ . '/../src/Tensor.php';
require __DIR__ . '/../src/BpeTokenizer.php';
require __DIR__ . '/../src/GgufLoader.php';
require __DIR__ . '/../src/Dequantizer.php';
require __DIR__ . '/../src/ModernLayers.php';
require __DIR__ . '/../src/RandomNumberGenerator.php';
require __DIR__ . '/../src/QwenModel.php';

use PhpLlm\QwenModel;

$gguf = __DIR__ . '/../models/qwen2.5-0.5b-q2_k.gguf';
$tok = __DIR__ . '/../models/q25-tokenizer.json';

$m = new QwenModel($gguf, $tok);
echo "config: " . json_encode($m->config()) . "\n";

echo "encode 'hello': " . json_encode($m->tokenizer()->encode('hello', false)) . "\n";

$t0 = microtime(true);
$result = $m->forward(14990, 0, []);
$elapsed = microtime(true) - $t0;
$logits = $result['logits'];
echo "forward time: " . round($elapsed, 2) . "s\n";
echo "logits count: " . count($logits) . "\n";
$max = array_search(max($logits), $logits, true);
echo "top token: $max => " . json_encode($m->tokenizer()->decode([$max])) . "\n";
echo "peak memory: " . round(memory_get_peak_usage(true) / 1024 / 1024) . "MB\n";
