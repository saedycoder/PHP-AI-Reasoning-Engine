<?php

declare(strict_types=1);

require __DIR__ . '/../src/Tensor.php';
require __DIR__ . '/../src/BpeTokenizer.php';
require __DIR__ . '/../src/GgufLoader.php';
require __DIR__ . '/../src/Dequantizer.php';
require __DIR__ . '/../src/ModernLayers.php';
require __DIR__ . '/../src/QwenModel.php';

use PhpLlm\QwenModel;

$gguf = $argv[1] ?? __DIR__ . '/../models/qwen2.5-0.5b-q2_k.gguf';
$maxNew = (int) ($argv[2] ?? 4);
$tok = __DIR__ . '/../models/q25-tokenizer.json';

$m = new QwenModel($gguf, $tok);
$prompt = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n";
$ids = $m->tokenizer()->encode($prompt, false);
echo 'gguf=' . basename($gguf) . "\n";
echo 'prompt tokens: ' . json_encode($ids) . "\n";

$kv = [];
$logits = [];
$t0 = microtime(true);
foreach ($ids as $pos => $id) {
    $r = $m->forward($id, $pos, $kv);
    $kv = $r['kvCache'];
    $logits = $r['logits'];
}
echo 'prompt done in ' . round(microtime(true) - $t0, 1) . "s\n";

$out = [];
for ($i = 0; $i < $maxNew; $i++) {
    $next = array_search(max($logits), $logits, true);
    echo '  token ' . $next . ' => ' . json_encode($m->tokenizer()->decode([$next])) . "\n";
    if ($next === 151643 || $next === 151645) break;
    $out[] = $next;
    $r = $m->forward($next, count($ids) + $i, $kv);
    $kv = $r['kvCache'];
    $logits = $r['logits'];
}
echo 'generated: ' . json_encode($m->tokenizer()->decode($out)) . "\n";
echo 'total time: ' . round(microtime(true) - $t0, 1) . "s\n";
echo 'peak memory: ' . round(memory_get_peak_usage(true) / 1024 / 1024) . "MB\n";
