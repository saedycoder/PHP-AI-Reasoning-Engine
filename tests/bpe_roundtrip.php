<?php
require __DIR__ . '/../src/BpeTokenizer.php';

use PhpLlm\BpeTokenizer;

$t = BpeTokenizer::fromFile(__DIR__ . '/../models/q25-tokenizer.json');

$cases = [
    '你好',
    '中文测试 123',
    'Qwen2.5 是一个语言模型。',
    'Hello, 世界!',
    "don't stop",
    'hello world',
];

$pass = 0;
$total = 0;
foreach ($cases as $s) {
    $ids = $t->encode($s, false);
    $back = $t->decode($ids);
    $ok = $back === $s;
    $pass += $ok ? 1 : 0;
    $total++;
    echo ($ok ? 'OK  ' : 'FAIL') . ' ' . bin2hex($s) . ' -> ' . count($ids) . " tokens -> " . bin2hex($back) . "\n";
}
echo "roundtrip: $pass/$total\n";

// Verify against known Qwen token IDs
$known = [
    'hello' => [14990],
];
foreach ($known as $text => $expected) {
    $ids = $t->encode($text, false);
    echo "known '$text': got " . json_encode($ids) . ' expected ' . json_encode($expected) . ' ' . ($ids === $expected ? 'OK' : 'FAIL') . "\n";
}
