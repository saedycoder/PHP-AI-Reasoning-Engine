<?php
require __DIR__ . '/../src/BpeTokenizer.php';

use PhpLlm\BpeTokenizer;

$t = BpeTokenizer::fromFile(__DIR__ . '/../models/q25-tokenizer.json');
echo "vocab=" . $t->vocabularySize() . "\n";

$cases = [
    '你好',
    'hello world',
    'PHP is great',
    '中文测试 123',
    "don't stop",
    'Qwen2.5 是一个语言模型。',
    'Hello, 世界! 😀',
];

foreach ($cases as $s) {
    $ids = $t->encode($s, false);
    $back = $t->decode($ids);
    $ok = $back === $s ? 'OK' : 'FAIL';
    echo $s . ' => [' . implode(',', array_slice($ids, 0, 10)) . '] => ' . $back . ' ' . $ok . "\n";
}

echo "\npre-tokenize demo:\n";
var_export(BpeTokenizer::preTokenize("Hello, 世界! don't stop"));
echo "\n";
