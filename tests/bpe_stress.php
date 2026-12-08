<?php
require __DIR__ . '/../src/BpeTokenizer.php';

use PhpLlm\BpeTokenizer;

$t = BpeTokenizer::fromFile(__DIR__ . '/../models/q25-tokenizer.json');

$texts = [
    'The quick brown fox jumps over the lazy dog.',
    '自然语言处理是人工智能的一个重要分支。',
    'PHP 8.4 introduced typed properties and readonly classes.',
    'こんにちは世界',
    'Привет мир',
    'مرحبا بالعالم',
    'A  B   C\tD\nE',
    'https://example.com/path?query=1&other=2',
    'def hello_world():\n    print("Hello, 世界")',
    '😀😃😄😁😆😅😂🤣',
    str_repeat('test ', 100),
    str_repeat('中文', 50),
];

$pass = 0;
foreach ($texts as $i => $s) {
    $ids = $t->encode($s, false);
    $back = $t->decode($ids);
    $ok = $back === $s;
    $pass += $ok ? 1 : 0;
    printf("%2d %s %4d tokens  %s\n", $i, $ok ? 'OK  ' : 'FAIL', count($ids), substr($s, 0, 40));
}
echo "stress roundtrip: $pass/" . count($texts) . "\n";
