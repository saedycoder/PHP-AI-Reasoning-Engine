<?php
/** Build deployment zips: full (with model) and code-only. */
$web = __DIR__;
$out = dirname($web);
$files = [
    'index.html', 'api.php', 'DEPLOY.md', 'runtime/index.html',
    'src/Tensor.php', 'src/BpeTokenizer.php', 'src/GgufLoader.php',
    'src/Dequantizer.php', 'src/ModernLayers.php', 'src/QwenModel.php',
];
$model = 'models/qwen2.5-0.5b-q2_k.gguf';
$tok = 'models/q25-tokenizer.json';

function buildZip(string $path, array $files, bool $withModel): void
{
    $z = new ZipArchive();
    if ($z->open($path, ZipArchive::CREATE | ZipArchive::OVERWRITE) !== true) {
        throw new RuntimeException("cannot create $path");
    }
    foreach ($files as $f) {
        $z->addFile($GLOBALS['web'] . '/' . $f, $f);
    }
    $z->addFile($GLOBALS['web'] . '/' . $GLOBALS['tok'], $GLOBALS['tok']);
    if ($withModel) {
        // GGUF is already quantized; store without recompression for speed.
        $z->addFile($GLOBALS['web'] . '/' . $GLOBALS['model'], $GLOBALS['model']);
        $z->setCompressionName($GLOBALS['model'], ZipArchive::CM_STORE);
    }
    $z->close();
}

buildZip($out . '/pai-qwen-code.zip', $files, false);
echo 'code zip: ' . round(filesize($out . '/pai-qwen-code.zip') / 1024, 1) . "KB\n";
buildZip($out . '/pai-qwen-web.zip', $files, true);
echo 'full zip: ' . round(filesize($out . '/pai-qwen-web.zip') / 1024 / 1024, 1) . "MB\n";
