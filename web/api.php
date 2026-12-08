<?php

declare(strict_types=1);

/**
 * Qwen2.5-0.5B pure-PHP inference API for shared hosting.
 *
 * IMPORTANT: pure PHP takes ~65 seconds per token (JIT + fused logits). A normal synchronous
 * request would hit the host's max_execution_time. So generation is
 * asynchronous: POST /api.php returns a task id immediately, then the
 * browser polls ?action=status&id=... until it completes.
 *
 * Endpoints:
 *   GET  ?action=env                     -> PHP limits + file availability (no model load)
 *   POST ?action=chat  {prompt,maxTokens}-> returns {id}; generation continues in background
 *   GET  ?action=status&id=xxx           -> {status, text, tokens, elapsed, error}
 */

set_time_limit(0);
ignore_user_abort(true);
@ini_set('memory_limit', '1500M');
@ini_set('display_errors', '0');
error_reporting(E_ALL);

header('Content-Type: application/json; charset=utf-8');
header('Cache-Control: no-store');

$root = __DIR__;
$stateDir = $root . '/runtime';
$ggufPath = $root . '/models/qwen2.5-0.5b-q2_k.gguf';
$tokenizerPath = $root . '/models/q25-tokenizer.json';

if (!is_dir($stateDir)) {
    @mkdir($stateDir, 0777, true);
}

function respond(array $data, int $code = 200): never
{
    http_response_code($code);
    echo json_encode($data, JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES);
    exit;
}

function taskPath(string $id): string
{
    global $stateDir;
    return $stateDir . '/task_' . preg_replace('/[^a-zA-Z0-9]/', '', $id) . '.json';
}

function writeTask(string $id, array $data): void
{
    $path = taskPath($id);
    $tmp = $path . '.tmp';
    file_put_contents($tmp, json_encode($data, JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES), LOCK_EX);
    @rename($tmp, $path);
}

function readTask(string $id): ?array
{
    $path = taskPath($id);
    if (!is_file($path)) return null;
    $raw = @file_get_contents($path);
    if ($raw === false) return null;
    return json_decode($raw, true);
}

function humanBytes($n): string
{
    return round($n / 1024 / 1024, 1) . 'MB';
}

// ---------------------------------------------------------------- env check
$action = $_GET['action'] ?? $_POST['action'] ?? '';

if ($action === 'env') {
    respond([
        'php' => PHP_VERSION,
        'memory_limit' => ini_get('memory_limit'),
        'max_execution_time' => ini_get('max_execution_time'),
        'async_finish' => function_exists('fastcgi_finish_request'),
        'model_exists' => is_file($ggufPath),
        'model_size' => is_file($ggufPath) ? humanBytes(filesize($ggufPath)) : null,
        'tokenizer_exists' => is_file($tokenizerPath),
        'runtime_writable' => is_writable($stateDir),
        'disk_free' => humanBytes(@disk_free_space($root) ?: 0),
        'warning' => 'Pure PHP: ~65 seconds/token (JIT + fused logits). Requires memory_limit >= 1G and no hard request timeout.',
    ]);
}

if ($action === 'status') {
    $id = (string) ($_GET['id'] ?? '');
    $task = readTask($id);
    if ($task === null) respond(['error' => 'unknown task id'], 404);
    respond($task);
}

if ($action !== 'chat') {
    respond(['error' => 'unknown action', 'usage' => 'env | chat | status']);
}

// ---------------------------------------------------------------- chat task
$raw = file_get_contents('php://input');
$body = json_decode($raw ?: '{}', true);
if (!is_array($body)) $body = [];
$prompt = trim((string) ($body['prompt'] ?? ''));
$maxTokens = (int) ($body['maxTokens'] ?? 4);
$maxTokens = max(1, min(16, $maxTokens));

if ($prompt === '') respond(['error' => 'prompt is required'], 400);
if (function_exists('mb_strlen')) {
    if (mb_strlen($prompt, 'UTF-8') > 500) respond(['error' => 'prompt too long'], 400);
} elseif (strlen($prompt) > 1500) {
    respond(['error' => 'prompt too long'], 400);
}

if (!is_file($ggufPath) || !is_file($tokenizerPath)) {
    respond(['error' => 'model files missing', 'model' => is_file($ggufPath), 'tokenizer' => is_file($tokenizerPath)], 500);
}

$id = bin2hex(random_bytes(8));
writeTask($id, [
    'status' => 'queued',
    'text' => '',
    'tokens' => 0,
    'maxTokens' => $maxTokens,
    'prompt' => $prompt,
    'elapsed' => 0,
    'error' => null,
]);

// Return immediately, then keep generating in the same PHP process.
// IMPORTANT: respond() calls exit(), so it must NOT be used here — otherwise
// the script terminates before generation starts under PHP-FPM.
if (function_exists('fastcgi_finish_request')) {
    echo json_encode(
        ['id' => $id, 'async' => true],
        JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES
    );
    fastcgi_finish_request();
} else {
    // Fallback: flush and continue (browser may still time out).
    echo json_encode(
        ['id' => $id, 'async' => false],
        JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES
    );
    if (function_exists('ob_flush')) @ob_flush();
    flush();
}

$t0 = microtime(true);
writeTask($id, [
    'status' => 'running',
    'phase' => 'loading',
    'text' => '加载模型中…',
    'tokens' => 0,
    'elapsed' => 0,
]);

try {
    require_once $root . '/src/Tensor.php';
    require_once $root . '/src/BpeTokenizer.php';
    require_once $root . '/src/GgufLoader.php';
    require_once $root . '/src/Dequantizer.php';
    require_once $root . '/src/ModernLayers.php';
    require_once $root . '/src/QwenModel.php';

    $model = new PhpLlm\QwenModel($ggufPath, $tokenizerPath);
    $tok = $model->tokenizer();
    writeTask($id, [
        'status' => 'running',
        'phase' => 'loading',
        'text' => '模型已加载，准备推理…',
        'tokens' => 0,
        'elapsed' => round(microtime(true) - $t0, 1),
    ]);

    // Qwen2.5-Instruct chat template.
    $full = "<|im_start|>user\n" . $prompt . "<|im_end|>\n<|im_start|>assistant\n";
    $ids = $tok->encode($full, false);

    $kv = [];
    $logits = [];
    foreach ($ids as $pos => $tokenId) {
        $r = $model->forward($tokenId, $pos, $kv);
        $kv = $r['kvCache'];
        $logits = $r['logits'];
        writeTask($id, [
            'status' => 'running',
            'phase' => 'prompt',
            'tokens' => 0,
            'promptProgress' => $pos + 1,
            'promptTotal' => count($ids),
            'elapsed' => round(microtime(true) - $t0, 1),
        ]);
    }

    $outIds = [];
    for ($i = 0; $i < $maxTokens; $i++) {
        $next = array_search(max($logits), $logits, true);
        if ($next === 151643 || $next === 151645) break;
        $outIds[] = $next;
        $text = $tok->decode($outIds);
        writeTask($id, [
            'status' => 'running',
            'phase' => 'generate',
            'text' => $text,
            'tokens' => count($outIds),
            'elapsed' => round(microtime(true) - $t0, 1),
        ]);

        $r = $model->forward($next, count($ids) + $i, $kv);
        $kv = $r['kvCache'];
        $logits = $r['logits'];
    }

    writeTask($id, [
        'status' => 'done',
        'text' => $tok->decode($outIds),
        'tokens' => count($outIds),
        'elapsed' => round(microtime(true) - $t0, 1),
        'peakMemoryMB' => round(memory_get_peak_usage(true) / 1024 / 1024),
    ]);
} catch (Throwable $e) {
    writeTask($id, [
        'status' => 'error',
        'error' => $e->getMessage(),
        'elapsed' => round(microtime(true) - $t0, 1),
    ]);
}
