<?php
require __DIR__ . '/../src/Tensor.php';
require __DIR__ . '/../src/ModernLayers.php';

use PhpLlm\Tensor;
use PhpLlm\ModernLayers;

$pass = 0;
$total = 0;
function check(string $name, bool $ok, string $detail = ''): void
{
    global $pass, $total;
    $total++;
    $pass += $ok ? 1 : 0;
    echo ($ok ? 'OK  ' : 'FAIL') . " $name" . ($detail ? "  $detail" : '') . "\n";
}

// --- Tensor matmul ---
$a = Tensor::fromRows([[1, 2], [3, 4]]);
$b = Tensor::fromRows([[5, 6], [7, 8]]);
$c = $a->matmul($b);
check('matmul 2x2', $c->get(0, 0) === 19.0 && $c->get(0, 1) === 22.0 && $c->get(1, 0) === 43.0 && $c->get(1, 1) === 50.0,
    json_encode([$c->get(0,0), $c->get(0,1), $c->get(1,0), $c->get(1,1)]));

// --- transpose ---
$t = $a->transpose();
check('transpose', $t->rows === 2 && $t->get(0, 1) === 3.0);

// --- RMSNorm: x=[1,2,3,4], weight all 1 ---
$x = Tensor::fromRows([[1, 2, 3, 4]]);
$w = [1.0, 1.0, 1.0, 1.0];
$n = ModernLayers::rmsNorm($x, $w, 1e-6);
$rms = sqrt((1 + 4 + 9 + 16) / 4);
check('RMSNorm', abs($n->get(0, 0) - 1 / $rms) < 1e-5, 'val=' . $n->get(0, 0));

// --- RoPE: pos=0 should be identity ---
$ropeIn = Tensor::fromRows([[1, 2, 3, 4]]);
$rope0 = ModernLayers::rope($ropeIn, 0, 4, 10000.0);
check('RoPE pos0 identity', abs($rope0->get(0, 0) - 1) < 1e-9 && abs($rope0->get(0, 2) - 3) < 1e-9);

// --- RoPE: norm preserved ---
$rope1 = ModernLayers::rope($ropeIn, 1, 4, 10000.0);
$normBefore = 1 + 4 + 9 + 16;
$normAfter = 0.0;
for ($i = 0; $i < 4; $i++) { $v = $rope1->get(0, $i); $normAfter += $v * $v; }
check('RoPE preserves norm', abs($normBefore - $normAfter) < 1e-9, "before=$normBefore after=$normAfter");

// --- softmax ---
$s = ModernLayers::softmax([1.0, 2.0, 3.0]);
$sum = array_sum($s);
check('softmax sums to 1', abs($sum - 1.0) < 1e-9, 'sum=' . $sum);
check('softmax monotonic', $s[2] > $s[1] && $s[1] > $s[0]);

// --- GQA causal: seq=2, query 0 only sees key 0; query 1 sees both ---
$q = Tensor::fromRows([[1, 0], [1, 0]]);
$k = Tensor::fromRows([[1, 0], [0, 1]]);
$v = Tensor::fromRows([[5, 5], [9, 9]]);
$att = ModernLayers::attentionHead($q, $k, $v, 2, true);
check('GQA causal mask', abs($att->get(0, 0) - 5.0) < 1e-6, 'q0=' . $att->get(0, 0));
check('GQA sees both', $att->get(1, 0) > 5.0 && $att->get(1, 0) < 9.0, 'q1=' . $att->get(1, 0));

// --- SwiGLU shapes ---
$gate = Tensor::fromRows([[1, 2]]);
$up = Tensor::fromRows([[3, 4]]);
$down = Tensor::fromRows([[1, 1], [1, 1]]);
$sw = ModernLayers::swiglu($gate, $up, $down);
check('SwiGLU shape', $sw->rows === 1 && $sw->cols === 2, "{$sw->rows}x{$sw->cols}");

echo "\nlayers: $pass/$total\n";
