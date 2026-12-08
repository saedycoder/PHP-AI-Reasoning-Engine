<?php
/** Micro-benchmark for the hot loops: matmul-style multiply-accumulate. */
$k = 896;
$n = 896;
$rows = 64;

// PHP arrays (current implementation style)
$a = [];
for ($i = 0; $i < $k; $i++) $a[$i] = mt_rand(-1000, 1000) / 100000;
$b = [];
for ($p = 0; $p < $k; $p++) {
    $off = $p * $n;
    for ($j = 0; $j < $n; $j++) $b[$off + $j] = mt_rand(-1000, 1000) / 100000;
}
$out = array_fill(0, $n, 0.0);

$t0 = microtime(true);
for ($r = 0; $r < $rows; $r++) {
    for ($p = 0; $p < $k; $p++) {
        $av = $a[$p];
        if ($av == 0.0) continue;
        $off = $p * $n;
        for ($j = 0; $j < $n; $j++) {
            $out[$j] += $av * $b[$off + $j];
        }
    }
}
$elapsed = microtime(true) - $t0;
$macs = $rows * $k * $n;
printf("array matmul: %.3fs  %.1fM MAC/s  result=%.6f\n", $elapsed, $macs / $elapsed / 1e6, $out[0]);
