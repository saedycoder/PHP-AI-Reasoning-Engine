<?php

declare(strict_types=1);

namespace PhpLlm;

/**
 * Minimal 2D tensor backed by flat PHP arrays (row-major).
 * Pure PHP implementation — no extensions, no BLAS.
 */
final class Tensor
{
    /** @var array<int, float> flat row-major data */
    public array $data;

    public function __construct(
        public readonly int $rows,
        public readonly int $cols,
        ?array $data = null,
    ) {
        $this->data = $data ?? array_fill(0, $rows * $cols, 0.0);
    }

    public static function zeros(int $rows, int $cols): self
    {
        return new self($rows, $cols);
    }

    public static function fromRows(array $rows): self
    {
        $r = count($rows);
        $c = $rows === [] ? 0 : count($rows[0]);
        $flat = [];
        foreach ($rows as $row) {
            foreach ($row as $v) {
                $flat[] = (float) $v;
            }
        }
        return new self($r, $c, $flat);
    }

    public function get(int $row, int $col): float
    {
        return $this->data[$row * $this->cols + $col];
    }

    public function set(int $row, int $col, float $value): void
    {
        $this->data[$row * $this->cols + $col] = $value;
    }

    public function row(int $r): array
    {
        return array_slice($this->data, $r * $this->cols, $this->cols);
    }

    /** Matrix multiply: A(m×k) × B(k×n) => C(m×n) */
    public function matmul(Tensor $b): self
    {
        if ($this->cols !== $b->rows) {
            throw new \InvalidArgumentException("Shape mismatch: {$this->rows}x{$this->cols} x {$b->rows}x{$b->cols}");
        }
        $m = $this->rows;
        $k = $this->cols;
        $n = $b->cols;
        $a = $this->data;
        $bd = $b->data;
        $out = array_fill(0, $m * $n, 0.0);

        for ($i = 0; $i < $m; $i++) {
            $aRow = $i * $k;
            $oRow = $i * $n;
            for ($p = 0; $p < $k; $p++) {
                $av = $a[$aRow + $p];
                if ($av == 0.0) continue;
                $bRow = $p * $n;
                for ($j = 0; $j < $n; $j++) {
                    $out[$oRow + $j] += $av * $bd[$bRow + $j];
                }
            }
        }

        return new self($m, $n, $out);
    }

    /** Element-wise add (broadcast same shape). */
    public function add(Tensor $b): self
    {
        if ($this->rows !== $b->rows || $this->cols !== $b->cols) {
            throw new \InvalidArgumentException('Shape mismatch for add');
        }
        $out = [];
        foreach ($this->data as $i => $v) {
            $out[] = $v + $b->data[$i];
        }
        return new self($this->rows, $this->cols, $out);
    }

    public function scale(float $s): self
    {
        $out = [];
        foreach ($this->data as $v) {
            $out[] = $v * $s;
        }
        return new self($this->rows, $this->cols, $out);
    }

    /** Transpose. */
    public function transpose(): self
    {
        $out = array_fill(0, $this->rows * $this->cols, 0.0);
        for ($i = 0; $i < $this->rows; $i++) {
            for ($j = 0; $j < $this->cols; $j++) {
                $out[$j * $this->rows + $i] = $this->data[$i * $this->cols + $j];
            }
        }
        return new self($this->cols, $this->rows, $out);
    }

    /** Select rows by indices. */
    public function selectRows(array $indices): self
    {
        $out = [];
        foreach ($indices as $i) {
            $start = $i * $this->cols;
            for ($j = 0; $j < $this->cols; $j++) {
                $out[] = $this->data[$start + $j];
            }
        }
        return new self(count($indices), $this->cols, $out);
    }
}
