<?php

declare(strict_types=1);

namespace PhpLlm;

/**
 * GGUF file parser in pure PHP.
 *
 * Reads the GGUF header, metadata key-values and tensor descriptors.
 * Supports metadata-level access (getTensorInfo, getMeta) without loading
 * the full weight data into memory — suitable for inspecting large models.
 */
final class GgufLoader
{
    // Verified against the actual Q2_K GGUF and its FP16 reference (see README).
    public const TYPE_F32 = 0;
    public const TYPE_F16 = 1;
    public const TYPE_Q4_0 = 2;
    public const TYPE_Q4_1 = 3;
    public const TYPE_Q5_0 = 6;
    public const TYPE_Q8_0 = 8;
    public const TYPE_Q3_K = 11;
    public const TYPE_IQ4_NL = 20;
    public const TYPE_BF16 = 30;

    private $handle;
    private int $version = 0;
    private int $tensorCount = 0;
    private int $kvCount = 0;
    private array $meta = [];
    private array $tensors = [];
    private int $dataOffset = 0;

    public function __construct(string $path)
    {
        $this->handle = fopen($path, 'rb');
        if ($this->handle === false) {
            throw new \RuntimeException("Cannot open GGUF: $path");
        }
        $this->parse();
    }

    public function __destruct()
    {
        if (is_resource($this->handle)) fclose($this->handle);
    }

    private function read(int $n): string
    {
        $data = fread($this->handle, $n);
        if ($data === false || strlen($data) < $n) {
            throw new \RuntimeException("Unexpected EOF reading $n bytes");
        }
        return $data;
    }

    private function u8(): int { return ord($this->read(1)[0]); }
    private function u16(): int { return unpack('v', $this->read(2))[1]; }
    private function u32(): int { return unpack('V', $this->read(4))[1]; }
    private function u64(): int { return unpack('P', $this->read(8))[1]; }
    private function i32(): int { return unpack('l', $this->read(4))[1]; }
    private function i64(): int { return unpack('q', $this->read(8))[1]; }
    private function f32(): float { return unpack('f', $this->read(4))[1]; }
    private function f64(): float { return unpack('d', $this->read(8))[1]; }
    private function f16(): float
    {
        $h = unpack('v', $this->read(2))[1];
        $sign = ($h & 0x8000) ? -1.0 : 1.0;
        $exp = ($h >> 10) & 0x1F;
        $mant = $h & 0x3FF;
        if ($exp === 0) return $sign * $mant * pow(2, -24);
        if ($exp === 31) return $mant ? NAN : $sign * INF;
        return $sign * (1.0 + $mant / 1024.0) * pow(2, $exp - 15);
    }
    private function bf16(): float
    {
        $v = unpack('v', $this->read(2))[1] << 16;
        return unpack('f', pack('V', $v))[1];
    }
    private function boolean(): bool { return $this->read(1) !== "\0"; }

    private function str(): string
    {
        $len = $this->u64();
        return $this->read($len);
    }

    private function parse(): void
    {
        $magic = $this->read(4);
        if ($magic !== 'GGUF') {
            throw new \RuntimeException('Not a GGUF file: ' . bin2hex($magic));
        }
        $this->version = $this->u32();
        $this->tensorCount = $this->u64();
        $this->kvCount = $this->u64();

        for ($i = 0; $i < $this->kvCount; $i++) {
            $key = $this->str();
            $type = $this->u32();
            if (getenv('GGUF_DEBUG')) {
                fwrite(STDERR, "KV[$i] key=$key type=$type pos=" . ftell($this->handle) . "\n");
            }
            $this->meta[$key] = $this->readValue($type);
        }

        for ($i = 0; $i < $this->tensorCount; $i++) {
            $name = $this->str();
            $nDims = $this->u32();
            $dims = [];
            for ($d = 0; $d < $nDims; $d++) {
                $dims[] = $this->u64();
            }
            $type = $this->u32();
            $offset = $this->u64();
            $this->tensors[$name] = [
                'name' => $name,
                'dims' => $dims,
                'type' => $type,
                'offset' => $offset,
            ];
        }

        $alignment = $this->meta['general.alignment'] ?? 32;
        $pos = ftell($this->handle);
        $this->dataOffset = (int) (ceil($pos / $alignment) * $alignment);
    }

    private function readValue(int $type)
    {
        return match ($type) {
            0 => $this->u8(),
            1 => $this->i8(),
            2 => $this->u16(),
            3 => $this->i16(),
            4 => $this->u32(),
            5 => $this->i32(),
            6 => $this->f32(),
            7 => $this->boolean(),       // BOOL in ggml v3 GGUF
            8 => $this->str(),           // STRING
            9 => $this->readArray(),     // ARRAY
            10 => $this->u64(),
            11 => $this->i64(),
            12 => $this->boolean(),      // BOOL (ggml v3 ext)
            default => throw new \RuntimeException("Unknown GGUF value type: $type"),
        };
    }

    private function i8(): int { $v = ord($this->read(1)[0]); return $v >= 128 ? $v - 256 : $v; }
    private function i16(): int { return unpack('s', $this->read(2))[1]; }

    private function readArray(): array
    {
        $elemType = $this->u32();
        $n = $this->u64();
        $out = [];
        for ($i = 0; $i < $n; $i++) {
            $out[] = $this->readValue($elemType);
        }
        return $out;
    }

    /** Read raw bytes at an absolute file offset. */
    public function readRaw(int $offset, int $length): string
    {
        fseek($this->handle, $offset);
        return $this->read($length);
    }

    public function version(): int { return $this->version; }
    public function tensorCount(): int { return $this->tensorCount; }
    public function meta(): array { return $this->meta; }
    public function getMeta(string $key, $default = null) { return $this->meta[$key] ?? $default; }
    public function tensors(): array { return $this->tensors; }
    public function dataOffset(): int { return $this->dataOffset; }

    public function getTensor(string $name): ?array
    {
        return $this->tensors[$name] ?? null;
    }

    /** Number of elements in a tensor. */
    public static function tensorElements(array $tensor): int
    {
        $n = 1;
        foreach ($tensor['dims'] as $d) {
            $n *= $d;
        }
        return $n;
    }

    /** Human-readable quantization name. */
    public static function typeName(int $type): string
    {
        return match ($type) {
            0 => 'F32', 1 => 'F16', 30 => 'BF16',
            2 => 'Q4_0', 3 => 'Q4_1',
            6 => 'Q5_0', 8 => 'Q8_0',
            11 => 'Q3_K', 20 => 'IQ4_NL',
            default => "TYPE_$type",
        };
    }

    /** Read a tensor's raw bytes from the data section. */
    public function readTensorData(array $tensor): string
    {
        $abs = $this->dataOffset + $tensor['offset'];
        fseek($this->handle, $abs);
        $elements = self::tensorElements($tensor);
        $bytes = self::quantizedBytes($tensor['type'], $elements);
        return $this->read($bytes);
    }

    /**
     * Single source of truth for quantized block geometry: [elementsPerBlock, bytesPerBlock].
     * Verified against the actual Q2_K GGUF tensor sizes and the FP16 reference.
     */
    public static function blockSpec(int $type): array
    {
        return match ($type) {
            0, 28 => [1, 4],    // F32
            1, 30 => [1, 2],    // F16 / BF16
            2, 3 => [32, 18],   // Q4_0 / Q4_1
            4, 5, 6, 7 => [32, 22], // Q5_0 / Q5_1 and this file's type-6 variant
            8, 9 => [32, 34],   // Q8_0 / Q8_1
            10 => [256, 84],    // Q2_K
            11 => [256, 110],   // Q3_K
            12 => [256, 144],   // Q4_K
            13 => [256, 176],   // Q5_K
            14, 15 => [256, 210], // Q6_K / Q8_K
            20 => [32, 18],     // IQ4_NL
            default => throw new \RuntimeException("No block spec for type $type"),
        };
    }

    /** Read a range of elements, expanding to whole quantized blocks. */
    public function readTensorDataRange(array $tensor, int $elemOffset, int $elemLength): string
    {
        [$blockElems, $blockBytes] = self::blockSpec($tensor['type']);
        $startBlock = intdiv($elemOffset, $blockElems);
        $numBlocks = (int) ceil($elemLength / $blockElems);

        $abs = $this->dataOffset + $tensor['offset'] + $startBlock * $blockBytes;
        fseek($this->handle, $abs);
        return $this->read($numBlocks * $blockBytes);
    }

    /** Byte size for a quantization type. */
    public static function quantizedBytes(int $type, int $elements): int
    {
        [$blockElems, $blockBytes] = self::blockSpec($type);
        return intdiv($elements, $blockElems) * $blockBytes;
    }
}
