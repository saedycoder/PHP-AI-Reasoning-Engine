<?php

declare(strict_types=1);

namespace PhpLlm;

/**
 * GGML quantization dequantizers, pure PHP.
 * Converts quantized byte blocks back into float arrays.
 */
final class Dequantizer
{
    public static function f16ToFloat(int $h): float
    {
        $sign = ($h & 0x8000) ? -1.0 : 1.0;
        $exp = ($h >> 10) & 0x1F;
        $mant = $h & 0x3FF;
        if ($exp === 0) return $sign * $mant * pow(2, -24);
        if ($exp === 31) return $mant ? NAN : $sign * INF;
        return $sign * (1.0 + $mant / 1024.0) * pow(2, $exp - 15);
    }

    private static function yi8(string $s, int $i): int
    {
        $v = ord($s[$i]);
        return $v >= 128 ? $v - 256 : $v;
    }

    private static function u16(string $s, int $i): int
    {
        return ord($s[$i]) | (ord($s[$i + 1]) << 8);
    }

    /** Q8_0: per-32 f16 scale + 32 int8 values (34 bytes per block). */
    public static function q8_0(string $data, int $elements): array
    {
        $out = [];
        $blocks = intdiv($elements, 32);
        for ($b = 0; $b < $blocks; $b++) {
            $off = $b * 34;
            $scale = self::f16ToFloat(self::u16($data, $off));
            for ($i = 0; $i < 32; $i++) {
                $out[] = self::yi8($data, $off + 2 + $i) * $scale;
            }
        }
        return $out;
    }

    /** F16: 2 bytes per value. */
    public static function f16(string $data, int $elements): array
    {
        $out = [];
        for ($i = 0; $i < $elements; $i++) {
            $out[] = self::f16ToFloat(self::u16($data, $i * 2));
        }
        return $out;
    }

    /** F32: 4 bytes per value. */
    public static function f32(string $data, int $elements): array
    {
        $out = [];
        for ($i = 0; $i < $elements; $i++) {
            $out[] = unpack('f', substr($data, $i * 4, 4))[1];
        }
        return $out;
    }

    /**
     * Q2_K: 256 values per 84-byte block.
     * Layout: d(f16), dmin(f16), scales[16], qs[64].
     * Port of ggml dequantize_row_q2_K (ggml-quants.c).
     */
    public static function q2K(string $data, int $elements): array
    {
        $out = [];
        $blocks = intdiv($elements, 256);
        for ($b = 0; $b < $blocks; $b++) {
            $base = $b * 84;
            $d = self::f16ToFloat(self::u16($data, $base));
            $dmin = self::f16ToFloat(self::u16($data, $base + 2));
            $scalesOff = $base + 4;
            $qsOff = $base + 20;
            $is = 0;

            for ($n = 0; $n < 256; $n += 128) {
                $shift = 0;
                for ($j = 0; $j < 4; $j++) {
                    $qOff = $qsOff + intdiv($n, 128) * 32;

                    $sc = ord($data[$scalesOff + $is++]);
                    $dl = $d * ($sc & 0x0F);
                    $ml = $dmin * ($sc >> 4);
                    for ($l = 0; $l < 16; $l++) {
                        $v = (ord($data[$qOff + $l]) >> $shift) & 0x03;
                        if ($v >= 2) $v -= 4;
                        $out[] = $dl * $v - $ml;
                    }

                    $sc = ord($data[$scalesOff + $is++]);
                    $dl = $d * ($sc & 0x0F);
                    $ml = $dmin * ($sc >> 4);
                    for ($l = 0; $l < 16; $l++) {
                        $v = (ord($data[$qOff + 16 + $l]) >> $shift) & 0x03;
                        if ($v >= 2) $v -= 4;
                        $out[] = $dl * $v - $ml;
                    }

                    $shift += 2;
                }
            }
        }
        return $out;
    }

    /** Q4_K: 256 values per 144-byte block. Port of ggml dequantize_row_q4_K. */
    public static function q4K(string $data, int $elements): array
    {
        $out = [];
        $blocks = intdiv($elements, 256);
        for ($b = 0; $b < $blocks; $b++) {
            $base = $b * 144;
            $d = self::f16ToFloat(self::u16($data, $base));
            $dmin = self::f16ToFloat(self::u16($data, $base + 2));
            $scales = $base + 4;
            $qs = $base + 16;
            $is = 0;

            for ($j = 0; $j < 256; $j += 64) {
                [$sc, $m] = self::getScaleMinK4($is + 0, $data, $scales);
                $d1 = $d * $sc;
                $m1 = $dmin * $m;
                [$sc, $m] = self::getScaleMinK4($is + 1, $data, $scales);
                $d2 = $d * $sc;
                $m2 = $dmin * $m;

                for ($l = 0; $l < 32; $l++) {
                    $out[] = $d1 * (ord($data[$qs + $l]) & 0x0F) - $m1;
                }
                for ($l = 0; $l < 32; $l++) {
                    $out[] = $d2 * (ord($data[$qs + $l]) >> 4) - $m2;
                }
                $qs += 32;
                $is += 2;
            }
        }
        return $out;
    }

    private static function getScaleMinK4(int $j, string $data, int $base): array
    {
        if ($j < 4) {
            $d = ord($data[$base + $j]) & 0x3F;
            $m = ord($data[$base + $j + 4]) & 0x3F;
        } else {
            $d = (ord($data[$base + $j + 4]) & 0x0F) | ((ord($data[$base + $j - 4]) >> 6) << 4);
            $m = (ord($data[$base + $j + 4]) >> 4) | ((ord($data[$base + $j]) >> 6) << 4);
        }
        return [$d, $m];
    }

    /** Q5_K: 256 values per 176-byte block. */
    public static function q5K(string $data, int $elements): array
    {
        $out = [];
        $blocks = intdiv($elements, 256);
        for ($b = 0; $b < $blocks; $b++) {
            $base = $b * 176;
            $d = self::f16ToFloat(self::u16($data, $base));
            $dmin = self::f16ToFloat(self::u16($data, $base + 2));
            $scales = $base + 4;
            $qh = $base + 16;
            $ql = $base + 48;
            $is = 0;
            $u1 = 1; $u2 = 2;

            for ($j = 0; $j < 256; $j += 64) {
                [$sc, $m] = self::getScaleMinK4($is + 0, $data, $scales);
                $d1 = $d * $sc; $m1 = $dmin * $m;
                [$sc, $m] = self::getScaleMinK4($is + 1, $data, $scales);
                $d2 = $d * $sc; $m2 = $dmin * $m;

                for ($l = 0; $l < 32; $l++) {
                    $v = (ord($data[$ql + $l]) & 0x0F) + ((ord($data[$qh + $l]) & $u1) ? 16 : 0);
                    $out[] = $d1 * $v - $m1;
                }
                for ($l = 0; $l < 32; $l++) {
                    $v = (ord($data[$ql + $l]) >> 4) + ((ord($data[$qh + $l]) & $u2) ? 16 : 0);
                    $out[] = $d2 * $v - $m2;
                }
                $ql += 32;
                $is += 2;
                $u1 <<= 2; $u2 <<= 2;
            }
        }
        return $out;
    }

    /** Q3_K: 256 values per 110-byte block. Layout: hmask[32], qs[64], scales[12], d(f16). */
    public static function q3K(string $data, int $elements): array
    {
        $out = [];
        $blocks = intdiv($elements, 256);
        for ($b = 0; $b < $blocks; $b++) {
            $base = $b * 110;
            $hmask = $base;
            $qs = $base + 32;
            $scaleBytes = $base + 96;
            $d = self::f16ToFloat(self::u16($data, $base + 108));

            // Unpack 16 signed scales: ggml packs 12 bytes into 4 uint32,
            // then bit-shuffles to recover 16 int8 values (each minus 32).
            $raw = array_fill(0, 16, 0);
            for ($i = 0; $i < 12; $i++) $raw[$i] = ord($data[$scaleBytes + $i]);
            $aux = [];
            for ($k = 0; $k < 4; $k++) {
                $aux[$k] = $raw[$k * 4] | ($raw[$k * 4 + 1] << 8)
                    | ($raw[$k * 4 + 2] << 16) | ($raw[$k * 4 + 3] << 24);
            }
            $kmask1 = 0x03030303;
            $kmask2 = 0x0f0f0f0f;
            $tmp = $aux[2];
            $new2 = (($aux[0] >> 4) & $kmask2) | ((($tmp >> 4) & $kmask1) << 4);
            $new3 = (($aux[1] >> 4) & $kmask2) | ((($tmp >> 6) & $kmask1) << 4);
            $new0 = ($aux[0] & $kmask2) | ((($tmp >> 0) & $kmask1) << 4);
            $new1 = ($aux[1] & $kmask2) | ((($tmp >> 2) & $kmask1) << 4);
            $aux = [$new0, $new1, $new2, $new3];
            $scales = [];
            for ($k = 0; $k < 4; $k++) {
                for ($byte = 0; $byte < 4; $byte++) {
                    $scales[] = (($aux[$k] >> ($byte * 8)) & 0xFF) - 32;
                }
            }

            $is = 0;
            $m = 1;
            for ($n = 0; $n < 256; $n += 128) {
                $shift = 0;
                    $blockOff = intdiv($n, 128) * 32;
                    // hmask is 32 bytes = 256 bits, one bit per element.
                    // The first 128 values use bit planes 0..3, the second
                    // 128 use bit planes 4..7 of the SAME 32 bytes.
                    $bitBase = $n >= 128 ? 4 : 0;
                    for ($j = 0; $j < 4; $j++) {
                        $dl = $d * $scales[$is++];
                        $qOff = $qs + $blockOff;
                        $mask = 1 << ($bitBase + $j);
                        for ($l = 0; $l < 16; $l++) {
                            $v = ((ord($data[$qOff + $l]) >> $shift) & 0x03) - ((ord($data[$hmask + $l]) & $mask) ? 0 : 4);
                            $out[] = $dl * $v;
                        }
                        $dl = $d * $scales[$is++];
                        for ($l = 0; $l < 16; $l++) {
                            $v = ((ord($data[$qOff + 16 + $l]) >> $shift) & 0x03) - ((ord($data[$hmask + 16 + $l]) & $mask) ? 0 : 4);
                            $out[] = $dl * $v;
                        }
                        $shift += 2;
                    }
            }
        }
        return $out;
    }

    /** IQ4_NL values table (ggml-common.h). */
    private const IQ4NL_VALUES = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

    /**
     * IQ4_NL (type 20): 32 values per 18-byte block, d(f16) + qs[16].
     * Non-linear 4-bit quantization using a fixed value table.
     */
    public static function iq4nl(string $data, int $elements): array
    {
        $out = [];
        $blocks = intdiv($elements, 32);
        for ($b = 0; $b < $blocks; $b++) {
            $base = $b * 18;
            $d = self::f16ToFloat(self::u16($data, $base));
            // ggml dequantize_row_iq4_nl_ref: the first 16 outputs come from
            // the low nibbles of qs[0..15], the next 16 from the high nibbles.
            // It is NOT interleaved (low, high, low, high, ...).
            $chunk = array_fill(0, 32, 0.0);
            for ($j = 0; $j < 16; $j++) {
                $q = ord($data[$base + 2 + $j]);
                $chunk[$j] = $d * self::IQ4NL_VALUES[$q & 0x0F];
                $chunk[$j + 16] = $d * self::IQ4NL_VALUES[$q >> 4];
            }
            foreach ($chunk as $v) {
                $out[] = $v;
            }
        }
        return $out;
    }

    /** Q5_0 (type 6): 32 values per 22-byte block: d(f16) + qh(u32) + qs[16]. */
    public static function q5_0(string $data, int $elements): array
    {
        $out = [];
        $blocks = intdiv($elements, 32);
        for ($b = 0; $b < $blocks; $b++) {
            $base = $b * 22;
            $d = self::f16ToFloat(self::u16($data, $base));
            $qh = unpack('V', substr($data, $base + 2, 4))[1];
            $qs = $base + 6;
            // This file's Q5_0 variant stores the low nibbles of qs[0..15]
            // first and the high nibbles second (grouped), NOT interleaved.
            $chunk = array_fill(0, 32, 0.0);
            for ($j = 0; $j < 16; $j++) {
                $xh0 = (($qh >> ($j + 0)) << 4) & 0x10;
                $xh1 = (($qh >> ($j + 12))) & 0x10;
                $q = ord($data[$qs + $j]);
                $chunk[$j] = (($q & 0x0F) | $xh0) - 16;
                $chunk[$j + 16] = (($q >> 4) | $xh1) - 16;
            }
            foreach ($chunk as $v) {
                $out[] = $d * $v;
            }
        }
        return $out;
    }

    /** Dispatch by GGML type (standard ggml.h enum). */
    public static function dequantize(string $data, int $type, int $elements): array
    {
        return match ($type) {
            0 => self::f32($data, $elements),
            1 => self::f16($data, $elements),
            6 => self::q5_0($data, $elements),
            8 => self::q8_0($data, $elements),
            10 => self::q2K($data, $elements),
            11 => self::q3K($data, $elements),
            12 => self::q4K($data, $elements),
            13 => self::q5K($data, $elements),
            20 => self::iq4nl($data, $elements),
            default => throw new \RuntimeException("Dequantize not implemented for type $type"),
        };
    }
}
