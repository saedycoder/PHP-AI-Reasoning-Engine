<?php

declare(strict_types=1);

namespace PhpLlm;

/**
 * Byte-level BPE tokenizer in pure PHP.
 *
 * Reads a HuggingFace tokenizer.json (BPE model + ByteLevel pre-tokenizer)
 * and encodes/decodes without external libraries. The GPT-2 pre-tokenizer
 * regex is implemented as a manual UTF-8 character scanner because some PHP
 * builds ship a PCRE without Unicode property (\p{L}) support.
 */
final class BpeTokenizer
{
    /** @var array<string, int> */
    private array $vocab = [];

    /** @var array<int, string> */
    private array $idToToken = [];

    /** @var array<string, int> "left\0right" => rank */
    private array $mergeRanks = [];

    /** @var array<int, string> byte value => unicode char */
    private array $byteToChar = [];

    /** @var array<string, int> unicode char => byte value */
    private array $charToByte = [];

    /** @var array<string, int> */
    private array $addedTokens = [];

    /** @var array<int, string> */
    private array $idToAdded = [];

    private int $bosId = 151643;
    private int $eosId = 151645;

    private function __construct() {}

    public static function fromFile(string $path): self
    {
        $data = json_decode((string) file_get_contents($path), true, 512, JSON_THROW_ON_ERROR);
        $t = new self();
        $t->buildByteAlphabet();

        foreach ($data['model']['vocab'] as $token => $id) {
            $t->vocab[$token] = $id;
            $t->idToToken[$id] = $token;
        }

        $rank = 0;
        foreach ($data['model']['merges'] as $merge) {
            $parts = is_array($merge) ? $merge : explode(' ', $merge, 2);
            if (count($parts) === 2) {
                $t->mergeRanks[$parts[0] . "\0" . $parts[1]] = $rank++;
            }
        }

        foreach ($data['added_tokens'] ?? [] as $spec) {
            if (($spec['special'] ?? false) && isset($spec['content'], $spec['id'])) {
                $t->addedTokens[$spec['content']] = $spec['id'];
                $t->idToAdded[$spec['id']] = $spec['content'];
            }
        }

        $cfgPath = dirname($path) . '/tokenizer_config.json';
        if (!file_exists($cfgPath)) {
            $cfgPath = preg_replace('/(tokenizer)\.json$/', '$1_config.json', $path);
        }
        if ($cfgPath && file_exists($cfgPath)) {
            $cfg = json_decode((string) file_get_contents($cfgPath), true);
            if (isset($cfg['bos_token']['id'])) {
                $t->bosId = (int) $cfg['bos_token']['id'];
            } elseif (isset($cfg['bos_token'])) {
                $id = $t->tokenToId((string) $cfg['bos_token']);
                if ($id !== null) $t->bosId = $id;
            }
            if (isset($cfg['eos_token']['id'])) {
                $t->eosId = (int) $cfg['eos_token']['id'];
            } elseif (isset($cfg['eos_token'])) {
                $id = $t->tokenToId((string) $cfg['eos_token']);
                if ($id !== null) $t->eosId = $id;
            }
        }

        return $t;
    }

    private function buildByteAlphabet(): void
    {
        // GPT-2 byte-to-unicode table:
        // printable ASCII (33-126, 161-172, 174-255) maps to itself;
        // the remaining 68 bytes map to U+0100, U+0101, ... in byte order.
        $printable = [];
        for ($i = 33; $i <= 126; $i++) { $printable[] = $i; }
        for ($i = 161; $i <= 172; $i++) { $printable[] = $i; }
        for ($i = 174; $i <= 255; $i++) { $printable[] = $i; }
        foreach ($printable as $b) {
            $this->byteToChar[$b] = mb_chr($b, 'UTF-8');
        }
        $n = 0;
        for ($b = 0; $b <= 255; $b++) {
            if (isset($this->byteToChar[$b])) continue;
            $this->byteToChar[$b] = mb_chr(0x100 + $n, 'UTF-8');
            $n++;
        }
        $this->charToByte = array_flip($this->byteToChar);
    }

    /** Manual UTF-8 code point split (no mbstring dependency for iteration). */
    public static function chars(string $text): array
    {
        $out = [];
        $len = strlen($text);
        for ($i = 0; $i < $len;) {
            $b = ord($text[$i]);
            if ($b < 0x80) { $n = 1; }
            elseif (($b & 0xE0) === 0xC0) { $n = 2; }
            elseif (($b & 0xF0) === 0xE0) { $n = 3; }
            elseif (($b & 0xF8) === 0xF0) { $n = 4; }
            else { $n = 1; }
            $out[] = substr($text, $i, $n);
            $i += $n;
        }
        return $out;
    }

    private static function isLetter(string $ch): bool
    {
        $cp = self::codepoint($ch);
        if ($cp < 128) {
            return ($cp >= 65 && $cp <= 90) || ($cp >= 97 && $cp <= 122);
        }
        return ($cp >= 0x00C0 && $cp <= 0x02FF)
            || ($cp >= 0x0370 && $cp <= 0x1FFF)
            || ($cp >= 0x2C00 && $cp <= 0xD7FF)
            || ($cp >= 0xF900 && $cp <= 0xFDCF)
            || ($cp >= 0xFDF0 && $cp <= 0xFFEF)
            || ($cp >= 0x10000 && $cp <= 0x1FFFD);
    }

    private static function isDigit(string $ch): bool
    {
        $cp = self::codepoint($ch);
        return $cp >= 48 && $cp <= 57;
    }

    private static function isSpace(string $ch): bool
    {
        return $ch === ' ' || $ch === "\t" || $ch === "\n" || $ch === "\r" || $ch === "\v" || $ch === "\f";
    }

    private static function codepoint(string $ch): int
    {
        $b = ord($ch[0]);
        if ($b < 0x80) return $b;
        if (($b & 0xE0) === 0xC0) return (($b & 0x1F) << 6) | (ord($ch[1]) & 0x3F);
        if (($b & 0xF0) === 0xE0) return (($b & 0x0F) << 12) | ((ord($ch[1]) & 0x3F) << 6) | (ord($ch[2]) & 0x3F);
        if (($b & 0xF8) === 0xF0) return (($b & 0x07) << 18) | ((ord($ch[1]) & 0x3F) << 12) | ((ord($ch[2]) & 0x3F) << 6) | (ord($ch[3]) & 0x3F);
        return $b;
    }

    /**
     * GPT-2 pre-tokenizer, implemented with a manual scan.
     * Equivalent to: 's|'t|'re|'ve|'m|'ll|'d | 【optional non-letter]letters+ | numbers | optional-space+punct | whitespace sequences
     */
    public static function preTokenize(string $text): array
    {
        $chars = self::chars($text);
        $count = count($chars);
        $out = [];
        $i = 0;
        $contractions = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"];

        while ($i < $count) {
            $matched = false;
            $lower = strtolower($chars[$i]);
            foreach ($contractions as $c) {
                $clen = strlen($c);
                if ($i + $clen <= $count && strtolower(implode('', array_slice($chars, $i, $clen))) === $c) {
                    $out[] = implode('', array_slice($chars, $i, $clen));
                    $i += $clen;
                    $matched = true;
                    break;
                }
            }
            if ($matched) continue;

            if (self::isSpace($chars[$i])) {
                $buf = '';
                while ($i < $count && self::isSpace($chars[$i])) { $buf .= $chars[$i]; $i++; }
                $out[] = $buf;
                continue;
            }

            if (self::isDigit($chars[$i])) {
                $buf = '';
                while ($i < $count && self::isDigit($chars[$i])) { $buf .= $chars[$i]; $i++; }
                $out[] = $buf;
                continue;
            }

            if (self::isLetter($chars[$i])) {
                $buf = '';
                while ($i < $count && self::isLetter($chars[$i])) { $buf .= $chars[$i]; $i++; }
                $out[] = $buf;
                continue;
            }

            $buf = $chars[$i];
            $i++;
            $out[] = $buf;
        }

        return $out;
    }

    /**
     * Split text around added/special tokens using longest-match-first.
     * Must run BEFORE pre-tokenization: the GPT-2 style splitter would
     * otherwise break "<|im_start|>" into ordinary pieces.
     *
     * @return array<int, array{0:string, 1:bool}> [chunk, isSpecial]
     */
    private function splitAddedTokens(string $text): array
    {
        if ($this->addedTokens === []) return [[$text, false]];

        static $sorted = null;
        if ($sorted === null) {
            $sorted = array_keys($this->addedTokens);
            usort($sorted, fn (string $a, string $b): int => strlen($b) <=> strlen($a));
        }

        $out = [];
        $buf = '';
        $i = 0;
        $len = strlen($text);
        while ($i < $len) {
            $matched = null;
            foreach ($sorted as $token) {
                if (substr_compare($text, $token, $i, strlen($token)) === 0) {
                    $matched = $token;
                    break;
                }
            }
            if ($matched !== null) {
                if ($buf !== '') { $out[] = [$buf, false]; $buf = ''; }
                $out[] = [$matched, true];
                $i += strlen($matched);
            } else {
                $buf .= $text[$i];
                $i++;
            }
        }
        if ($buf !== '') $out[] = [$buf, false];
        return $out;
    }

    public function encode(string $text, bool $addSpecialTokens = false): array
    {
        $ids = [];
        if ($addSpecialTokens) {
            $ids[] = $this->bosId;
        }

        foreach ($this->splitAddedTokens($text) as [$chunk, $isSpecial]) {
            if ($isSpecial) {
                $ids[] = $this->addedTokens[$chunk];
                continue;
            }
            foreach (self::preTokenize($chunk) as $piece) {
                foreach ($this->encodeChunk($piece) as $id) {
                    $ids[] = $id;
                }
            }
        }

        if ($addSpecialTokens) {
            $ids[] = $this->eosId;
        }

        return $ids;
    }

    private function encodeChunk(string $chunk): array
    {
        // Byte-level: convert text to UTF-8 bytes, map each byte to its
        // alphabet character, then BPE-merge those characters.
        $pieces = [];
        $len = strlen($chunk);
        for ($i = 0; $i < $len; $i++) {
            $pieces[] = $this->byteToChar[ord($chunk[$i])];
        }

        while (count($pieces) > 1) {
            $bestRank = PHP_INT_MAX;
            $bestIndex = -1;
            for ($i = 0; $i < count($pieces) - 1; $i++) {
                $rank = $this->mergeRanks[$pieces[$i] . "\0" . $pieces[$i + 1]] ?? PHP_INT_MAX;
                if ($rank < $bestRank) {
                    $bestRank = $rank;
                    $bestIndex = $i;
                }
            }
            if ($bestIndex < 0) break;
            $pieces[$bestIndex] .= $pieces[$bestIndex + 1];
            array_splice($pieces, $bestIndex + 1, 1);
        }

        $ids = [];
        foreach ($pieces as $piece) {
            if (isset($this->vocab[$piece])) {
                $ids[] = $this->vocab[$piece];
            } else {
                foreach (self::chars($piece) as $ch) {
                    if (isset($this->vocab[$ch])) {
                        $ids[] = $this->vocab[$ch];
                    } elseif (isset($this->charToByte[$ch])) {
                        $byte = $this->charToByte[$ch];
                        $id = $this->vocab[$this->byteToChar[$byte]] ?? null;
                        if ($id !== null) $ids[] = $id;
                    }
                }
            }
        }

        return $ids;
    }

    public function decode(array $ids, bool $skipSpecialTokens = true): string
    {
        $out = '';
        foreach ($ids as $id) {
            if ($skipSpecialTokens && isset($this->idToAdded[$id])) continue;
            $out .= $this->idToToken[$id] ?? ($this->idToAdded[$id] ?? '');
        }

        $bytes = '';
        foreach (self::chars($out) as $ch) {
            if (isset($this->charToByte[$ch])) {
                $bytes .= chr($this->charToByte[$ch]);
            } else {
                $bytes .= $ch;
            }
        }

        return $bytes;
    }

    public function vocabularySize(): int
    {
        return count($this->vocab) + count($this->addedTokens);
    }

    public function tokenToId(string $token): ?int
    {
        return $this->vocab[$token] ?? $this->addedTokens[$token] ?? null;
    }

    public function idToToken(int $id): string
    {
        return $this->idToToken[$id] ?? $this->idToAdded[$id] ?? '';
    }
}
