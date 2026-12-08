@echo off
REM 用 JIT 跑 Qwen 推理（纯 PHP，零依赖，提速约 2.5-3 倍）
REM 用法: speedup_jit.bat tests\forward_test.php
set PHP="C:\Users\wsq\AppData\Local\Microsoft\WinGet\Packages\PHP.PHP.8.4_Microsoft.Winget.Source_8wekyb3d8bbwe\php.exe"
%PHP% ^
  -d memory_limit=3G ^
  -d zend_extension=php_opcache.dll ^
  -d opcache.enable_cli=1 ^
  -d opcache.jit=tracing ^
  -d opcache.jit_buffer_size=256M ^
  -d opcache.jit_hot_loop=1 ^
  -d opcache.jit_hot_func=1 ^
  %*
