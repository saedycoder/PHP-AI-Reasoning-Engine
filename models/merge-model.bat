@echo off
chcp 65001 >nul
REM 把 Gitee 上的分卷重新合并成完整的 Qwen2.5-0.5B Q2_K GGUF
cd /d "%~dp0..\release-parts"
copy /b qwen2.5-0.5b-q2_k.gguf.part* ..\models\qwen2.5-0.5b-q2_k.gguf
echo merged -^> models\qwen2.5-0.5b-q2_k.gguf
dir ..\models\qwen2.5-0.5b-q2_k.gguf
pause
