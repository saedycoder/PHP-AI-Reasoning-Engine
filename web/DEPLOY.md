# PAI · Qwen 纯 PHP 推理 — 部署说明

## 本次更新（2026-12-08）—— 重要修复

**修复了 PHP-FPM 下后台任务不执行的问题。** 旧版 `api.php` 在返回任务 id 时调用了
`respond()`（内部有 `exit`），导致 `fastcgi_finish_request()` 之后的代码永远不执行，
现象就是页面一直卡在「思考中 · 0 tokens · 0s」。现已改为直接 `echo` 后调用
`fastcgi_finish_request()`，后台生成会真正启动。

同时新增「加载模型中」阶段提示，模型加载（约几十秒）不再表现为卡死。

## 解压即用

直接把 `pai-qwen-web.zip` 上传到站点根目录（或子目录）并在线解压即可。
包内已预置 `runtime/` 目录，无需手动创建或改权限。

上传解压后先访问一次 `api.php?action=env` 自检，再打开首页提问。

## 文件清单

```
index.html                     聊天界面
api.php                        异步推理 API
src/*.php                      纯 PHP 推理引擎（6 个文件）
models/qwen2.5-0.5b-q2_k.gguf  模型权重（396MB）
models/q25-tokenizer.json      tokenizer（6.8MB）
runtime/                       任务状态目录（首次运行自动创建，需可写）
```

## 上传与解压

**方式 A：面板在线上传（可能受上传大小限制）**
1. 登录主机面板 → 网站管理/文件管理
2. 上传 `pai-qwen-web.zip`
3. 在线解压到**子目录**（例如 `qwen/`），避免覆盖现有 PAI 站点根目录
4. 访问 `https://你的域名/qwen/api.php?action=env` 自检

**方式 B：FTP 客户端上传（推荐，396MB 大文件更稳）**
1. 用 FileZilla 等 FTP 客户端连主机
2. 把 `web/` 目录整个上传到站点下的 `qwen/` 子目录
3. 确认 `runtime/` 目录可写（chmod 777，如果面板支持）

## 环境要求

- PHP 8.1+（代码用了 `readonly`、`match` 等语法；本机 8.4 验证通过）
- `memory_limit >= 1G`（api.php 会尝试自行设为 1500M，若被主机禁用需手动在面板设置）
- PHP-FPM（有 `fastcgi_finish_request` 才能真异步；没有则退化为同步，浏览器可能超时）
- 磁盘剩余至少 500MB

自检端点 `api.php?action=env` 会返回：
```json
{
  "php": "8.4.x",
  "memory_limit": "1500M",
  "async_finish": true,
  "model_exists": true,
  "model_size": "395.9MB",
  "tokenizer_exists": true,
  "runtime_writable": true,
  "disk_free": "xxxxMB"
}
```
重点看 `async_finish`、`model_exists`、`runtime_writable` 三项。

## 工作原理（为什么是异步）

纯 PHP 推理约 **65 秒/token**（开启 JIT + 融合 logits 后的本地实测；未开启时可到 80 秒/token 以上），
一次请求生成 4 个 token 需要 5 分钟以上，加上 prompt 预处理通常超过 10 分钟，
必然超过虚拟主机的 `max_execution_time` 和网关超时。

所以 API 设计成：
1. `POST api.php?action=chat` → 立即返回任务 id（借助 `fastcgi_finish_request` 断开 HTTP 连接）
2. 同一个 PHP 进程继续在后台逐 token 生成，每个 token 后把进度写入 `runtime/task_*.json`
3. 前端每 3 秒轮询 `api.php?action=status&id=xxx` 读取进度和结果

如果 `async_finish` 为 false（PHP 内置服务器或某些 CGI 模式），会退化为同步模式，
此时仍会生成，但浏览器需要一直等待，可能被网关 504 截断——这种情况下建议换 PHP-FPM。

## 已知限制

- 速度：约 65 秒/token（已开 JIT + 融合 logits），问题越长（prompt token 多）越慢；9 token 的聊天 prompt 约需 8～10 分钟预处理
- 内存：峰值约 908MB；主机若强制 `memory_limit=128M/256M` 会直接 OOM，无解
- 并发：每个任务独占一个 PHP-FPM 进程数分钟，并发多任务会耗尽进程池
- 量化：Q2_K 有轻微质量损失，但已验证 `The capital of France is → Paris. The`

## 接口示例

```bash
# 环境自检
curl "https://域名/qwen/api.php?action=env"

# 提交任务
curl -X POST "https://域名/qwen/api.php?action=chat" \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Hello","maxTokens":4}'
# => {"id":"a1b2c3...","async":true}

# 轮询状态
curl "https://域名/qwen/api.php?action=status&id=a1b2c3..."
# => {"status":"running","text":"Hello!","tokens":2,"elapsed":165.3}
# => {"status":"done","text":"Hello! How can","tokens":4,"elapsed":320.1,"peakMemoryMB":908}
```

## 若要把 Qwen 放在根目录（覆盖现有 PAI）

不建议。现有 `pai.wyzcvip.cn` 根目录运行的是响应快的小中文模型，
覆盖后普通聊天会变成十几分钟一次。建议用子目录或另一个域名/子域名。
