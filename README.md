# PHP-AI-Reasoning-Engine

<p align="left">
  <a href="https://www.php.net/" target="_blank"><img alt="PHP-8.4" src="https://img.shields.io/badge/PHP-8.4-blue.svg"></a>
  <a href="https://gitee.com/wvzcvip/PHP-AI-Reasoning-Engine" target="_blank"><img alt="AI-Engine" src="https://img.shields.io/badge/AI-Reasoning_Engine-green.svg"></a>
  <a href="https://huggingface.co/Qwen" target="_blank"><img alt="Model-Qwen2.5" src="https://img.shields.io/badge/Model-Qwen2.5-orange.svg"></a>
  <a href="https://github.com/ggerganov/ggml" target="_blank"><img alt="Format-GGUF" src="https://img.shields.io/badge/Format-GGUF-red.svg"></a>
  <a href="https://gitee.com/wvzcvip/PHP-AI-Reasoning-Engine" target="_blank"><img alt="Gitee Star" src="https://gitee.com/wvzcvip/PHP-AI-Reasoning-Engine/badge/star.svg?theme=dark"></a>
  <a href="https://github.com/saedycoder/PHP-AI-Reasoning-Engine" target="_blank"><img alt="GitHub Star" src="https://img.shields.io/github/stars/saedycoder/PHP-AI-Reasoning-Engine?style=social"></a>
</p>

> **作者手记（GitHub 初版自述，原文保留）**：使用 PHP 无第三方插件的 无Python的 无llama.cpp的 纯代码的 基于PHP8.4的 驱动GGUF的引擎(演示Qwen2.5-0.5B模型)。我们从2024年就开始研究这种程序，但奈何技术有限，2026年AI大强兼的时代，我们终于和DeepSeek一道站在了历史的节点上——近1000个小时的死磕，近200亿token的投喂，几十个日夜的煎熬，我们，真的做到了。至于推理速度——快慢交给未来，但PHP能推大模型这件事，已经是这个时代最离谱的浪漫之一了！

**用纯 PHP，把 Qwen2.5-0.5B 塞进一台十几块钱的虚拟主机。没有 Python，没有 ONNX，没有 llama.cpp，一个扩展都不装。**

> 慢是真的慢，约 65 秒一个 token。能跑也是真的能跑——你看下面这张图，它不是 P 的。

![PAI Qwen 在线运行实拍](docs/images/pai-qwen-live.png)

---

## 先说点人话

这事得从 2024 年说起。

那会儿我们团队就在琢磨一个有点轴的问题：**PHP 到底能不能自己推演语言模型？** 不是调 API，不是exec 个 Python，不是挂个什么扩展——就是最原始的、一个人人都会写的 PHP，配上数组和循环，把 Transformer 从头算一遍。

中间踩的坑能写一本册子：Windows 下 PCRE 不匹配 `\p{L}`，中文被切成乱码；GGUF 的量化类型编号跟标准头文件对不上，解出来全是百万级的天文数字；IQ4_NL 的 nibble 顺序写反了，embedding 和输出层的相似度只有 0.05；Q3_K 的 hmask 按字节偏移读越界，调了整整一晚上……每一个坑都是靠拿官方 FP16 模型当标准答案，一个张量一个张量地对比出来的。

将近三年，到今天，这套东西终于从"能算出个数"变成了"能在浏览器里跟人聊天"。

技术还远谈不上成熟，速度也拿不出手。但它做成了一件以前没人做过的事：**一台最普通的共享虚拟主机，就能部署一个真正的语言模型。**

![开发者自用的国内高防虚拟空间](docs/images/hosting-panel.png)

---

## 它能干什么

- 在浏览器里聊天，问一句 "Hello"，它会回你 "Hello! How can"，虽然是英文，虽然要等几分钟
- 不依赖任何 PHP 扩展（不需要 FFI，不需要 opcache 也能跑，只是会慢一倍）
- 自己解析 GGUF、自己做 BPE、自己反量化、自己算 attention——整条链路没有一行外部代码
- 申请一个任务后立刻返回，后台慢慢算，页面自动轮询进度（PHP-FPM 下）
- 内存峰值 908MB，10GB 空间的主机绰绰有余

说白了：**它是一个能证明"PHP 真的能做这事"的完整实现**，不是一个玩具随机数生成器。

## 它不能干什么（这部分请务必看完）

我们不想把它吹成什么革命性产品，所以把缺点摊开讲：

1. **慢。** 约 65 秒/token，一个问题动辄十几分钟。它不适合客服，不适合聊天室，不适合任何需要即时响应的场景。
2. **吃内存。** 峰值 908MB。主机要是把 `memory_limit` 锁死在 128M/256M，直接 OOM，没得救。
3. **基本不能并发。** 一个任务独占一个 PHP-FPM 进程好几分钟，来两个用户就把进程池吃满了。
4. **模型小、质量有限。** Qwen2.5-0.5B 加上 Q2_K 量化，只会做很简单的对话。别指望它写文章、写代码、做推理。
5. **只做贪心解码。** 没有 temperature、没有 top-p，输出是确定的，也是死板的。
6. **中文体验一般。** tokenizer 本身支持中文，但 0.5B 模型的中文能力就那样，本仓库的演示以英文为主。
7. **需要 PHP 8.1+ 和 PHP-FPM。** 没有 `fastcgi_finish_request` 就会退化成同步请求，浏览器很可能被网关 504 掐掉。
8. **Q2_K 有精度损失。** 我们验证过输出正确，但别拿它当原版模型用。
9. **不适合生产环境。** 它是个技术验证 + 学习项目。真要上生产，请用 llama.cpp 或 ext-llama。

如果你能接受上面全部九条，那它会是一个很有意思的玩具。

---

## 快速开始

```bash
# GitHub
git clone https://github.com/saedycoder/PHP-AI-Reasoning-Engine.git
# 或者 Gitee
git clone https://gitee.com/wvzcvip/PHP-AI-Reasoning-Engine.git

cd PHP-AI-Reasoning-Engine
```

> **模型去哪了？** Gitee 免费版单文件上限 50MB，装不下 396MB 的 GGUF，所以模型被拆成了
> 9 个分卷放在 `release-parts/` 里。先合并再部署：
>
> ```bash
> # Linux / Mac
> bash models/merge-model.sh
> # Windows：双击 models/merge-model.bat
> ```
>
> 合并后得到 `models/qwen2.5-0.5b-q2_k.gguf`（396MB），并用 `release-parts/SHA256SUMS.txt` 校验完整性。

把整个目录上传到虚拟主机（比如放到 `qwen/` 子目录），解压，然后访问：

```
https://你的域名/qwen/api.php?action=env
```

看到 `async_finish: true`、`model_exists: true`、`runtime_writable: true` 三项都是 true，就可以打开首页提问了。

详细步骤看 [`web/DEPLOY.md`](web/DEPLOY.md)。

本地也能跑：

```bash
php -S 127.0.0.1:8899 -t web
```

打开 `http://127.0.0.1:8899/`。想快一点就开 JIT：

```bash
speedup_jit.bat tests/generate_test.php
```

---

## 关于主机和域名（真诚推荐）

这个项目从一开始就定了一个目标：**在廉价虚拟主机上跑通**。所以我们专门挑了国内高防虚拟空间来测，就是上面截图里那个——开发者本人自己买的就是这家，线上演示站 pai.wyzcvip.cn 也挂在同类环境上。

如果你想自己搭一个玩：

- **虚拟主机**：https://moebun.com/aff/TXCQDARI
  我们用的就是这类国内高防空间，十几块钱一年，10GB 空间、能切 PHP 8.4、有面板在线解压，正好够放下 396MB 的模型。

- **域名注册**：https://www.bt.cn/new/domain-register.html
  宝塔的域名注册入口，备案和解析都比较省事。

- **不想花钱买域名**：可以去可乐云之类的二级域名分发网站租一个免费的二级域名，指向主机 IP 就能访问，做实验完全够用。

再次说明：这不是什么"最佳实践"，只是我们实测过的、成本最低的玩法。

---

## 技术细节（给想看的人）

### 仓库结构

```
src/         纯 PHP 推理引擎（7 个文件）
web/         亮色 Web 界面 + 异步 API + 部署说明
models/      Qwen2.5-0.5B Q2_K GGUF（396MB）+ tokenizer（6.8MB）
tests/       一堆验证脚本，从 tokenizer 到全张量对比
docs/images/ 本文用的两张截图
```

### 组件清单

| 组件 | 文件 | 验证情况 |
|------|------|---------|
| BPE Tokenizer | `src/BpeTokenizer.php` | 12/12 编解码可逆，`hello`=14990 与官方一致 |
| Tensor + 矩阵乘法 | `src/Tensor.php` | 单元测试通过 |
| RMSNorm / RoPE / GQA / SwiGLU | `src/ModernLayers.php` | 10/10 数值测试通过 |
| GGUF 解析器 | `src/GgufLoader.php` | 291 张量、24 层、14 Q 头/2 KV 头 |
| 反量化器 | `src/Dequantizer.php` | F32/F16/Q8_0/IQ4_NL/Q5_0/Q3_K 全部以 FP16 为参考逐张量验证 |
| 推理引擎 | `src/QwenModel.php` | FP16 与 Q2_K 均跑通 24 层前向 |

### 几个真正卡过我们的坑

**1. 量化块布局**
这个 Q2_K 文件的实测类型编号：`0`=F32, `1`=F16, `6`=Q5_0, `8`=Q8_0, `11`=Q3_K, `20`=IQ4_NL。

- IQ4_NL：前 16 个值取低 nibble，后 16 个取高 nibble，**不是交错**
- Q5_0：同样分组输出，不是参考实现的交错顺序
- Q3_K：hmask 共 32 字节，前 128 个值用 bit plane 0..3，后 128 个用 bit plane 4..7

`tests/full_compare.php` 遍历全部 291 个张量，`cos < 0.95` 的数量为 **0**。

**2. 权重布局**
ggml 的 `ne[0]` 是连续维度。`token_embd.weight` / `output.weight` 里，token `v` 的向量是 `data[v*hidden+h]`，不是 `data[h*vocab+v]`。用 FP16 当参考，正确布局相似度 0.997，错的只有 0.01。

**3. 特殊 token 必须在预分词之前提取**
`<|im_start|>` 要是先过 GPT-2 预分词会被拆成 7 个普通 token。改成长匹配优先扫描后，151643/151644/151645 都对了。

**4. llama.cpp 式的融合内核**
`output.weight` 是 Q8_0，每 32 个 int8 共享一个 f16 scale。既然 hidden=896=32×28，就可以按「token → block → 32 值」直接边解码边乘加，不生成中间 float 数组。JIT 下完整词表 logits 从 14.614s 降到 3.013s，**4.85×**，且 `max |old-new| = 0`。详见 [`SPEEDUP.md`](SPEEDUP.md)。

### 端到端验证

```
裸完成:  The capital of France is  →  "  Paris.  The"
Chat:    <|im_start|>user / Hi / <|im_end|> / <|im_start|>assistant
         → "Hello! How can"
```

### 性能

| 配置 | 单 token | 峰值内存 |
|------|---------|---------|
| Q2_K 无 JIT | ~80 秒 | 908 MB |
| FP16 | ~150 秒 | 900 MB |
| Q2_K + JIT + 融合 logits | ~65 秒 | 908 MB |

---

## 最后

如果你只是想用语言模型，请出门左转找 llama.cpp，它比我们快几个数量级。

如果你想知道**一个语言模型到底是怎么一回事**，或者想证明"我大 PHP 也能跑 LLM"——那欢迎来翻代码、提 issue、骂我们写得丑。这个仓库从 2024 年做到今天，将近三年，全部摊开给你看。

技术还嫩，路还长。

可以加群讨论讨论：<br>
<img src="https://foruda.gitee.com/images/1796693297479133018/6bc0690d_13620849.jpeg" width="300" />

---

## 许可

- 项目代码：MIT
- Qwen2.5 模型权重：遵循阿里云 Qwen 模型的原始许可，见 [Qwen 官方仓库](https://github.com/QwenLM/Qwen2.5)
