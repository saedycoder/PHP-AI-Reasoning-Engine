# Qwen 纯 PHP 推理加速方案（实测数据）

当前基线：Q2_K 约 **80 秒/token**，峰值 908MB。瓶颈剖析：
- 矩阵乘法约 45s（纯 PHP 数组循环）
- 全权重反量化 26s（每个 token 把所有权重从 4-bit 解回 float）
- output logits 点积 15s（151936 vocab × 896 hidden；已用融合内核降至约 3s，见方案 1.5）

下面按「性价比 / 可行性」排序，全部有本地实测数据或明确结论。

---

## 方案 1：启用 PHP JIT —— 已验证，2.5~3×，零依赖 ✅

PHP 8.4 自带 `php_opcache.dll`，只是默认没开。开启 tracing JIT 后：

| 测试 | 无 JIT | JIT | 加速 |
|------|--------|-----|------|
| 矩阵乘法微基准 | 51M MAC/s | 150M MAC/s | **2.9×** |
| 完整前向传播 | 86.4 s | 30.7 s | **2.8×** |

数值结果一致（top token 相同），无精度损失。

**用法**：项目根目录已放 `speedup_jit.bat`
```bat
speedup_jit.bat tests\forward_test.php
```
等价于给 php 加这些参数：
```
-d zend_extension=php_opcache.dll
-d opcache.enable_cli=1
-d opcache.jit=tracing
-d opcache.jit_buffer_size=256M
-d opcache.jit_hot_loop=1
-d opcache.jit_hot_func=1
```

**线上主机**：如果面板的 PHP 8.4 开了 opcache/JIT，速度自动受益；
`api.php` 无需改动。若没开，多数主机面板允许在 PHP 配置里打开 opcache。

**预期**：80 s/token → 约 28 s/token。仍慢，但已可用。

---

## 方案 1.5：llama.cpp 式融合 Q8_0 logits —— 已验证并落地，4.85× ✅

llama.cpp 快的关键不是换了矩阵公式，而是**融合内核**：不把量化权重先解成 PHP float 数组，
而是在点积循环里边读 int8 字节、边乘加。

本项目 `output.weight` 是 Q8_0：每 32 个 int8 值共享一个 f16 scale，块长 34 字节。
Qwen2.5-0.5B 的 `hidden = 896 = 32 × 28`，每个 token 正好 28 个完整 Q8_0 块，
所以可以完全避免逐元素的 `intdiv` / 取模，按「token → block → 32 值」直接算。

**实测（JIT，完整 151936 词表）**：

| 实现 | 时间 | 相对 |
|------|------|------|
| 原实现：先 `dequantize()` 成 float 数组，再点积 | 14.614s | 1× |
| 新实现：Q8_0 融合反量化 + 点积 | 3.013s | **4.85×** |

`max |old - new| = 0`，数值完全一致。单块微基准也一致：
普通 PHP 1.86×，JIT 1.41×；完整循环收益更高，因为 JIT 预热后循环被编译，
且不再反复分配/释放 512×896 的 float 数组。

**已修改**：`src/QwenModel.php::outputLogitsChunked()`
- Q8_0 且 hidden 对齐：走融合快路径；
- 其他量化类型或非对齐情况：保留原通用路径。

**收益**：完整 logits 每项约省 11.6s。

**端到端实测**：`tests/generate_test.php`（JIT + 融合 logits）5 token 共 **325.7s**，约 **65 s/token**；
相比原无 JIT 基线 369s / 5 token，仅约 **1.13×**。原因是其余矩阵运算仍占绝大部分，
且这次完整生成没有复现 `forward_test` 的 2.8× JIT 收益。以端到端实测为准。

---

## 方案 2：反量化权重缓存 —— 预计再省 20+s/token

每个 token 都在重新反量化全部权重（26s）。但权重是固定的，只需解一次。
把反量化后的 fp32 权重缓存到磁盘，之后用 `unpack('f*')` 读取。

实测 `unpack('f*')` 速度约 **27M elem/s**，而当前 IQ4_NL 反量化约 13.6M elem/s，
仅这一项约省一半（26s → 13s）。

代价：fp32 缓存约 1.4GB 磁盘，首次生成缓存需几分钟。
实现要点：按张量名缓存成 `runtime/cache/<tensor>.f32`，
`QwenModel::tensor()` 优先读缓存，没有再反量化并写入。

**注意**：PHP 数组内存开销大，不要一次载入全部权重；
仍按当前「逐张量读取 + 用完释放」的方式，只是数据源从 GGUF 变成缓存文件。

---

## 方案 3：FFI + OpenBLAS —— 理论 13×，需要外部库 ⚠️

机器上已有 OpenBLAS DLL（numpy 自带），FFI 扩展也在。基准测试：

| 实现 | 吞吐 | 相对 |
|------|------|------|
| PHP 数组 | 49M MAC/s | 1× |
| PHP + JIT | 150M MAC/s | 3× |
| FFI → OpenBLAS sgemv | 666M MAC/s | **13.5×** |

**但**：本机 scipy 打包的 `libscipy_openblas64_*.dll` 虽然能解析 `cblas_sgemv` 符号，
实际调用返回全 0（疑似 64 位整数接口 / 符号转发问题），未能跑通正确数值。
要落地需要：
1. 下载官方 OpenBLAS 二进制（能正确导出 `cblas_sgemv` 的版本），或
2. Linux 虚拟机上 `apt install libopenblas-dev` + 编译 php-ffi

**线上主机不可用**：共享虚拟主机不允许加载自定义 DLL/扩展，这条路只适合有自己的虚拟机。

**预期**：矩阵部分 45s → 3s，配合 JIT 整体可到 5~10 s/token。

---

## 方案 4：ext-llama PHP 扩展 —— 终极方案，~100×

`rlerdorf/ext-llama`（Rasmus Lerdorf 维护）在 PHP 进程内直接加载 GGUF 推理，
底层就是 llama.cpp（高度优化的 C + SIMD）。

- 速度：接近原生 llama.cpp，0.5B 模型可达 10~50 token/s
- 要求：自己的虚拟机（有 root），编译 llama.cpp + PHP 扩展
- 线上共享主机：不可能（无法装扩展）

这是「想真正实用」的唯一答案，但已经不是纯 PHP 了。

---

## 方案 5：算法层优化（收益有限，但零成本）

- **跳过零值乘加**：当前 `matmul` 已有 `if ($av == 0.0) continue`，量化权重里零不多，收益小
- **output logits 分块调参**：当前 512 token/块，可试 1024/2048 找内存与速度平衡点
- **减少生成 token 数**：`maxTokens` 从 4 降到 2，端到端时间直接减半
- **缩短 prompt**：chat 模板本身 9 个 token，前向需 ~11 分钟；能省则省

---

## 结论与建议

| 场景 | 推荐方案 | 预期速度 |
|------|---------|---------|
| 本机跑纯 PHP（现在就要） | 方案 1 + 方案 1.5 | 实测 ~65 s/token（5 token 共 325.7s） |
| 本机进一步优化 | 方案 1 + 方案 1.5 + 方案 2（缓存） | 需再实测，缓存预计继续下降 |
| 自己的虚拟机，要实用 | 方案 4（ext-llama） | 10~50 token/s |
| 共享虚拟主机 | JIT + 融合 logits；本质仍不适合 | ~65 s/token 起 |

**最立即可做**：开启 `speedup_jit.bat` 的参数；融合 logits 已写进代码，无需额外操作。
