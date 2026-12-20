# Hygon DCU Z100L (gfx906) — llama.cpp + <MAIN_MODEL> 部署手册

> DTK <DTK_VERSION> (HIP 7.2, Clang 17) | llama.cpp b13186 (d3178706c) | 2026-12-11

---

## 一、必需补丁

### 1.1 norm.cu — block_size 1024→256

gfx906 硬件上限 256 threads/block。全文件 ~8 处 `block_size = 1024` 改为 `256`。

### 1.2 mmvf.cu — max_block_size 128

warp_size=64 时 mul_mat_vec_f 模板不能实例化 >128：

```cpp
int64_t max_block_size  = 256;
#if defined(GGML_USE_HIP)
    if (warp_size == 64) {
        max_block_size  = 128;
    } else
#endif
```

kernel 声明加 `__launch_bounds__(block_size, 1)`。

### 1.3 mmvq.cu — 4 warps 固定

```cpp
__launch_bounds__(4*ggml_cuda_get_physical_warp_size(), 1)
```

### 1.4 quantize.cu

```cpp
__launch_bounds__(512, 1)  // 8 warps × 64 = 512
```

### 1.5 argsort.cu / top-k-mask.cu / reduce_rows.cuh

各添加缺失的 `__launch_bounds__` 声明。

### 1.6 argmax.cu — warp 归约修复

未用 lane 污染归约结果：

- `max_warps = 256 / WARP_SIZE` (=4)
- `__launch_bounds__(256, 1)`
- 跨 warp 二次归约
- 未用 lane 初始化 `-INFINITY`

### 1.7 getrows.cu / getrows.cuh / set-rows.cu / add-id.cu — MoE 边界守卫

MoE expert id / MTP nextn 层越界导致 VMFault，添加 `nrows_src` / `ne1_dst` / `ne11_max` 边界检查。

### 1.8 speculative.cpp — dev_rows = false

```cpp
bool dev_rows = false;  // gfx906 device rows VMFault
```

### 1.9 common.cuh — v_dot2 和 warp_reduce 保持原始（不禁用）

> 之前为"修复非确定性"禁用了 v_dot2 和 warp_reduce DPP，实际根因是 HIP Graphs（见下），这两个补丁已移除，恢复后 +15 t/s 且确定性不变。

### 1.10 llama-mmap.cpp — MADV_POPULATE_READ (<MAIN_MODEL> PLE 专用)

PLE 预取 page-contention crash 修复，<ALT_MODEL_1>/<ALT_MODEL_2> 不需要但无害。

### 1.11 KV 隔离 / 服务稳定 (5 文件)

`llama-context.cpp`, `server-context.cpp`, `server-slot-sched.cpp/.h`, `ggml-cuda.cu` — 跨请求 KV 污染修复。

---

## 二、编译参数

```bash
source <DTK_HOME>/env.sh
export AMDGPU_TARGETS=gfx906

cmake -S <BUILD_DIR> -B <BUILD_DIR>/build-hip-release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON \
  -DAMDGPU_TARGETS=gfx906 \
  -DGGML_CUDA_FA=ON \
  -DGGML_CUDA_GRAPHS=OFF \
  -DGGML_HIP_GRAPHS=OFF \
  -DGGML_CUDA_NCCL=OFF \
  -DGGML_HIP_RCCL=OFF \
  -DLLAMA_CURL=OFF \
  -DCMAKE_HIP_COMPILER=<DTK_HOME>/llvm/bin/clang++ \
  -DLLAMA_BUILD_SERVER=ON \
  -DCMAKE_HIP_FLAGS="-O3 -DNDEBUG -fno-fast-math"

ninja -C <BUILD_DIR>/build-hip-release -j12 llama-server llama-cli llama-bench
```

**`GGML_CUDA_GRAPHS=OFF` + `GGML_HIP_GRAPHS=OFF` 是最关键参数。**

gfx906 上 `cudaGraphExecUpdate` 不更新 kernel launch dims，replay 过期的 (256,1,1) 给 `__launch_bounds__(128)` kernel → matmul 静默错误 → 长文本重复 / garbage token crash。禁用后速度 65→58 t/s（-10%），输出完全正确，temp=0 确定性验证通过。

---

## 三、运行参数

### 3.1 systemd 全局参数 (`/etc/systemd/system/dcu-router.service`)

```
--jinja -ngl 99 --flash-attn on --parallel 1 --cache-type-k f16 --cache-type-v f16
```

- `--flash-attn on`：必须开
- `--cache-type-k/v f16`：q8_0 长文本退化，只能用 f16
- 不设全局 `--chat-template-file`：各模型在 models.ini 自带

### 3.2 models.ini

**<MAIN_MODEL> (主力, 58 t/s):**
```ini
[<MAIN_MODEL_Q>]
shard = .../<MAIN_MODEL_Q>-00002-of-00002.gguf
override-tensor = per_layer_token_embd=CPU
ctx-size = 131072
temperature = 1.0
top-p = 0.95
top-k = 20
min-p = 0.0
reasoning-budget = 4096
reasoning-format = deepseek
chat-template-file = <MODELS_DIR>/<TEMPLATE_MAIN>
spec-type = draft-mtp
spec-draft-n-max = 2
```

**<ALT_MODEL_1> (备选, 28 t/s):**
```ini
[<ALT_MODEL_Q1>]
ctx-size = 131072
temperature = 1.0
top-p = 0.95
top-k = 20
min-p = 0.0
reasoning-budget = 4096
reasoning-format = deepseek
chat-template-file = <TEMPLATES_DIR>/{对应的jinja}
spec-type = draft-mtp
spec-draft-n-max = 1
```

**<ALT_MODEL_2> (28-37 t/s):**
```ini
[<ALT_MODEL_Q2>]
ctx-size = 131072
temperature = 1.0
top-p = 0.95
top-k = 20
min-p = 0.0
spec-type = draft-dflash
spec-draft-n-max = 1
spec-draft-model = <ACCEL_FILES>/<DRAFT_FILE>
```

> dflash 文件必须放模型目录外，否则 router 自动注入 `--model-draft` 冲突 crash。

---

## 四、补丁文件清单

```
 common/speculative.cpp             |  dev_rows=false
 ggml/src/ggml-cuda/argmax.cu       |  warp 归约修复
 ggml/src/ggml-cuda/getrows.cu/.cuh |  MoE 边界守卫
 ggml/src/ggml-cuda/set-rows.cu     |  MTP 边界守卫
 ggml/src/ggml-cuda/add-id.cu       |  expert id 越界守卫
 ggml/src/ggml-cuda/norm.cu         |  1024→256
 ggml/src/ggml-cuda/mmvf.cu         |  max_block_size=128
 ggml/src/ggml-cuda/mmvq.cu         |  4 warps
 ggml/src/ggml-cuda/quantize.cu     |  launch_bounds(512)
 ggml/src/ggml-cuda/argsort.cu      |  launch_bounds
 ggml/src/ggml-cuda/top-k-mask.cu   |  launch_bounds
 ggml/src/ggml-cuda/reduce_rows.cuh |  launch_bounds
 ggml/src/ggml-cuda/common.cuh      |  v_dot2/warp_reduce 保持原始 (不禁用)
 ggml/src/ggml-cuda/ggml-cuda.cu    |  服务稳定
 src/llama-context.cpp              |  KV 隔离
 src/llama-mmap.cpp                 |  MADV_POPULATE_READ (PLE)
 tools/server/server-context.cpp    |  KV 隔离
 tools/server/server-slot-sched.*   |  KV 隔离
```
