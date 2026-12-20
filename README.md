# Hygon DCU (gfx906) llama.cpp 部署运维手册

记录在 **Hygon DCU Z100L (gfx906)** 上部署 llama.cpp + <MAIN_MODEL> 的完整运维经验:必需内核补丁、编译参数、运行参数与踩坑记录。

> 本文档为环境迁移前的历史经验记录(2026-12)。当前生产环境已切换至 AMD Radeon PRO W6800 (gfx1030) + ROCm,本仓库保留 gfx906 时代的珍贵调试记录供参考。

## 内容

- `docs/Hygon-DCU-gfx906-llamacpp-运维手册.md` — 主运维手册(补丁清单/编译/运行参数)
- `LICENSE` — MIT

## 适用范围

- 硬件: Hygon DCU Z100L (gfx906)
- 软件栈: DTK (HIP) + llama.cpp + <MAIN_MODEL>
- 主要解决: gfx906 256 线程块上限、HIP Graphs 静默错误、MoE/MTP 边界越界、KV 隔离等 AMD DCU 特有坑

## 使用方法

按手册 "二、编译参数" 配置环境后,将补丁应用到对应源码文件,再 ninja 构建即可。

> 占位符说明: 手册中 `<DTK_HOME>`、`<BUILD_DIR>`、`<MODELS_DIR>` 等为脱敏占位, 请替换为实际路径。

## License

[MIT](LICENSE)
