# Chongming-1 (重明一号 · `CM1-DUV`) — Apache-2.0 Open-Source AI GPU

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![RTL](https://img.shields.io/badge/RTL-SystemVerilog_2017-0A66C2.svg)](rtl/)
[![PDK](https://img.shields.io/badge/PDK-ASAP7_7nm_FinFET-2E7D32.svg)](artifacts/eda/pdk_manifest.json)
[![Verification](https://img.shields.io/badge/Cocotb-122%2C400_vecs_0_err-1B5E20.svg)](artifacts/verif/gate_summary.json)
[![Formal](https://img.shields.io/badge/Formal-8%2F8_SBY_%2B_6%2F6_EQY_PASS-6A1B9A.svg)](reports/verification_v0_1_0.md)
[![GDSII](https://img.shields.io/badge/GDSII-4%2F4_KLayout_DRC_PASS-D84315.svg)](artifacts/layout/gds_drc_report.json)

> **重明一号（Chongming-1 · `CM1-DUV`）是一颗采用 [Apache License 2.0](LICENSE) 协议完全开源的 AI GPU 芯片设计项目。**  
> **Chongming-1 (`CM1-DUV`) is an Apache-2.0 open-source AI GPU architecture and end-to-end chip design repository**—spanning synthesizable SystemVerilog RTL, formal safety proofs, gate-level equivalence checks, 7nm ASAP7 synthesis/OpenSTA signoff, hierarchical KLayout-verified GDSII layouts, DUV yield/cost and 3D electro-thermal physics solvers, and real PyTorch LLM convergence & codec benchmarks.

<p align="center">
  <img src="reports/figures/fig00_chongming1_3p5d_exploded_3d.png" alt="Chongming-1 3.5D Exploded Package Architecture" width="92%">
</p>

---

## 项目简介 / Overview

面向无 EUV 光刻机条件下的成熟与 DUV 制程约束（SMIC 7nm DUV N+2/N+3 SAQP + SMIC 14nm FinFET + 6 μm CoW Cu-Cu 混合键合 + JCET XDFOI-B 硅桥 + 4× 国产 CXMT 8-Hi HBM3），**重明一号（Chongming-1）** 构建了一套兼顾大模型预训练与推理的双层 3.5D 微缩放开源 GPU 架构，所有硬件指标均与 7nm 门级综合与静态时序签核结果动态耦合（无硬编码数据）。

Designed for unified LLM pre-training and inference under EUV-free DUV lithography constraints, **Chongming-1 (`CM1-DUV`)** pairs a `4 × [1-on-1]` dual-tier 3.5D heterogeneous stack (`4 × 245 mm²` 7nm DUV Logic-TOP face-to-face hybrid-bonded onto `4 × 280 mm²` 14nm Active-SRAM Base-BOTTOM with `512 MB` on-package SRAM and `4×` lateral 8-Hi HBM3 stacks) with four mutually reinforcing hardware pillars—all dynamically coupled to real post-synthesis 7nm ASAP7 OpenSTA timing and gate-level VCD power.

### 四大核心硬件支柱 / Four Core Hardware Pillars

1. **`P1` · `Shift-2` 3.5D 异质四叠层 + 静态棋盘格散热律** ([`rtl/fabric/shift2_remapper.sv`](rtl/fabric/shift2_remapper.sv))  
   - 每颗 7nm 逻辑顶片配置 `2 × (18 → 16)` 单调移位冗余核（`Shift-2`，`SymbiYosys` 无界 k-归纳证明全部 $2^{18}$ 缺陷掩码零偏斜双射修复），将 7nm KGD 良率从 `73.31%` 提升至 **`93.11%`**。
   - 512 MB SRAM 下移至成熟 14nm 底片，使每片 300 mm 7nm 晶圆产出 **`49.21` 颗完整封装**（较 Ascend 910C 标称 `27.68` 颗提升 **`1.78×`**）。
   - 顶层热计算阵列与底层低温 SRAM + 铜热柱严格交错，较热叠热峰值结温降低 **`-16.36 °C`**。
2. **`P2` · `MX-BDPU` 统一微缩放计算与 36-bit 精确累加核** ([`rtl/core/mx_bdpu_lane.sv`](rtl/core/mx_bdpu_lane.sv), [`fwht32_unit.sv`](rtl/core/fwht32_unit.sv), [`sr_philox.sv`](rtl/core/sr_philox.sv))  
   - 单通道统一支持 OCP `MXFP4 / MXFP6 / MXFP8 / BF16`、`W4A8` 与 `2:4` 结构稀疏零跳过，集成无乘法器在线 `FWHT-32` 蝶形变换、**36-bit 块内最大指数对齐 CSA 超级累加器**（长内积 $K=128\text{–}16,384$ 累加误差较 Hopper 14b 降低 **`1,798×–30,783×`**）及 Philox 硬件随机舍入。
   - 在 ASAP7 7nm LVT 实测中相对匹配流水化的 `BF16` 基线实现 **`5.31×`** `MXFP4 TFLOPS/mm²`（单块保守口径 `2.66×`）与 **`0.17×`** 单位能耗，`FWHT-32` 摊销面积仅占算力片 `1.71%`。
3. **`P3` · `BPD-GR` 零停顿 HBM 边界流式编解码器** ([`rtl/fabric/bpd_gr_lane.sv`](rtl/fabric/bpd_gr_lane.sv))  
   - 位平面异或去符号 + 差分 E8M0 Golomb-Rice 编码 + `2:4` 稀疏压缩 + **`+1b` 硬件 `raw_bypass` 直通保护**（3 周期编码/解码，`II=1` 零停顿，`SymbiYosys` 形式化证明无损可逆与 `≤ +1b` 上界）。
   - 实测 PyTorch 真实张量：`FP32 AdamW` 无损 **`1.384×`**、`SwiGLU 2:4` 无损 **`1.409×`**、`BF16 KV` 无损 `1.317×` / 渐进 Mode P `q=2` **`1.437×`**（PPL 变化 `+0.0023%`），且对高熵旋转 `FWHT-MXFP4` 权重实测 **`95.41%` 自动旁路（`CR=0.99×`）**，系统建模中严格避免重复计权。
4. **`P4` · `TT-NoC / WaveColl` 双平面片上网络与线速片上规约** ([`rtl/fabric/tt_noc_router.sv`](rtl/fabric/tt_noc_router.sv))  
   - 平面 A（75% 位宽）采用周期门控列表（GCL）1 周期/跳无冲突确定性交叉开关 + 线速内联 AllReduce（ICE）；平面 B（25% 位宽）为 4 深信用制 XY 维序虫洞路由（`SymbiYosys` 无界 k-归纳证明信用守恒、仲裁互斥、严禁 Y→X 转弯无死锁及全局微片守恒），并支持 1-bit `mode_dynamic` 动态 MoE 回退。
   - 相对同位宽 4-VC 虫洞基线路由器，ASAP7 7nm 实测面积减少 **`72.12%`**（`3.59×` 缩减），`SS 1.15×` 频率提升 **`2.41×`**。

---

## 核心实测与验证指标 / Verified Headlines (`v0.1.0`)

所有系统级算力、功耗与结温指标均严格耦合自 `tile_top`（`116,216` 门级单元 + `2× fakeram7_256x256`）在 **`ASAP7 7nm LVT SS (0.63 V, 100 °C)` + Rent SPEF × `1.15×` 布线裕量** 下的 OpenSTA `3.2.0` 实测主频 **`1.0282 GHz`**（`SS 1.00× SPEF = 1.1825 GHz`，`TT = 1.6243 GHz`）：

| 指标 / Metric | Chongming-1 (P0 · 4-HBM) | Chongming-1-Max (P1 · 6-HBM) | 说明 / Reference |
| :--- | :---: | :---: | :--- |
| **签核主频 (`SS 1.15×` / `TT`)** | `1.0282 GHz` / `1.6243 GHz` | `1.0282 GHz` / `1.6243 GHz` | OpenSTA 3.2.0 实测（三轮收敛 `4.52×` 提频） |
| **MXFP4 稠密 / 2:4 稀疏算力** | **`2,156.29`** / **`4,312.58` TFLOPS** | `2,156.29` / `4,312.58` TFLOPS | 推理 / PTQ / QAT 主力精度 |
| **MXFP8 / MXFP6 稠密算力** | **`1,078.15` TFLOPS** | `1,078.15` TFLOPS | 默认从头预训练精度（WikiText-2 PPL `+0.55% ≤ 1.5%`） |
| **BF16 稠密算力** | `539.07` TFLOPS | `539.07` TFLOPS | 对照基准精度 |
| **封装 TDP / 稳态结温** | **`639.83 W`** / `60.3 / 60.4 / 52.1 °C` | `713.19 W` / `60.9 / 61.1 / 52.2 °C` | 全部低于 `95 / 105 / 85 °C` 结温红线 |
| **7nm 晶圆产出 / BOM** | **`49.21` 颗/片** / **`$1,628.97`** | `48.42` 颗/片 / `$2,237.43` | 晶圆产出 `1.78×` 于 910C，`1.324 TFLOPS/$` |
| **Llama-3 70B 解码 (B=1, 4K)** | `87.61 tok/s` (**`21.90 / HBM`**) | `131.42 tok/s` (**`21.90 / HBM`**) | 每堆 HBM 解码效率为 910C 的 `5.01×`、超 B200 (`20.16`) |
| **RTL 仿真 / 形式化 / 门级等价** | **`122,400` 向量 `0` 误差** | **`8/8` SBY + `6/6` EQY PASS** | Verilator 5.055 + cocotb 2.1.0 + Bitwuzla + EQY |
| **层级 GDSII DRC** | **4 套版图 `0` 重叠** | **HBM 间距 `2.650 mm ≥ 2.50 mm`** | `gdstk 1.0.2` + `KLayout 0.30.14` 独立验证 |

> **适用边界说明**：(1) 在 19.93M / 700 步 WikiText-2 从头预训练中，`MXFP8+FWHT+36b-CSA` 以 `+0.55%` PPL 通过 `≤1.5%` 门禁，纯 `MXFP4`（`+3.81%`）与 `Hybrid MXFP4/6`（`+4.15%`）虽显著优于朴素 `MXFP4`（`+6.07%`），但按架构宪章规则默认从头预训练锁定为 `MXFP8/MXFP6`，`MXFP4` 锁定为推理与 QAT；(2) 动态热迁移 `SC-OPF` 与 `3D-SeDRAM` 仅作为外置物理敏感度研究，未计入 P0 RTL 硬核；(3) 保守工艺角下 XDFOI-B 硅桥上限取 `3.5×` 光罩，P0 的 `3.8×` 封装面积对应标称 `5.5×` 工艺成熟度。详见 [`reports/v0_1_0/lab_notebook.md`](reports/v0_1_0/lab_notebook.md) 与 [`reports/verification_v0_1_0.md`](reports/verification_v0_1_0.md)。

---

## 视觉图谱与版图预览 / Visual Gallery

| 架构、GDSII 与全栈验证 (`Fig. 1`) | DUV 良率、晶圆产出与成本 (`Fig. 2`) |
| :---: | :---: |
| <img src="reports/figures/fig01_architecture_and_gds.png" width="460"> | <img src="reports/figures/fig02_duv_yield_cost_pareto.png" width="460"> |
| **7nm ASAP7 时序收敛与 H1 硅片效率 (`Fig. 3`)** | **3D 棋盘格散热、SC-OPF 与 SeDRAM 热悬崖 (`Fig. 4`)** |
| <img src="reports/figures/fig03_asap7_7nm_ppa_and_closure.png" width="460"> | <img src="reports/figures/fig04_thermal_3d_checkerboard.png" width="460"> |

<p align="center">
  <img src="reports/figures/fig05_llm_convergence_and_codec.png" alt="LLM Convergence, K-scaling, BPD-GR Codec & 8-Accelerator Comparison" width="76%">
</p>

---

## 仓库结构 / Repository Structure

```text
├── LICENSE                            # Apache License 2.0
├── NOTICE                             # Apache-2.0 版权与上游开源依赖说明
├── config/                            # 锁定的工艺、封装与架构参数 JSON
├── rtl/
│   ├── common/pkg_cm1_types.sv        # 全局类型与接口契约包
│   ├── core/                          # mx_bdpu_lane, fwht32_unit, sr_philox, cm1_fp32_add_pipe, sram_bank_wrap, bf16_baseline_lane
│   └── fabric/                        # shift2_remapper, bpd_gr_lane, tt_noc_router, noc_baseline_vc_router, tile_top
├── eda/scripts/                       # ASAP7 合并库、Rent SPEF、Yosys+ABC、OpenSTA 3.2、VCD 功耗与 EQY 自动化脚本
├── verif/                             # 位精确 Python 黄金模型、cocotb 仿真桩、SymbiYosys (.sby) 与 EQY (.eqy) 配置
├── src/
│   ├── physics/                       # DUV 良率/成本 (Chiplet-Actuary 校准)、3D 稀疏 RC 电热求解器、PPA 聚合器
│   ├── workloads/                     # PyTorch MPS 大模型预训练收敛、BPD-GR 真实张量测试与 ZigZag 协同仿真
│   └── viz/                           # gdstk/KLayout 层级 GDSII、Blender 4.5 Cycles 3D 渲染与 5 张 Nature 级图表脚本
├── artifacts/                         # 封板机器可读账本（含 append-only attempt01..03）、验证摘要与 4 套 .gds 版图
├── reports/
│   ├── council_v0_1_0/                # Neon 5 席议会架构宪章
│   ├── figures/                       # 3D 渲染图、5 张双语 PDF/PNG 与 22 面板 14 字段溯源清单
│   ├── verification_v0_1_0.md         # 独立只读审计报告（Pass 1 + Pass 2 · Gates V-0..V-5）
│   └── v0_1_0/                        # 实验记录本、发布校验脚本 verify_release.py 与 SHA256SUMS
├── scripts/run_all_gates.sh           # 一键门禁与全量复现入口 (--smoke / --verify / --full)
└── tests/                             # 38 项零跳过单元测试 (test_physics.py + test_workloads.py)
```

---

## 快速复现 / Quick Start & Reproducibility

在安装好开源 EDA 工具链（YosysHQ OSS CAD Suite、OpenSTA 3.2、ASAP7 PDK、Python `gdstk`/`klayout`/`cocotb`/`pytest` 及 PyTorch）后，可执行：

```bash
# 1. 发布级完整性核验（SHA-256、GDSII DRC、Blender QA、pdffonts、14 字段溯源清单）
python3 reports/v0_1_0/release/verify_release.py

# 2. 快速门禁复验（< 40s：ASAP7 PDK 校验 + 38 项 pytest + 封板 PPA/协同仿真 + GDSII DRC + 5 张图表）
bash scripts/run_all_gates.sh --verify

# 3. 全量从头复现（122,400 cocotb + 8/8 SymbiYosys + 9 模块 ASAP7 LVT 综合/SPEF/OpenSTA/VCD + 6/6 EQY）
bash scripts/run_all_gates.sh --full
```

---

## 开源许可与致谢 / License & Acknowledgements

- 本仓库的全部原创硬件架构文档、SystemVerilog RTL、验证测试平台、物理与负载建模代码、版图生成与可视化脚本均以 **[Apache License 2.0](LICENSE)** 开源发布。
- 本项目的本地 EDA 与验证管线受益并致谢于以下杰出开源项目与资产：`YosysHQ OSS CAD Suite (Yosys / slang / ABC / SymbiYosys / EQY / Bitwuzla / Z3)`、`OpenSTA & CUDD`、`OpenROAD-flow-scripts (ASAP7 7nm PDK / FakeRAM7 / Sky130HD)`、`Verilator`、`cocotb`、`Chiplet-Actuary`、`ZigZag`、`Vortex / Ventus RISC-V GPGPU`、`gdstk`、`KLayout`、`PyTorch`、`Blender` 及 `Fandol` 开源宋体字库。详细引用清单见 [`reports/v0_1_0/lab_notebook.md`](reports/v0_1_0/lab_notebook.md#3-开源项目引用与跨领域迁移声明) 与 [`NOTICE`](NOTICE)。
