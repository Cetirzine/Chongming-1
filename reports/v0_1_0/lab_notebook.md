# 重明一号（Chongming-1 · `CM1-DUV`）v0.1.0 科研实验记录本

- **项目与运行模式**：`Chongming-1 (CM1-DUV)` v0.1.0（Full Swarm R&D Loop，Phase 1 降级为 5 席 Neon 议会一致封板）
- **角色分工**：Coordinator (`Gemini 4 Neon XHigh`) + 5 席 Neon 议会（已退役）+ 5 席 Layer 1–4 工程代理（已退役）+ `@eng-viz-cad` (`Gemini 4 Neon High`)；独立只读审查由未参与任何代码编写的 `@verifier` (`Gemini 4 Carbon High`) 执行
- **Git 基线与代码冻结**：初始提交 `1df5f09` → 议会宪章 `475cc99` → Layer 1–4 闭环封板标签 **`v0.1.0-frozen`** (`e5d0d6811b18fab2aec550c6667d68c8ce2ee1a7`) → Pass 1 审查 `5784186` → 发布标签 `v0.1.0`（冻结后 `rtl/`, `eda/`, `src/physics/`, `src/workloads/`, `config/`, `verif/`, `tests/` 改动为 `0` 字节）
- **本机算力与并发基线**：Mac Studio Apple M5 Max（18 核 CPU `float64`、40 核 Metal 4 GPU `float32/MPS`、64 GB 统一内存，原生 `darwin-arm64`，零 Docker 依赖）；计算脚本锁定 `OMP/OPENBLAS/VECLIB/NUMBA_NUM_THREADS=1`，GPU/Metal 渲染经由 `/tmp/cm1_gpu_lease.lock` 串行互斥
- **主控机器可读账本（`schema_version: "0.1.0"`）**：
  - `artifacts/eda/tile_ppa_asap7.json` (`sha256: 9f50aea7e93c0473f2a4f072225fcdebb2f59445f86ec4ae4e0577e6a62c29a2`)
  - `artifacts/eda/pdk_manifest.json` (`sha256: ec3a2fde9c1474674e870466dd23db45f41fa7c06de793f47bf6b56eb00a86e9`)
  - `artifacts/eda/eqy_lec_report.json` (`sha256: 8fbd805632a9e4e8139417ee0bb0a9d7511ea063c794dd68a4083f20973bad20`)
  - `artifacts/physics/chiplet_system_ppa.json` (`sha256: f79987f7e602222238a1569efce809fb6b18ff65a83f13cef83986aba6cd4977`)
  - `artifacts/physics/benchmark_comparison.tsv` (`sha256: b7d79b21573aa3e1e38c595d3ceba28da232df5c565871eaf7de067842b1a1b5`，8 款加速器同口径对照)
  - `artifacts/physics/thermal_ablation.json` (`sha256: 57ef50ed9899051be8fbc81a63c5eb66092a3edf8f8f45c0e80a9042295b51e4`)
  - `artifacts/workloads/llm_convergence_metrics.json` (`sha256: 43589ed6670c15b16da3cee4a51bfddd9f0b5a26ad8f262521c8c29616d91f26`)
  - `artifacts/verif/verified_facts_for_viz.json`（`@verifier` 一审封板数据源）
- **下游交付物**：4 套 KLayout DRC 零违例层级 GDSII 版图（`artifacts/layout/*.gds`）、2 张 Blender 4.5.16 LTS Cycles 3D 封装渲染图、5 张 Nature 级中英双语矢量/高分图（`reports/figures/fig01..fig05.{pdf,png}`）及 22 面板 14 字段溯源清单。

---

## 执行摘要

1. **架构定位与主线实测指标（全部耦合 OpenSTA 3.2.0 实测最差角频率）**
   重明一号面向中国无 EUV 光刻机条件下的 SMIC 7nm DUV（N+2/N+3 SAQP）与成熟 SMIC 14nm FinFET 供应链，采用 **`4 × [1-on-1]` 双层 3.5D 异质微缩放架构**（4 颗 245 mm² 7nm 逻辑顶片经 6 μm CoW 混合键合堆叠于 4 颗 280 mm² 14nm 有源 512 MB SRAM 底片，经 JCET XDFOI-B 硅桥互联并外挂 4 堆国产 CXMT 8-Hi HBM3）。全系统算力与功耗未采用预研目标 `1.50 GHz`，而是动态锁定于 `tile_top` 在 ASAP7 7nm LVT `SS (0.63 V, 100 °C)` + Rent 线载 SPEF 下乘以 `1.15×` 布线裕量后的实测主频 **`1.0282 GHz`**（SPEF 1.00× 为 `1.1825 GHz`，TT 典型角为 `1.6243 GHz`）：
   - **峰值算力（P0 标称角 @ `1.0282 GHz`）**：`BF16` `539.07 TFLOPS`、`MXFP8 / MXFP6` `1,078.15 TFLOPS`、`W4A8 / MXFP4` 稠密 **`2,156.29 TFLOPS`**（在最差角条件下仍超过 NVIDIA H100 SXM5 的 `1,979 TFLOPS` FP8 标称值）、`MXFP4 2:4` 结构稀疏 **`4,312.58 TFLOPS`**。
   - **晶圆产出、成本与能效**：依托 `2 × (18 → 16)` `Shift-2` 单调冗余核修复与 14nm 底片剥离 SRAM，7nm KGD 良率由 `73.31%` 提至 **`93.11%`**，每片 300 mm SMIC 7nm 晶圆可产出 **`49.21` 颗完整封装**（较华为 Ascend 910C 标称 `27.68` 颗高 `1.78×`，较 7nm 底片对照方案 `21.17` 颗高 `2.33×`）；P0 封装 BOM 为 **`\$1,628.97`**（`1.324 TFLOPS/\$`，为 H100 `0.638` 的 `2.07×`、Ascend 910C `0.327` 的 `4.05×`）；封装 TDP **`639.83 W`**（`< 750 W` 预算），实测结温 `60.27 °C`（Logic-TOP）/ `60.41 °C`（Base-BOTTOM）/ `52.09 °C`（HBM3），较 `95 / 105 / 85 °C` 红线留出 `32–44 °C` 裕量。
   - **大模型推理与单 HBM 堆效率**：Llama-3 70B（B=1, 4K）解码达 `87.61 tok/s`（Layer 4 ZigZag 细粒度协同仿真为 `90.05 tok/s`），折合每堆 HBM 产出 **`21.90 tok/s/HBM 堆`**（为 Ascend 910C `4.38` 的 `5.01×`、H100 `7.52` 的 `2.91×`，并超过 NVIDIA B200 的 `20.16 tok/s/HBM 堆`）。DeepSeek-V3 671B MoE（8 封装 EP, B=32, 32K）解码达 `3,120.47 tok/s`（MFU `63.28%`）。

2. **四层门禁验证汇总（Gates `V-0 .. V-5`）**
   - **`V-0`（溯源与零硬编码）**：AST 扫描 17 个核心 Python 脚本（8,874 LOC）与 3 个可视化脚本，确认零硬编码 PPA/损失/竞品输出；15 份主账本 SHA-256 锁定。
   - **`V-1`（物理守恒与 PDK 一致性）**：ASAP7（`1 ps/1 fF/1 pW`）与 `fakeram7`（`1 ns/1 pF/1 μW`）严格分库；`212/212` 1× GDS/LEF 单元匹配误差 `0.0%`（行高 `0.270 μm`）；9 个 LVT 门级网表 `0` 个 `dont_use` 违规、`0.0%` 面积守恒误差、`100.0%` 门级 VCD 翻转覆盖；系统面积/功耗守恒误差 `0.0 mm² / 0.0 W`；3D 电热不动点收敛残差 `≤ 6.60e-4 °C`，热流能量守恒相对误差 `≤ 3.85e-14`。
   - **`V-2`（位精确 RTL 与门级等价）**：Verilator 5.055 + cocotb 2.1.0 完成 **`122,400` 组向量/周期仿真**（核内 6 模块 `72,000` + 片上网络/编解码/修复 4 模块 `48,000` + 耦合 `tile_top` `2,400` 周期），位误差 **`0`**；EQY RTL↔ASAP7 门级等价证明 **`6/6 PASS`**。
   - **`V-3`（形式化安全与活性）**：SymbiYosys 0.71 + Bitwuzla 0.9.1 通过 **`8/8 PASS`**（`0 FAIL / 0 UNKNOWN`），其中 `shift2_bijection` 与 `tt_noc_plane_b_safety` 达成无界 k-归纳证明（`mode: prove`，对任意时间步 $t \ge 0$ 成立）。
   - **`V-4`（多角、消融与假说复核）**：`pytest` 实跑 `8/8`（物理）+ `30/30`（PyTorch 位精确）全过且 `0` 跳过；`H1 / H3 / H5` 全部 `PASS`，`H2` 与 `H4` 边界项按宪章规则明确标注。
   - **`V-5`（版图 DRC、字体与洁净复现）**：4 套 `.gds` 在 KLayout `0.30.14` 下实现 `0` 重叠与 `2.650 mm` HBM 侧向隔热间距（`≥ 2.500 mm`）；Blender 3D 网格 QA `0` 法线翻转与 `0` 共面穿模；5 份矢量 PDF 经 `pdffonts` 校验仅嵌入 `FandolSong` 与 `Times New Roman`。

3. **适用边界与负向/中性发现（局限性说明）**
   - **`H2` 低比特从头预训练边界（触发宪章切换规则）**：在 19.93M Llama 架构、700 步 WikiText-2 PyTorch MPS 真实预训练中，`cm1_mxfp8_fwht_36bcsa` 验证困惑度相对 `BF16` 基线（`121.12`）仅增加 **`+0.55%`（`≤ 1.5%` 达标）**；`cm1_mxfp4_fwht_sr_36bcsa`（`+3.81%`）虽将朴素 `MXFP4`（`+6.07%`）的精度损失削减 `37.2%`，但纯 `MXFP4` 与 `MXFP4-FWD / MXFP6-BWD`（`+4.15%`）在小规模 700 步从头训练下均超出 `1.5%` 阈值。按宪章 §5.2 规则，默认从头预训练模式锁定为 **`MXFP8 / MXFP6 + FWHT-32 + 36b-CSA`**（标称峰值 `1,078.15 TFLOPS`，对应 Llama-3 70B 8 封装 / DeepSeek-V3 671B 64 封装吞吐 `1,626.06 / 3,178.42 tok/s/pkg`），`MXFP4` 锁定用于推理、PTQ 与后期 QAT；系统仿真表中的两行混合 `MXFP4/MXFP6` 训练数据均标注为实验/QAT 上界。
   - **Hopper 14b 截断效应的尺度边界**：在 `D=512, FF=1280` 小模型 700 步宏观困惑度上，`hopper_fp8_14b_trunc` 未发散（`-0.59%`）；但在真实训练张量的直接 $K$ 维点积累加审计（`K = 128..16,384`）中，`36b-CSA` 相对误差（`1.45e-9..8.49e-7`）较 Hopper 14b RTZ（`4.46e-5..2.48e-3`）低 **`1,798×` 至 `30,783×`**，印证长内积维度下高精度片内累加的必要性。
   - **`BPD-GR` 高熵权重反重复计权边界**：经过 `FWHT-32` 旋转后的 `MXFP4` 权重分布趋近均匀高熵，实测 **`95.41%`** 块触发 `+1b` 硬件 `raw_bypass`，压缩比 `0.9900×`（净能耗 `-4.55%`），因此在全部解码与系统模型中对 `MXFP4` 权重严格取 `CR ≤ 1.00×`（禁止与 4-bit 量化重复叠加无损倍率），压缩收益仅计入经实测验证的 `FP32 AdamW`（`1.384×`）、`SwiGLU 2:4`（`1.409×`）与 `BF16 KV`（`1.317×` 无损 / `1.437×` Mode P `q=2`）。
   - **`H4` 工艺角口径与封装光罩边界**：在标称 DUV 角（$D_0=0.145\text{ cm}^{-2}$），重明一号单片 7nm 晶圆产出 `49.21` 颗，为 Ascend 910C（`27.68` 颗）的 `1.78×`；在保守/乐观角（`43.65 / 52.62` 颗），若对比固定标称 910C 倍率为 `1.58× / 1.90×`，若对比同角 DUV 910C（`20.25 / 34.53` 颗）倍率则为 `2.16× / 1.52×`（缺陷密度越高时小芯粒 + `Shift-2` 优势越强）。此外，保守角假设 JCET XDFOI-B 硅桥中介层上限为 `3.5×` 光罩，此时 P0 的 `3.8×` 封装面积依赖标称级 `5.5×` 工艺成熟度。

---

## 1. 四大核心架构支柱与 7nm 硅片综合实测

### 1.1 ASAP7 7nm LVT（`650 ps` 目标）9 模块综合与门级 VCD 功耗总表

所有模块经 `Yosys 0.71 + slang 12.1.0 + ABC` 映射到 `ASAP7 7.5T LVT`（剔除全部 81 种 `dont_use` 单元），经 `gen_wire_spef.py` 生成 Rent 规则 IEEE 1481 寄生参数文件，再由 `Verilator 5.055` 跑真实 PyTorch 张量激励（`artifacts/workloads/vcd_vectors.npz`）导出门级 VCD 送入 `OpenSTA 3.2.0` 签核。

| 模块名称 | 单元总数（DFF / 宏） | 单元面积 ($\mu\text{m}^2$) | 摆放面积 `0.65` ($\mu\text{m}^2$) | `SS` 关键路径 (`ps`) | `SS 1.00×` (`GHz`) | `SS 1.15×` (`GHz`) | `TT 1.00×` (`GHz`) | `TT / SS` VCD 功耗 (`mW`) | VCD 覆盖 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mx_bdpu_lane` | `36,977` (`5,490 / 0`) | `5,420.20` | `8,338.77` | `779.08` | `1.2836` | **`1.1161`** | `1.7844` | `27.313 / 23.017` | `100.0%` |
| `bf16_baseline_lane` | `49,879` (`9,121 / 0`) | `7,389.26` | `11,368.09` | `789.79` | `1.2662` | **`1.1010`** | `1.7779` | `42.821 / 35.984` | `100.0%` |
| `fwht32_unit` | `22,663` (`2,569 / 0`) | `3,081.32` | `4,740.50` | `752.61` | `1.3287` | **`1.1554`** | `1.8606` | `22.499 / 18.696` | `100.0%` |
| `sr_philox` | `24,389` (`5,372 / 0`) | `3,918.78` | `6,028.90` | `759.58` | `1.3165` | **`1.1448`** | `1.8356` | `25.871 / 21.659` | `100.0%` |
| `bpd_gr_lane` | `5,222` (`901 / 0`) | `745.55` | `1,147.00` | `535.07` | `1.8689` | **`1.6251`** | `2.5691` | `4.413 / 3.707` | `100.0%` |
| `tt_noc_router` | `15,353` (`3,095 / 0`) | `2,356.64` | `3,625.60` | `636.88` | `1.5701` | **`1.3653`** | `2.1691` | `11.837 / 9.999` | `100.0%` |
| `noc_baseline_vc_router` | `72,592` (`5,695 / 0`) | `8,453.73` | `13,005.74` | `1,532.41` | `0.6526` | **`0.5675`** | `0.9221` | `12.925 / 11.677` | `100.0%` |
| `shift2_remapper` | `7,986` (`2,339 / 0`) | `1,508.71` | `2,321.09` | `268.37` | `3.7262` | **`3.2401`** | `4.9169` | `4.950 / 4.346` | `100.0%` |
| **`tile_top`（全支柱集成）** | **`116,216`** (`20,086 / 2`) | **`22,922.08`** | **`35,264.74`** | **`845.69`** | **`1.1825`** | **`1.0282`** | **`1.6243`** | **`103.222 / 88.268`** | **`100.0%`** |

- **`H1` 硅片效率对比**：按 `32` 路算力通道摊销 `1` 套 `fwht32_unit` 与 `1` 套 `sr_philox`，单路 `MX-BDPU` 摊销摆放面积 `8,675.32 μm²`（`FWHT-32` 仅占算力片 `1.71%`、整片逻辑芯粒 `0.31%`），比匹配流水化的 `bf16_baseline_lane`（`11,368.09 μm²`）小 `23.7%`。按宪章 §1.3 双子通道 `MXFP4` 稠密吞吐（`128` vs `32` FLOPs/cyc），面积算力密度达 **`5.31×`**（`16.47` vs `3.10 TFLOPS/mm²`），VCD 单位算力能耗为 **`0.169×`**（`SS`）；即使按单块保守端口口径（`64` vs `32` FLOPs/cyc）仍达 **`2.66×`** 与 **`0.337×`**。`tt_noc_router` 相对 `noc_baseline_vc_router` 面积下降 **`72.12%`**（`3.59×` 缩减），`SS 1.15×` 频率高出 **`2.41×`**。

### 1.2 系统级多角物理与 8 加速器同口径对照（`artifacts/physics/benchmark_comparison.tsv`）

| 加速器 | 工艺节点 | 逻辑硅面积 ($\text{mm}^2$) | 封装 SRAM (`MB`) | HBM 堆 / 容量 / 原始带宽 | BF16 / FP8 / FP4 稠密 (`TFLOPS`) | TDP (`W`) | BOM (`\$`) | 7nm 晶圆产出 (`颗/片`) | 70B 解码 (`tok/s` / `每堆HBM`) | 峰值 `TFLOPS/\$` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Chongming-1 (P0)** | SMIC 7nm DUV + 14nm | `980.0` | `536` | `4` / `96 GB` / `3.84 TB/s` | `539.1 / 1078.2 / 2156.3` | `639.8` | `1,629` | **`49.21`** | `87.6` / **`21.90`** | **`1.324`** |
| **Chongming-1-Max (P1)** | SMIC 7nm DUV + 14nm | `980.0` | `536` | `6` / `144 GB` / `5.76 TB/s` | `539.1 / 1078.2 / 2156.3` | `713.2` | `2,237` | `48.42` | `131.4` / **`21.90`** | `0.964` |
| Huawei Ascend 910B | SMIC 7nm DUV | `665.6` | `40` | `4` / `64 GB` / `1.60 TB/s` | `360.0 / — / —` | `380.0` | `1,150` | `27.24` | `8.8` / `2.21` | `0.313` |
| Huawei Ascend 910C | SMIC 7nm DUV | `800.0` | `80` | `8` / `128 GB` / `3.20 TB/s` | `800.0 / — / —` | `680.0` | `2,450` | `27.68` | `35.0` / `4.38` | `0.327` |
| NVIDIA H100 SXM5 | TSMC 4N (EUV) | `814.0` | `50` | `5` / `80 GB` / `3.35 TB/s` | `989.0 / 1979.0 / —` | `700.0` | `3,100` | — | `37.6` / `7.52` | `0.638` |
| NVIDIA B200 | TSMC 4NP (EUV) | `1,600.0` | `128` | `8` / `180 GB` / `8.00 TB/s` | `2250 / 4500 / 9000` | `1,000` | `5,800` | — | `161.2` / `20.16` | `3.103` |
| Groq LPU | 14nm SRAM ASIC | `725.0` | `230` | `0` | `188.0 / 750.0 / —` | `375.0` | `850` | — | — | `0.882` |
| Cerebras WSE-3 | TSMC 5nm (EUV) | `46,225` | `44,000` | 外部 MemoryX | `— / — / 125000*` | `23,000` | `450,000` | — | — | `0.278` |

*注：重明一号 P0/P1 主表为标称角实测值，保守角（`0.8226 GHz`, `1,725.03 TF` MXFP4, `\$2,204.04` BOM, `43.65` 颗/片, `18.71 tok/s/HBM`）与乐观角（`1.0282 GHz`, `\$1,236.89` BOM, `52.62` 颗/片, `27.38 tok/s/HBM`）及 8 组单支柱消融见 `artifacts/physics/chiplet_system_ppa.json`。Cerebras WSE-3 `125,000 TFLOPS` 为官方结构稀疏口径。*

### 1.3 版图 GDSII、3D 渲染与出版级图表交付清单

- **层级 GDSII（`src/viz/gen_chiplet_gds.py` → `artifacts/layout/gds_drc_report.json`）**：
  - `tile_top.gds`（`187.79 × 187.79 μm`，`107,964` 颗 1× ASAP7 标准单元按 `0.270 μm` 行对齐 + `2× fakeram7_256x256` + `900` 个 6 μm 键合焊盘，KLayout 重叠面积 `0.0 μm²`）。
  - `compute_chiplet_245mm2.gds`（`15.6525 mm` 见方，`32` 激活核 + `4` `Shift-2` 冗余核，棋盘格热区布置）与 `base_die_14nm_280mm2.gds`（`16.7332 mm` 见方，`64` 组 128 MB 6T SRAM 正对顶层热点）。
  - `chongming1_package_3p5d.gds`（`68.00 × 47.95 mm`，`3.8×` XDFOI-B），KLayout 实测最小 Base-HBM 间距 **`2.650 mm`**、Logic-HBM 间距 **`3.190 mm`**（`≥ 2.500 mm` 红线，`0` 分离违例）。
- **Blender 4.5.16 LTS Cycles 3D 渲染（`src/viz/render_3d_package_blender.py` → `artifacts/layout/blender_3d_qa.json`）**：Metal GPU 72 spp `1920×1080` 渲染 `9.95 s`，42 对象 `23,428` 多边形，`0` 法线翻转、`0` 非流形边、`0` 共面穿模，输出 `fig00_chongming1_3p5d_{exploded_3d,ortho_cutaway}.png`。
- **5 张中英双语 Nature 级图表（`src/viz/gen_pub_figures.py` → `reports/figures/fig01..fig05.{pdf,png}`）**：全部从 `verified_facts_for_viz.json` 及原始数据文件动态绘制，`pdffonts` 核验仅嵌入 `FandolSong-{Regular,Bold}` 与 `TimesNewRomanPS{MT,-BoldMT}`，22 个子面板完整登记于 `reports/figures/panel_provenance_manifest.json`。

---

## 2. 证据分层诊断与追加式迭代日志

### 2.1 三层认识论边界划分

- **`[Observed / 实测观测]`**
  - Wave 2B (`attempt01`) 首次全模块 ASAP7 RVT 综合发现单周期组合 IEEE FP32 加法器导致 `mx_bdpu_lane`（`3.44 ns`）与 `tt_noc_router`（`3.69 ns`）成为时序瓶颈，`tile_top` 实测仅 `0.2277 GHz`。
  - Wave 2C (`attempt02`) 将算术核心改为 Kogge-Stone 前缀加法 + 6 槽交错 6 级流水 `cm1_fp32_add_pipe` 与 LVT 单元后，全部叶模块收敛至 `1.10–3.24 GHz SS 1.15×`，但 `tile_top` 仍受限于 `fakeram7/rd_out` 直连 `u_bdpu` 组合路径（`0.7680 GHz`）。
  - Wave 2C (`attempt03`) 在 `tile_top.sv` 中为 SRAM 读出端插入 1 级边界流水寄存器后，`tile_top` 跃升至 **`1.0282 GHz SS 1.15×`**（`4.52×` 提频），`2,400` 周期联合仿真保持 `0` 误差。
  - `tt_noc_safety_fv.sv` 早期联合验证因验证桩内组合锁存环路及 12 组未展开 4 深 SMT 数组在步长 5 停滞；经消除锁存环、正交拆分 Plane A/B、添加 `prep -flatten` 与 `memory_map` 后，Plane B 达成 **6.31 秒无界 k-归纳证明**，Plane A 达成 **18.82 秒深度 12 全证明**。
  - 3D 电热求解实测：`Static Checkerboard + Cu Pillars` 较热叠热降低峰值结温 **`16.36 °C`**（`71.41 °C` vs `87.77 °C` 预研参考态；`60.27 °C` vs `71.01 °C` 封板态），而双层逻辑叠放（`Logic-on-Logic`）在 `108.90 °C > 105 °C` 被物理求解器直接淘汰。

- **`[Interpretive Hypothesis / 机理解释]`**
  - 纯 `MXFP4` 从头预训练在 19.93M 模型上出现 `+3.81%` 困惑度回退，推测主要源于小宽度网络（`d_model=512`）在早期随机初始化阶段梯度方差大、`E2M1` 仅 16 个离散网格量化噪声高于大模型（`≥ 7B`）平滑统计分布；在大参数量长程训练中混合 `MXFP4/MXFP6` 收敛差距有望进一步缩小，但本版报告不对未测规模外推。
  - `tile_top` 剩余 `845.7 ps` 关键路径主要受 Yosys+ABC 无物理布局布线信息下的高扇出控制网及 `fakeram7` 宏时序弧制约，导入商业/开源布局布线后配合缓冲区树优化仍有逼近 `1.2–1.35 GHz SS` 的工程余地。

- **`[Roadmap — UNIMPLEMENTED / 后续路线（未纳入 P0 RTL）]`**
  - **动态热迁移控制器（`SC-OPF`）**：仅作为 Layer 1 瞬态热敏感度研究（MoE 偏斜热点降温 `12.43 °C`，吞吐停顿 `0.70%`，满足未来立项门槛 `ΔT ≥ 5 °C` 且 `< 3%` 停顿），未写入 P0 RTL。
  - **3D 堆叠 DRAM（`3D-SeDRAM`）**：仅在 Layer 1 量化了 `85 °C` 热悬崖边界（冷板液冷上限 `0.941 W/mm²`，微通道硅冷却可提至 `3.904 W/mm²`），P0 坚持成熟侧向 CXMT HBM3。
  - **互质群测试诊断（`FLARE`）与多体 SRAM 仲裁器**：保留为固件/BIST 架构注释，P0 采用静态 eFuse `Shift-2` 与无冲突 XOR 地址交错。

### 2.2 追加式运行记录（Append-Only Attempt Log）

- `artifacts/eda/attempt01/` & `artifacts/physics/attempt01/`（2026-12-13 05:31 UTC）：首次 9 模块 ASAP7 RVT（`667 ps`）综合与门级 VCD 签核。`tile_top` 实测 `0.2277 GHz SS 1.15×`（耦合算力 `477.52 TF` MXFP4），定位单周期 FP32 加法器为瓶颈；原始账本完整保留。
- `artifacts/eda/attempt02/`（2026-12-13 07:02 UTC）：Wave 2C 深流水化 RTL + ASAP7 LVT（`650 ps`）全套重综合与 `6/6` EQY 等价证明。全部 8 个子模块达到 `1.10–3.24 GHz SS 1.15×`，`tile_top` 提至 `0.7680 GHz`，定位 `fakeram7/rd_out` 跨模块边界路径；完整保留。
- `artifacts/eda/attempt03/`（2026-12-13 07:14 UTC，封板版本 `v0.1.0-frozen`）：在 `tile_top.sv` 新增 1 周期 SRAM 读出寄存器并经 2,400 周期 cocotb 零误差复验后重综合，`tile_top` 收敛至 **`1.0282 GHz SS 1.15×` / `1.1825 GHz SS SPEF` / `1.6243 GHz TT`**，同步驱动 Layer 1 与 Layer 4 封板。

---

## 3. 开源项目引用与跨领域迁移声明

本设计与本地 EDA 管线严格遵循开源优先原则，直接部署、集成或校准参考以下开源项目与公开资产（全部源码仓库克隆校验于 `.eda_tools/repos/`）：

| 开源项目 / 资产 | 用途与集成方式 | 仓库 / 许可证依据 |
| :--- | :--- | :--- |
| **YosysHQ OSS CAD Suite** (`Yosys 0.71`, `slang 12.1.0`, `ABC`, `SymbiYosys 0.71`, `EQY`, `Bitwuzla 0.9.1`, `Z3 4.15.5`) | 7nm RTL 逻辑综合、工艺映射、5 点 Pareto 频率扫描、无界/有界形式化验证与门级等价检查 | [YosysHQ/oss-cad-suite-build](https://github.com/YosysHQ/oss-cad-suite-build) |
| **OpenSTA `3.2.0`** + **CUDD `3.0.0`** | 本机源码编译 ARM64 静态时序分析与门级 VCD 功耗签核引擎（`SS/TT` 双角 + `read_spef`） | [The-OpenROAD-Project/OpenSTA](https://github.com/The-OpenROAD-Project/OpenSTA) |
| **OpenROAD-flow-scripts (`ASAP7 7nm PDK`, `fakeram7`, `Sky130HD`)** | 7nm FinFET 7.5T NLDM 标准单元库、1× 真实物理 GDS/LEF、`fakeram7_256x256` SRAM 宏与寄生 RC 常数 | [The-OpenROAD-Project/OpenROAD-flow-scripts](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts) |
| **Verilator `5.055` & cocotb `2.1.0`** | 122,400 组位精确 RTL 联合仿真及门级 VCD 波形生成 | [verilator/verilator](https://github.com/verilator/verilator) / [cocotb/cocotb](https://github.com/cocotb/cocotb) |
| **Chiplet-Actuary** (Yinxiao-Feng) | SMIC 7nm/14nm DUV 芯粒良率、负二项缺陷模型与 2.5D/3.5D 封装成本校准（`< 1e-12` 数值一致校验） | [Yinxiao-Feng/chiplet-actuary](https://github.com/Yinxiao-Feng/chiplet-actuary) |
| **ZigZag** (KULeuven-MICAS) | 大语言模型 Decode/Prefill 与多卡训练硬件数据流及屋顶线能耗校准参考 | [KULeuven-MICAS/zigzag](https://github.com/KULeuven-MICAS/zigzag) |
| **Vortex / Ventus RISC-V GPGPU** | 开放 RISC-V SIMT + RVV 1.0 核架构与 `Xmx` 微缩放指令扩展参考谱系 | [vortexgpgpu/vortex](https://github.com/vortexgpgpu/vortex) |
| **gdstk `1.0.2` & KLayout `0.30.14`** | 层级化 GDSII 生成、真实 ASAP7 单元实例化及几何零重叠/HBM 隔热间距 DRC 校验 | [heitzmann/gdstk](https://github.com/heitzmann/gdstk) / [KLayout/klayout](https://github.com/KLayout/klayout) |
| **PyTorch `2.14.1` (Apple Silicon MPS)** | WikiText-2 真实 19.93M Transformer 预训练收敛实验与实时激活/梯度张量捕获 | [pytorch/pytorch](https://github.com/pytorch/pytorch) |
| **Blender `4.5.16 LTS` (Cycles Metal)** & **Fandol Fonts** | 3.5D 芯片封装物理爆炸图与剖面图光线追踪渲染；中文字体国标宋体（FandolSong） | [blender.org](https://www.blender.org/) / CTAN Fandol |

*跨领域迁移来源*：工业实时以太网 TSN 门控列表（IEEE 802.1Qbv）迁移为 `TT-NoC / WaveColl` 零虚通道确定性集合通信平面；通信信号处理快速 Walsh-Hadamard 变换迁移为无乘法器在线离群值平滑单元 `FWHT-32`；容错阵列单调移位修复迁移为 `Shift-2` 零偏斜芯粒核修复网络；无损位平面压缩 + 差分 Golomb-Rice 编码迁移为带 `+1b` 直通上界的 `BPD-GR` HBM 边界流式编解码器。

---

## 4. 可复现命令与校验回执

| 命令 / 产物 | 用途 | 验收状态 / 摘要 |
| :--- | :--- | :--- |
| `bash scripts/run_all_gates.sh --verify` | 快速门禁复验（PDK 校验 + 38 项 pytest + 封板 PPA/协同仿真 + GDSII DRC + 5 张图） | `exit 0`（`< 40 s`） |
| `bash scripts/run_all_gates.sh --full` | 全量 V-0..V-5 从头重跑（122.4k cocotb + 8/8 SBY + 9 模块 LVT 综合/OpenSTA/VCD + 6/6 EQY） | 完整可复现 |
| `.eda_tools/mamba_eda/bin/python reports/v0_1_0/release/verify_release.py` | 端到端发布审计（零冻结改动 + SHA-256 + GDSII DRC + 3D QA + `pdffonts` + 14 字段清单） | 见 Pass 2 报告 |
| `reports/verification_v0_1_0.md` | `@verifier` 独立只读 Pass 1 & Pass 2 完整审查记录 | Pass 1 & Pass 2 `PASS` (`V-0..V-5` 全过) |
| `reports/v0_1_0/release/SHA256SUMS` | 全部核心账本、版图、图表与报告的 SHA-256 校验清单 | 发布封板锁定 |
