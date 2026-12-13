# 重明一号（Chongming-1 · `CM1-DUV`）v0.1.0 交付导航 / Release Index

Dual-Tier 3.5D Microscaling AI GPU for Unified LLM Pre-Training & Inference Under China's EUV-Free DUV Supply Chain  
中国无 EUV 限制条件下兼顾大模型预训练与推理的双层 3.5D 微缩放 AI GPU 架构与本地原生 7nm EDA 设计管线

## 关键文档 / Core Reports
- **架构宪章（5 席 Neon 议会一致签核）**：`../council_v0_1_0/consensus_charter_v0_1_0.md`
- **科研实验记录本（完整实测数据、边界说明与开源声明）**：`lab_notebook.md`
- **独立只读验证报告（Pass 1 + Pass 2 · Gates V-0..V-5）**：`../verification_v0_1_0.md`
- **发布自动化核验脚本与校验和**：`release/verify_release.py`、`release/SHA256SUMS`

## 四层硬件与仿真源码 / Four-Layer Source Code
- **Layer 1 物理、DUV 良率/成本与 3D 电热求解**：`../../config/{process_params,arch_spec}.json`、`../../src/physics/{yield_cost_model,thermal_3d_solver,ppa_aggregator}.py`
- **Layer 2 可综合 SystemVerilog RTL 与形式化/仿真验证**：`../../rtl/common/pkg_cm1_types.sv`、`../../rtl/core/*.sv`、`../../rtl/fabric/*.sv`、`../../verif/{golden,core,fabric,eqy}/`
- **Layer 3 本地 7nm ASAP7 EDA 管线**：`../../eda/scripts/*.py`、`../../scripts/run_all_gates.sh`
- **Layer 4 PyTorch MPS 真实大模型收敛与编解码实测**：`../../src/workloads/*.py`

## 层级 GDSII 版图与视觉产物 / GDSII Layouts, 3D Renders & Figures
- **层级 GDSII + KLayout DRC 报告**：`../../artifacts/layout/{tile_top,compute_chiplet_245mm2,base_die_14nm_280mm2,chongming1_package_3p5d}.gds`、`../../artifacts/layout/gds_drc_report.json`
- **Blender 4.5.16 LTS Cycles 3D 渲染**：`../figures/fig00_chongming1_3p5d_{exploded_3d,ortho_cutaway}.png`、`../../artifacts/layout/blender_3d_qa.json`
- **5 张 Nature 级中英双语图表（国标宋体 + Times New Roman）**：
  - `../figures/fig01_architecture_and_gds.{pdf,png}`
  - `../figures/fig02_duv_yield_cost_pareto.{pdf,png}`
  - `../figures/fig03_asap7_7nm_ppa_and_closure.{pdf,png}`
  - `../figures/fig04_thermal_3d_checkerboard.{pdf,png}`
  - `../figures/fig05_llm_convergence_and_codec.{pdf,png}`
  - 22 面板 14 字段溯源清单：`../figures/panel_provenance_manifest.json`
