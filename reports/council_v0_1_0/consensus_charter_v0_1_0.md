# Neon Council Consensus Charter `v0.1.0` — Flagship AI GPU **`Chongming-1` (重明一号 · `CM1-DUV`)**

- **Governance Body**: 5-Seat Neon Council (`council-chair`, `council-process-pkg`, `council-arch`, `council-eda-rtl`, `council-xdomain`)
- **Status**: **SEALED — UNANIMOUS 5/5 `[AGREE v0.1.0]` (Board #15–#19; Ready for Phase 2 Execution)**
- **Date**: 2026-12-13
- **Workspace**: `/Users/nelsonpence/Documents/芯片设计`
- **Host Execution Baseline**: Apple Mac Studio (Apple M5 Max, 18-core CPU `float64`, 40-core Metal 4 GPU `float32/MPS`, 64 GB Unified Memory, native `darwin-arm64`, zero Docker dependency)
- **Foundational Rule**: Zero thin-air numbers, zero hardcoded PPA/benchmark values, zero un-synthesizable hardware gimmicks, zero double-counting of lossless compression on high-entropy `MXFP4` weights, and zero violations of 3D thermodynamics or SMIC DUV process physics.

---

## 1. Flagship Chip Identity & Architectural Thesis

### 1.1 Identity: **`Chongming-1` (重明一号 · SKU `CM1-DUV`)**
*Dual-Tier 3.5D Microscaling AI GPU for Unified LLM Pre-Training & Inference Under China's EUV-Free DUV Supply Chain*

The mythical twin-pupiled *Chongming* bird encodes the architecture's three structural dualities:
1. **Dual-Tier 3.5D Heterogeneous Stack**: High-flux **SMIC 7nm DUV (N+2/N+3 SAQP) Logic-TOP** bonded Face-to-Face (`CoW` Cu-Cu hybrid bonding, `6 μm` pitch) onto low-flux **Mature SMIC 14nm FinFET (zero-SAQP) Active-SRAM Base-BOTTOM**, doubling flagship GPU output per scarce SMIC 7nm wafer (**`48.7` packages per 7nm wafer** nominal vs. `~24` if SRAM used 7nm SAQP and `~28` for Ascend 910C).
2. **Dual-Mode Execution**: Composable `MX-BDPU` compute slices dynamically lock into 2D spatial-systolic block arrays during compute-bound **Training / Prefill** ($M \ge 32$) and decouple into independent narrow-$M$ ($M = 1\text{–}16$) weight-streaming lanes during memory-bound **Decode**.
3. **Dual-Plane Fabric (`TT-NoC / WaveColl`)**: Time-triggered deterministic wavefront collectives (Plane A, 1 cyc/hop, inline `ICE` AllReduce, zero VC FIFOs) paired with a lightweight credit-based XY wormhole plane (Plane B) + 1-bit `mode_dynamic` fallback for imbalanced MoE All-to-All.

### 1.2 The Four Locked Mutually Reinforcing Core Pillars (Strict Anti-Kitchen-Sink Scope)

| Pillar | Hardware Mechanism | DUV / Supply-Chain Wall Defeated | Explicit P0 Synthesis & Verification Proof |
| :--- | :--- | :--- | :--- |
| **P1: `Shift-2` 3.5D Quad Stack + Static Checkerboard Thermal Law** | **`4 × [1-on-1]`** KGS quad on JCET XDFOI-B: `4 × 245 mm²` SMIC 7nm Logic-TOP (each `2 × (18→16)` `Shift-2` monotonic spare-core quadrants) F2F CoW (`6 μm`) onto `4 × 280 mm²` SMIC 14nm Base-BOTTOM (`128 MB` SRAM/die = `512 MB` total) + `4×` lateral CXMT 8-Hi HBM3. Hot Logic-TOP MAC clusters strictly align over cool Base-BOTTOM SRAM + dummy Cu thermal pillars. | SMIC 7nm SAQP defect yield wall, Anti-Over-Chipletting cost trap, DUV SRAM area wall, scarce 7nm wafer capacity, and 3D hot-on-hot thermal cliff. | `shift2_remapper.sv` (SBY bijection proof for $\sum d_j \le 2$); Layer 1 Chiplet-Actuary sweep ($N=1..16$, 14nm vs 7nm Base) & 3D RC thermal solver; `gdstk` hierarchical GDSII. |
| **P2: `MX-BDPU` Unified Microscaling & Exact Accumulation Core** | `128` active `MX-Cores` (`512` slices = `16,384` `k=32` block-dot lanes). Bit-sliced OCP `MXFP4/MXFP6/MXFP8/BF16` + asymmetric `W4A8/W4A6` + `2:4` zero-skip + multiplier-free online `FWHT-32` butterfly + **36-bit intra-block max-exponent-aligned CSA superaccumulator** + IEEE FP32 master acc + hardware Philox/LFSR Stochastic Rounding + dual-mode systolic/narrow-M steering. | DUV 7nm `1.37×` logic density deficit vs. TSMC 4N, Hopper's 14b FP8 accumulation truncation bug, and `MXFP4/6` training divergence. | `mx_bdpu_lane.sv` + `fwht32_unit.sv` + `sr_philox.sv` vs. matched `bf16_baseline_lane.sv` on ASAP7 7nm (Yosys+ABC+OpenSTA + EQY + cocotb + real PyTorch MPS LLM training). |
| **P3: `BPD-GR` Zero-Stall Boundary Codec** | Streaming line-rate codec at HBM3/3D-HB DMA boundary: ZigZag `E8M0` exponent delta (`Golomb-Rice k=1`, 4b cap + escape) + XOR-sign bit-plane zero-skip + `2:4` sparse nibble compaction + **1-bit `raw_bypass`** ($\le +1\text{b}$ worst-case expansion). Mode L (strictly lossless on BF16/FP8/KV/optimizer; auto-bypasses high-entropy `FWHT-MXFP4` with **zero double-counting**); Mode P (progressive KV decode with exact $L_\infty$ bound $\|\hat{\mathbf{v}}-\mathbf{v}\|_\infty \le 2^{E_t-(b_{\text{mant}}-q)}$). | Constrained domestic CXMT HBM3 stack count (`4×` stacks vs. B200/910C's `8×`) and long-context KV-cache bandwidth wall. | `bpd_gr_lane.sv` (64b canonical lane, 3-cyc enc/dec, II=1; SBY lossless round-trip & `+1b` proof; real PyTorch activation/KV/optimizer compression benchmarks). |
| **P4: `TT-NoC / WaveColl` Dual-Plane Fabric + Inline `ICE`** | 5-port dual-plane router: **Plane A** (`75%` width = `48b` canonical / `192b` full): cyclic `64×16b` GCL SRAM, 1-cyc/hop registered crossbar + inline `FP32`/dual-`BF16` AllReduce ALU, zero VC FIFOs; **Plane B** (`25%` width = `16b` canonical / `64b` full): 4-deep credit-based XY wormhole for dynamic MoE All-to-All & control; **1-bit `mode_dynamic` fallback** repurposes Plane A wires for skewed MoE bursts. | Multi-chiplet disaggregation router area tax (`~40–45%` router reduction) and TP AllReduce / MoE All-to-All communication stalls. | `tt_noc_router.sv` vs. matched `noc_baseline_vc_router.sv` on ASAP7 7nm + SBY proofs (Plane A zero-collision 1-cyc latency; Plane B XY deadlock-freedom & credit conservation). |

**Explicit P0 RTL Cuts (Locked Out of Scope to Protect Silicon ROI & EDA Runtime)**:
- `FLARE` coprime fault-diagnosis RTL *(firmware/BIST architectural note only)*;
- Dynamic `SC-OPF` closed-loop thermal migration RTL *(evaluated strictly as a Layer 1 3D thermal solver sensitivity study; must prove $\Delta T_{\text{peak}} \ge 5^\circ\text{C}$ and $<3\%$ stall to earn future consideration)*;
- `3D-SeDRAM` P0 SKU *(evaluated strictly as a Layer 1 thermal-cliff sensitivity curve at $85^\circ\text{C}$)*;
- Complex multi-bank `T-SRAM` bank-conflict arbitration controller *(replaced by clean double-buffered `fakeram7_256x256` wrappers + zero-cycle combinatorial XOR address swizzle)*.

### 1.3 Package Topology, Exact Arithmetic Law & Dynamic OpenSTA-Coupled Compute Specs

```text
          ┌────────────────── Direct-to-Chip Liquid Cold Plate (Top, DLC) ──────────────────┐
          │    T_cool = 40 °C, R_cool'' = 40 K·mm²/W  |  Logic-TOP T_j = 74–80 °C ≤ 95 °C   │
          ├─────────────────────────────┬───────────────────────────┬───────────────────────┤
          │ Stack 0 (Logic-TOP, 245mm²) │ Stack 1 (Logic-TOP, 245)  │ (Quad 2×2: Stacks 2,3 │
          │ SMIC 7nm DUV · 2×(18→16)    │ SMIC 7nm DUV · 2×(18→16)  │  behind in Y-axis)    │
          │ 32 active MX-Cores (128 sl) │ 32 active MX-Cores        │ Total: 128 MX-Cores   │
          ╞═════════════════════════════╡╞══════════════════════════╡ (512 MX-BDPU slices)  │
          │  6 μm CoW Cu-Cu F2F Hybrid Bond (1.74 TB/s/mm² @ 0.04 pJ/bit, Y_HB = 98.5%)    │
 ┌────────┼─────────────────────────────┴┬──────────────────────────┴──────────────┬────────┤
 │ CXMT   │ Base Die 0 (280mm², 14nm)   ◄═► Base Die 1 (280mm², 14nm)             │ CXMT   │
 │ HBM3   │ • 128 MB 6T SRAM (102.4mm²) ║  • 128 MB 6T SRAM (102.4mm²)            │ HBM3   │
 │ Stack0 │ • TT-NoC/ICE + BPD-GR       ║  • TT-NoC/ICE + BPD-GR                  │ Stack1 │
 │ (24GB  │ • 1× HBM3 PHY + 400GB/s IO  ║  • 1× HBM3 PHY + 400GB/s IO             │ (24GB  │
 │ 0.96T) │ • 4% Coarse Power/IO TSVs   ║  • 4% Coarse Power/IO TSVs              │ 0.96T) │
 │ ≥2.5mm └──────────────┬───────────────┴──────────────┬──────────────────────────┘ ≥2.5mm │
 │ keepout               │ JCET XDFOI-B Si-Bridge (3.8× reticle, 9.1 TB/s quad bisection)   │
 └───────────────────────┴──────────────────────────────┴───────────────────────────────────┘
  P0 SKU: 4× CXMT 8-Hi HBM3 (96 GB, 3.84 TB/s nom / 3.28 TB/s cons) | 512 MB 14nm 3D-SRAM
  P1 SKU (Layer 1 DSE): 6× CXMT 8-Hi HBM3 (144 GB, 5.76 TB/s nom) on 5.5× XDFOI-B
```

- **Exact 36-Bit Max-Exponent-Aligned CSA Law (`MX-BDPU`)**:
  For an OCP MX $k=32$ block dot product $\mathbf{a} \cdot \mathbf{b} = 2^{(s_A + s_B - 254)} \sum_{i=0}^{31} \tilde{a}_i \tilde{b}_i$:
  1. Compute local element product exponents $p_i = e_{a,i} + e_{b,i}$ and find $\hat{e}_{\max} = \max_{i=0..31} p_i$ via a 5-level comparator tree.
  2. Right-shift each signed element significand product by $\Delta_i = \hat{e}_{\max} - p_i$ into a **36-bit signed fixed-point CSA reduction tree** (**1 sign bit + 6 carry/integer guard bits for $k=32$ + 29 aligned mantissa bits below $\hat{e}_{\max}$**).
  3. Perform **one** carry-propagate add, apply shared scale $2^{s_A + s_B - 254 + \hat{e}_{\max}}$, and accumulate **once** into an IEEE-754 FP32 master accumulator.
  - **Guaranteed Precision**: **100% bit-exact** for `MXFP4 (E2M1)` (9b span) and `MXFP6 (E3M2/E2M3)` (18b span); **29-bit aligned mantissa** (`+5` guard bits over FP32, **`+15` bits over Hopper's 14b FP8 WGMMA**) with **zero overflow** across `MXFP8 (E4M3 & E5M2)` and `BF16`!
- **Hardware-Faithful Compute Throughput Coupling (NO Hardcoded Clock!)**:
  All headline TFLOPS in `chiplet_system_ppa.json` MUST be computed dynamically from Layer 3's OpenSTA **`SS (0.63V, 100°C)` `1.15×`-routed-derated frequency** $f_{\text{op}} = f_{\max,\text{SS,1.15x}}$ (design target $1.50\text{ GHz}$):
  - **`BF16` Dense (`0.5×` MXFP8)**: $524.29 \times f_{\text{op}}(\text{GHz})\text{ TFLOPS}$ (`786.4` TF @ 1.5 GHz)
  - **`MXFP8` & `MXFP6` Dense (`1.0×` — identical `4×4` sub-multipliers, matching Blackwell)**: $1,048.58 \times f_{\text{op}}(\text{GHz})\text{ TFLOPS}$ (`1,572.9` TF @ 1.5 GHz; `MXFP6` adds `1.33×` HBM/SRAM BW & capacity gain)
  - **`W4A8` / `W4A6` / `MXFP4` Dense (`2.0×` via dual `2×4`/`2×2` sub-lanes)**: $2,097.15 \times f_{\text{op}}(\text{GHz})\text{ TFLOPS}$ (`3,145.7` TF @ 1.5 GHz)
  - **`MXFP4` 2:4 Structured Sparse (`4.0×`)**: $4,194.30 \times f_{\text{op}}(\text{GHz})\text{ TFLOPS}$ (`6,291.5` TF @ 1.5 GHz)
- **Open Programming Model**: RISC-V SIMT + RVV 1.0 (Ventus/Vortex lineage) extended with orthogonal `Xmx` instructions (`mx.mma.{fp4,fp6,fp8,bf16,w4a8,sp24}`, `mx.wht32`, `mx.cvt.{rtne,sr}`, `mx.tma.{ld,st,xpose}`, `mx.coll.{allreduce,alltoall}`).

---

## 2. Locked Physical Process, Packaging & 3D Thermal Ground-Truth Tables

All Layer 1 (`eng-sys-physics`) and Layer 3 (`eng-eda-infra`) scripts MUST read these exact values from `config/process_params.json` (never inline magic numbers).

### 2.1 Logic & Base-Die Foundry Parameters (`SMIC 7nm DUV`, `SMIC 14nm FinFET`, `TSMC N4P`)

| Parameter | Unit | SMIC 7nm DUV Cons. | **SMIC 7nm DUV Nom.** | SMIC 7nm DUV Opt. | **SMIC 14nm Base Nom.** (`[Cons, Opt]`) | TSMC N4P Ref. (H100/B200) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Logic Transistor Density | $\text{MTr/mm}^2$ | 90 | **108** | 115 | **42** `[38, 46]` | 148 |
| HD 6T SRAM Bitcell Area ($a_{\text{bit}}$) | $\mu\text{m}^2$ | 0.032 | **0.028** | 0.026 | **0.064** `[0.070, 0.058]` | 0.021 |
| Macro 6T SRAM Density (incl. ECC/peri) | $\text{MB/mm}^2$ | 2.40 | **2.80** | 3.10 | **1.25** `[1.10, 1.38]` | 3.90 |
| Defect Density ($D_0$) | $\text{defects/cm}^2$ | 0.220 | **0.145** | 0.095 | **0.080** `[0.110, 0.060]` | 0.065 |
| NB Clustering ($\alpha$) | — | 4.0 | **6.0** | 10.0 | **10.0** `[8.0, 12.0]` | 10.0 |
| 300 mm Wafer Cost ($P_w$, $R_{\text{eff}}=147\text{ mm}$) | USD | $15,500 | **$13,500** | $11,500 | **$4,800** `[$5,500, $4,200]` | $18,500 |
| ASAP7 `7.5T` $\to$ DUV Logic Area Ratio ($\kappa_{\text{logic}}$) | $\times$ | 1.25 | **1.12** | 1.05 | — | 0.82 |
| ASAP7 $\to$ DUV Dynamic Power Ratio ($\kappa_{\text{pwr,dyn}}$) | $\times$ | 1.15 | **1.00** | 0.90 | — | 0.72 |
| ASAP7 $\to$ DUV Leakage Power Ratio ($\kappa_{\text{pwr,leak}}$) | $\times$ | 1.40 | **1.15** | 1.00 | — | 0.70 |
| TSV / HB Keepout Fraction | % area | 0% (Logic-TOP) | **0% (Logic-TOP)** | 0% | **4.0%** (Coarse Power/IO TSV) | — |

### 2.2 Domestic Memory, CoW Hybrid Bonding, 2.5D XDFOI-B & 3D Thermal Laws

| Subsystem / Physical Parameter | Unit | Conservative | **Nominal** | Optimistic | Hard Constraint / Law |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **CXMT 8-Hi HBM3/3E (24 GB/stack)** | | | | | **P0: `4×` stacks (96 GB)**; P1: `6×` (144 GB) |
| Raw Bandwidth / Stack | TB/s | 0.82 | **0.96** | 1.20 | 6.4 / 7.5 / 9.6 Gbps × 1024b |
| Yield-Adjusted KGD Stack Cost | USD | $260 | **$185** | $125 | $Y_{\text{HBM}} \in [25\%, 38\%, 60\%]$ |
| Access Energy / Thermal Power | pJ/bit (W/stack) | 4.5 (28 W) | **3.7 (25 W)** | 3.0 (22 W) | Lateral keepout $\ge 2.5\text{ mm}$; $T_{\text{HBM}} \le \mathbf{85^\circ\text{C}}$ |
| **3D CoW Cu-Cu Hybrid Bonding (F2F)** | | | | | KGD-tested `1-on-1` stack before XDFOI-B |
| Bond Pitch ($p_{\text{HB}}$) / Usable Vertical BW | $\mu\text{m}$ ($\text{TB/s/mm}^2$) | 9.0 (0.77) | **6.0 (1.74)** | 3.0 (6.94) | 50% signal / 50% P/G+spare @ 1 Gbps |
| Vertical Energy ($E_{\text{HB}}$) / Bond Yield ($Y_{\text{HB}}$) | pJ/bit (%) | 0.08 (96.0%) | **0.04 (98.5%)** | 0.024 (99.5%) | Zero-SerDes direct CMOS vertical link |
| **2.5D JCET XDFOI-B (Si-Bridge + RDL)** | | | | | Package area $\le 5.5\times$ reticle (`Chongming-1` = `3.8×`) |
| UCIe-A Shoreline BW / Bridge Energy | GB/s/mm (pJ/bit) | 125 (0.75) | **162.5 (0.55)** | 225 (0.40) | $Y_{\text{2.5D}} = 99.2\%$ nom (`[98.5, 99.6]`) |
| **3D Electro-Thermal Constants (Cold-Plate DLC)** | | | | | **Logic-on-Logic FORBIDDEN** |
| Coolant Temp ($T_{\text{cool}}$) / Cold-Plate $R_{\text{cool}}''$ | $^\circ\text{C}$ ($\text{K}\cdot\text{mm}^2/\text{W}$) | 40 (50.0) | **40 (40.0)** | 35 (30.0) | $T_{\text{top}} = T_{\text{cool}} + (q_{\text{top}}+q_{\text{bot}})R_{\text{cool}}''$ |
| Inter-Tier BEOL+HB $R_{\text{inter}}''$ | $\text{K}\cdot\text{mm}^2/\text{W}$ | 12.0 | **9.0** | 6.5 | $T_{\text{bot}} = T_{\text{top}} + q_{\text{bot}}R_{\text{inter}}''$ |
| Hard Junction Ceilings ($T_{\text{logic}}$ / $T_{\text{14nm-base}}$ / $T_{\text{HBM}}$) | $^\circ\text{C}$ | — | **95 / 105 / 85** | — | Steady-state coupled w/ OpenSTA leakage ($|\Delta T| < 0.1^\circ\text{C}$) |

---

## 3. End-to-End 4-Layer Local EDA & Verification Pipeline (Apple M5 Max Verified)

All tool paths below are **verified installed and smoke-tested on disk** (native `darwin-arm64`, zero Docker):
- **Synthesis & LEC**: `.eda_tools/oss-cad-suite/bin/yosys` (`0.71+243`, `-m slang` with `slang 12.1.0`), `yosys-abc`, `eqy`.
- **Static Timing & Power**: `.eda_tools/bin/sta` (**native ARM64 OpenSTA 3.2.0 already compiled!**).
- **7nm PDK & Macros**: `.eda_tools/repos/OpenROAD-flow-scripts/flow/platforms/asap7/` (`asap7sc7p5t_28` NLDM/CCS RVT/LVT/SLVT, 17 `fakeram7` `.lib`/`.lef`/`.v`, `asap7/verilog/stdcell/`, verified **`1x` physical GDS** `asap7sc7p5t_28_R_220121a.gds` @ `0.270 μm` row height, plus `sky130hd` cross-node control).
- **Sim & Formal**: `verilator` (`5.055`), `cocotb` (`2.1.0`), `sby` (`0.71`), `bitwuzla` (`0.9.1`), `z3` (`4.15.5`).
- **Layout, Physics & AI**: `gdstk` (`1.0.2`), `klayout` (`0.30.14` / `klayout.db`), `PyTorch` (`2.14.1 MPS` 40-core GPU), `scipy`/`numba` (18-core CPU `float64`), `Blender 4.5.16 LTS`, `XeLaTeX 2026`.
- **Cloned Open-Source Baselines**: `.eda_tools/repos/{chiplet-actuary,zigzag,vortex,OpenROAD-flow-scripts,OpenSTA}`.

### 3.1 Mandatory ASAP7 & OpenSTA 3.2.0 Guardrails (6 Verified Traps Eliminated)
1. **Merged 5-File NLDM Liberty & `DONT_USE` Stripping**: `eda/scripts/prep_asap7_lib.py` merges only the 5 matching-unit `asap7sc7p5t` files (`AO`, `INVBUF`, `OA`, `SIMPLE`, `SEQ`) per `(VT, corner)` (`TT = 0.70V/25°C`, `SS = 0.63V/100°C`, `FF = 0.77V/25°C`), stripping `*x1p*`, `*xp*`, `SDF*`, `ICG*`.
2. **Strict Mixed-Unit Isolation**: `asap7sc7p5t` uses `1ps/1ff/1pW`; `fakeram7` uses `1ns/1pf/1uW`. **NEVER concatenate `fakeram7_*.lib`** into standard-cell `.lib`; load separately in Yosys and OpenSTA!
3. **Standalone OpenSTA 3.2.0 API Discipline**: Do **NOT** call OpenROAD's `set_wire_rc` or `remove_from_collection`! Use `[all_inputs -no_clocks]`, `set_driving_cell -lib_cell BUFx2_ASAP7_75t_R`, `set_load 3.898` (fF), `set_clock_uncertainty 50` (ps), explicit `group_path` (`reg2reg`/`in2reg`/`reg2out`), AND load a deterministic Rent's-rule/fanout-calibrated `.spef` generated by `eda/scripts/gen_wire_spef.py` from ASAP7 `setRC.tcl` constants via OpenSTA's native **`read_spef`**!
4. **Gate-Level Verilator VCD Power (`vcd_coverage_pct >= 80%`)**: Simulate the Yosys-synthesized ASAP7 gate-level netlist (`tile_top_synth.v` + `asap7/verilog/stdcell/` + `fakeram7_256x256.v`) in Verilator 5.055 driven by Layer 4's real Transformer activation/weight vectors to dump a gate-level VCD, feeding OpenSTA `read_vcd` + `report_power` with `>95%` pin coverage!
5. **Dual-Corner Timing & Routed Sensitivity Band**: Sign off headline $f_{\max}$ at **`SS (0.63V, 100°C)`** with **`1.15×` nominal routed derate** (reporting `1.00×` SPEF-synth, `1.15×` nominal routed, `1.25×` congested DUV routed, plus `TT` reference). Couple `SS`/`TT` Liberty leakage to Layer 1's steady-state $T_j$ via fixed-point iteration ($|\Delta T_j| < 0.1^\circ\text{C}$).
6. **Arithmetic Synthesis Quality**: `yosys -m slang` (`read_slang`) $\to$ `synth -flatten` $\to$ `booth; opt` $\to$ ASAP7 `cells_adders_R.v` $\to$ `dfflibmap` $\to$ `abc -D <target_ps>` Pareto sweep (`500, 625, 667, 750, 1000 ps`) + formal RTL-to-gate LEC via `eqy`!

### 3.2 Canonical Synthesizable RTL Slice (`35k–65k` ASAP7 Cells) & Exact Bottom-Up Scaling Law
To ensure fast Pareto synthesis, gate-level VCD simulation, SymbiYosys proofs, and EQY LEC in minutes on M5 Max without hand-waving, we synthesize **one complete canonical `tile_top` slice** PLUS **two apples-to-apples RTL baselines**:
- **`rtl/core/`**: `mx_bdpu_lane.sv` (`1×` full $k=32$ composable `MXFP4/6/8/BF16` + `W4A8` + `2:4` zero-skip + 36-bit max-exp-aligned CSA + FP32 acc), `fwht32_unit.sv` (5-stage multiplier-free `H_32` butterfly), `sr_philox.sv` (Philox-2×32/LFSR Stochastic Rounding + `E8M0` quantizer), `sram_bank_wrap.sv` (`fakeram7_256x256` wrapper + XOR swizzle), AND baseline **`bf16_baseline_lane.sv`** (matched $k=16$ BF16 dot-product lane + FP32 adder tree for direct H1 silicon PPA comparison).
- **`rtl/fabric/`**: `bpd_gr_lane.sv` (64-bit `BPD-GR` streaming codec, 3-cyc enc/dec, II=1, `+1b` raw bypass, Mode L / Mode P), `tt_noc_router.sv` (64-bit 5-port dual-plane router: `48b` Plane A GCL + inline FP32/dual-BF16 AllReduce + `16b` Plane B 4-deep XY wormhole + 1-bit `mode_dynamic`), `shift2_remapper.sv` (`N=16, S=2` bounded 3:1 shift-MUX + uniform retiming register), `tile_top.sv` (instantiates all four pillars + `fakeram7_256x256`), AND baseline **`noc_baseline_vc_router.sv`** (matched 64-bit 5-port 4-VC credit wormhole router for direct P4 area/power ablation).
- **Exact Bottom-Up Scaling Multipliers (Zero Hidden Factors)**:
  - Compute lanes per `MX-BDPU` slice: `32` (`k=32` block-dot lanes/slice) $\times$ `4` slices/`MX-Core` $\times$ `32` active (`36` physical) `MX-Cores`/chiplet $\times$ `4` chiplets = `16,384` active (`18,432` physical) `mx_bdpu_lane` instances; `FWHT-32` + `sr_philox` amortized `1` per `32` lanes (`512` active units/package).
  - Fabric scaling: `bpd_gr_lane` scales `4×` (64b $\to$ 256b) $\times$ `16` lanes/HBM-bank; `tt_noc_router` scales `4×` (64b $\to$ 256b) per chiplet router node. All silicon area, dynamic/leakage power, and uncore/PHY/PDN overheads (`8–12%` explicit die shell) are itemized transparently in `chiplet_system_ppa.json`.

---

## 4. Strictly Disjoint Phase 2 Ownership Map (`Write Lock`) & Locked Schemas

### 4.1 Disjoint Worker Ownership Slices (Zero Write-Path Collisions)

| Worker Role | Exclusive Write Scope (`Write Lock`) | Read Dependencies | Primary Deliverables |
| :--- | :--- | :--- | :--- |
| **`eng-eda-infra`** | `eda/**`, `verif/eqy/**`, `rtl/common/pkg_cm1_types.sv`, `scripts/run_all_gates.sh`, `artifacts/eda/**` | `rtl/{core,fabric}/**`, `artifacts/workloads/vcd_vectors.*` | Locked SV type/port pkg, ASAP7 5-lib merger + `1x` GDS parity script, Rent's-rule `gen_wire_spef.py`, Yosys+ABC Pareto sweep + OpenSTA 3.2.0 dual-corner & gate-level VCD power driver, EQY RTL↔Gate LEC, `tile_ppa_asap7.json`. |
| **`eng-sys-physics`** | `config/process_params.json`, `config/arch_spec.json`, `src/physics/**`, `artifacts/physics/**` | `artifacts/eda/tile_ppa_asap7.json`, `artifacts/workloads/*.json` | Locked JSON configs, Chiplet-Actuary yield/cost DSE (`N=1..16`, `14nm` vs `7nm` Base, `4` vs `6` HBM3), 3D RC electro-thermal solver (Static Checkerboard + Dynamic `SC-OPF` sensitivity + `3D-SeDRAM` cliff), bottom-up PPA scaler + matched-budget competitor table (`chiplet_system_ppa.json`, `benchmark_comparison.tsv`). |
| **`eng-rtl-core`** | `rtl/core/**`, `verif/golden/**`, `verif/core/**`, `artifacts/verif/core/**` | `rtl/common/pkg_cm1_types.sv` | `mx_bdpu_lane.sv`, `fwht32_unit.sv`, `sr_philox.sv`, `sram_bank_wrap.sv`, `bf16_baseline_lane.sv`; bit-exact Python/PyTorch reference (`verif/golden/bit_exact_ops.py`); Verilator+cocotb (`≥10,000` vecs, 0 mismatches) & SymbiYosys proofs. |
| **`eng-rtl-fabric`** | `rtl/fabric/**`, `verif/fabric/**`, `artifacts/verif/fabric/**` | `rtl/common/pkg_cm1_types.sv`, `rtl/core/**`, `verif/golden/**` | `bpd_gr_lane.sv`, `tt_noc_router.sv`, `shift2_remapper.sv`, `noc_baseline_vc_router.sv`, `tile_top.sv`; Verilator+cocotb integration & SymbiYosys safety/liveness proofs (bijection, `+1b` bypass, lossless Mode L, Plane A 1-cyc collision-free, Plane B XY deadlock-free & credit bounds). |
| **`eng-ai-workload`** | `src/workloads/**`, `artifacts/workloads/**` | `verif/golden/**`, `artifacts/physics/chiplet_system_ppa.json` | Real PyTorch 2.14.1 MPS/CPU Transformer LLM pre-training (BF16 vs naive `MXFP4` vs `Chongming-1` `FWHT-32 + MXFP4/6 + 36b CSA + SR` vs Hopper-14b truncation) + inference PPL + real tensor `BPD-GR` Mode L/P compression & perplexity + ZigZag/roofline Decode & Training co-sim + real activation/weight vectors for gate-level VCD power (`llm_convergence_metrics.json`, `vcd_vectors.npz`). |
| **`eng-viz-cad`** | `src/viz/**`, `artifacts/layout/**`, `reports/figures/**` | `artifacts/{eda,physics,workloads,verif}/**`, `config/*.json` | `gdstk 1.0.2` + `klayout.db` verified hierarchical GDSII (`tile_top.gds`, `compute_chiplet_245mm2.gds`, `base_die_14nm_280mm2.gds`, `chongming1_package_3p5d.gds`) + Nature-grade publication figures (2D CAD + 3D thermal/exploded Blender/Matplotlib visualizations, zero hardcoded metrics). |
| **`verifier`** *(Read-Only)* | `reports/verification_v0_1_0.md`, `artifacts/verif/gate_summary.json` | Entire repository (strictly read-only) | Automated audit & execution of Gates `V-0 .. V-5`, reporting exact pass/fail evidence to Coordinator. |

### 4.2 Locked Inter-Layer JSON / TSV Contracts (`schema_version: "0.1.0"`)
1. **`artifacts/eda/tile_ppa_asap7.json`**:
   `{schema_version, tool_versions, modules: {tile_top, mx_bdpu_lane, bf16_baseline_lane, fwht32_unit, sr_philox, bpd_gr_lane, tt_noc_router, noc_baseline_vc_router, shift2_remapper}, each with {pdk, vt, target_clock_ps, area_um2: {comb, seq, sram_macros, total_cell, placed_util_0p65}, cell_counts: {total, dff, comb, macros}, timing_ss_0p63v_100c: {wns_ps, tns_ps, crit_path_ps, fmax_spef_ghz, fmax_routed_1p15x_ghz, fmax_routed_1p25x_ghz}, timing_tt_0p70v_25c: {wns_ps, crit_path_ps, fmax_spef_ghz}, power_vcd_mw: {vcd_source, vcd_coverage_pct, tt_internal_mw, tt_switching_mw, tt_leakage_mw, ss_leakage_mw, sram_dynamic_mw, sram_leakage_mw}, pareto_sweep: [...]}}`
2. **`artifacts/verif/{core,fabric}/sim_verify_report.json`** & **`formal_proof_report.json`**:
   - Sim: `{schema_version, tasks: [{module, vectors_tested, seed, bit_exact_mismatches, cycles_simulated, status}]}`
   - Formal/LEC: `{schema_version, tasks: [{task_name, module, solver, mode, depth, properties_checked, status, runtime_sec}]}`
3. **`artifacts/physics/chiplet_system_ppa.json`** & **`artifacts/physics/benchmark_comparison.tsv`**:
   - Corner-indexed (`conservative`, `nominal`, `optimistic`) package physics: `{sku, f_op_ss_1p15x_ghz, logic_die_mm2, base_die_mm2, kgd_yield_7nm_pct, kgd_yield_14nm_pct, pkgs_per_7nm_wafer, package_bom_usd, package_tdp_w, peak_tj_logic_c, peak_tj_base_c, peak_tj_hbm_c, peak_heat_flux_w_mm2, tflops: {bf16, mxfp8, mxfp6, w4a8, mxfp4_dense, mxfp4_sp24}, sram_mb, hbm_gb, hbm_raw_bw_tbps, hbm_eff_decode_bw_tbps, hb_3d_bw_tbps, decode_70b_tok_s, decode_70b_tok_s_per_hbm_stack, tflops_per_watt, tflops_per_usd, ablations: [...]}`.
   - `benchmark_comparison.tsv`: Identical columns for `Chongming-1 (P0 4-HBM)`, `Chongming-1-Max (P1 6-HBM)`, `Huawei Ascend 910B`, `Huawei Ascend 910C`, `NVIDIA H100 SXM5`, `NVIDIA B200`, `Groq LPU`, `Cerebras WSE-3`.
4. **`artifacts/workloads/llm_convergence_metrics.json`**:
   - `{schema_version, training_runs: [{name, precision_mode, fwht_on, sr_on, acc_bits, steps, final_train_loss, val_loss, val_ppl, ppl_delta_vs_bf16_pct, grad_norm_max}], codec_benchmarks: [{tensor_type, mode, cr_measured, max_abs_err, theoretical_linf_bound, ppl_delta_pct, net_hbm_energy_saved_pct}], system_workloads: [{workload, decode_tok_s, prefill_tok_s, mfu_pct, tok_s_per_hbm_stack}]}`.

---

## 5. Falsifiable Hypotheses, Matched-Budget Baselines & Hard `DoD` Gates (`V-0..V-5`)

### 5.1 Matched-Budget Reference Baselines (Verified Primary Specs — Dense vs. Sparse Strictly Separated)

| Baseline Accelerator | Process Node | Logic Silicon | On-Pkg SRAM | HBM Stacks / Cap / Raw BW | Dense BF16 / FP8 / FP4 TFLOPS | TDP | Role in Evaluation |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Huawei Ascend 910B** | SMIC 7nm DUV (N+1/2) | `~666 mm²` mono | `~32–48 MB` | `4×` HBM2e / 64 GB / 1.6 TB/s | `320–400` / — / — | 350–400 W | Domestic monolithic DUV baseline |
| **Huawei Ascend 910C** | SMIC 7nm DUV (N+2) | `~800+ mm²` (2-die) | `~64–96 MB` | `8×` HBM2e / 128 GB / 3.2 TB/s | `~780–800` / — / — | ~600–700 W | Primary domestic flagship baseline |
| **NVIDIA H100 SXM5** | TSMC 4N (EUV) | `814 mm²` mono | `50 MB` L2 | `5×` HBM3 / 80 GB / 3.35 TB/s | `989` / `1,979` / `0` | 700 W | Export-controlled EUV reference |
| **NVIDIA B200 (HGX)** | TSMC 4NP (EUV) | `~1,600 mm²` (2-die) | `128 MB` L2 | `8×` HBM3E / 180 GB / 8.0 TB/s | `2,250` / `4,500` / `9,000` | 1,000 W | Global frontier EUV ceiling |
| **Groq LPU** | 14nm SRAM ASIC | `~230–725 mm²` | `230–500 MB` | `0` (SRAM-only) | `~188` / `~750` (INT8) / — | ~375 W | Pure-SRAM inference reference |
| **Cerebras WSE-3** | TSMC 5nm (EUV) | `46,225 mm²` wafer | `44 GB` | External MemoryX | `125,000` (sparse FP16) | 23,000 W | Wafer-scale reference |

### 5.2 Falsifiable Hypotheses (`H1–H5`) & Honest Kill/Pivot Rules
- **`H1` (Silicon PPA on ASAP7 7nm)**: Synthesized `mx_bdpu_lane + fwht32 + sr_philox` achieves **`≥2.2×` `MXFP4 TFLOPS/mm²`** and **`≤0.50×` energy/op** vs. synthesized `bf16_baseline_lane` under OpenSTA `SS` + gate-level VCD; `tt_noc_router` achieves **`≥30%` area reduction** vs. `noc_baseline_vc_router`. *(Honest pivot: report exact measured ratio; if `FWHT-32` exceeds 8% tile area, adjust amortization or pipeline depth cleanly.)*
- **`H2` (Real LLM Numerical Convergence)**: Real PyTorch MPS Transformer pre-training using bit-exact `Chongming-1` arithmetic (`FWHT-32 + MXFP4/MXFP6 + 36b Aligned CSA + Philox SR`) achieves validation perplexity within **`≤1.5%`** of `BF16` baseline, strictly beating both naive unrotated `MXFP4` and Hopper-like 14-bit truncated accumulation! *(Honest pivot: if pure `MXFP4` BWD exceeds 1.5% PPL delta, lock default training recipe to `MXFP4-FWD / MXFP6-BWD` or `W4A6` with full ablation curves.)*
- **`H3` (HBM3 Boundary Compression Honesty)**: `BPD-GR` Mode L achieves **`≥1.35×` strictly lossless CR** on real PyTorch BF16/FP8 activations, KV-caches, or optimizer states (with auto-bypass verified on high-entropy `FWHT-MXFP4` weights, zero double-counting!), and Mode P ($q=1,2$) satisfies its analytical $L_\infty$ error bound with **`<0.5%` PPL delta** and codec energy **`<15%`** of saved HBM I/O energy.
- **`H4` (DUV Yield, Wafer Productivity & 3D Thermal Safety)**: Across Conservative/Nominal/Optimistic SMIC DUV corners, `4 × [1-on-1]` (`245 mm²` 7nm Logic-TOP + `280 mm²` 14nm Base-BOTTOM + `4×` CXMT HBM3) delivers **`≥1.6×` flagship packages per SMIC 7nm wafer** and **`≥2.5×` Decode `tok/s` per HBM stack** vs. Ascend 910C, while maintaining converged steady-state **`T_logic ≤ 95 °C`**, **`T_base ≤ 105 °C`**, **`T_HBM ≤ 85 °C`** under Cold-Plate DLC.
- **`H5` (Formal Safety & Gate Equivalence)**: 100% `PASS` (zero `FAIL`/`UNKNOWN`) across SymbiYosys (`Shift-2` bijection, `BPD-GR` lossless round-trip & `+1b` bound, `TT-NoC` Plane A 1-cyc collision-free & Plane B XY deadlock-freedom/credit bounds, `MX-BDPU` zero-skip equivalence) AND `eqy` RTL-to-ASAP7-gate equivalence on arithmetic leaf blocks.

### 5.3 Mandatory Hardware/EDA Definition-of-Done Gates (`V-0 .. V-5`, Audited by Read-Only `@verifier`)

| Gate | Name | Exact Automated Pass Criterion |
| :--- | :--- | :--- |
| **`V-0`** | **Provenance & Zero-Hardcoding** | AST/grep audit confirms zero hardcoded PPA, loss, or competitor outputs in plotting/reporting scripts; all outputs link to raw tool logs + `manifest.json` (git SHA, tool versions, seeds, timestamps). |
| **`V-1`** | **Physical Conservation & PDK Parity** | (a) `asap7` (`1ps/1ff/1pW`) vs. `fakeram7` (`1ns/1pf/1uW`) unit isolation verified; (b) `gdstk` cell bbox matches `1x` LEF `SIZE` `<0.1%`; (c) OpenSTA gate-level VCD coverage **`≥80%`**; (d) Area & power conservation exact; (e) 3D thermal fixed-point converged (`|ΔT|<0.1°C`) with $T_{\text{logic}}\le 95^\circ\text{C}$, $T_{\text{base}}\le 105^\circ\text{C}$, $T_{\text{HBM}}\le 85^\circ\text{C}$. |
| **`V-2`** | **Bit-Exact RTL Parity & Gate LEC** | Verilator 5.055 + cocotb passes `≥10,000` vectors/module with **0 bit mismatches** vs. `verif/golden/bit_exact_ops.py`; `eqy` proves **100% `PASS`** RTL $\equiv$ ASAP7 gate netlist on leaf arithmetic modules. |
| **`V-3`** | **Formal Safety & Liveness** | SymbiYosys (`bitwuzla`/`z3`) returns **100% `PASS`** (zero `FAIL`, zero `UNKNOWN`/`TIMEOUT`) across all `.sby` properties in `H5`. |
| **`V-4`** | **Honest Corners, Ablations & Uncertainty** | Dual-corner `SS (0.63V/100°C)` + `TT (0.70V/25°C)`, routed wire derates (`1.00×/1.15×/1.25×`), DUV corners (`cons/nom/opt`), and **full one-by-one ablation tables** (P1–P4 + `FWHT-32`/SR/CSA/BPD-GR/Static-vs-Dynamic-SC-OPF) reported with zero cherry-picking. |
| **`V-5`** | **Clean-Room Repro & CAD/Pixel Audit** | `scripts/run_all_gates.sh` reproduces cleanly on M5 Max; `klayout.db` / `gdstk` verifies zero illegal overlaps/keepout violations on `.gds` files; rendered CAD & Nature-grade PNG/PDF figures pass visual pixel audit. |

---

## 6. Round 3 Unanimous Council Sign-Off (`[AGREE v0.1.0]` — SEALED 5/5)

- `council-chair`: **`[AGREE v0.1.0]`** (Signed — 2026-12-13, Board `#15`)
- `council-process-pkg`: **`[AGREE v0.1.0]`** (Signed — 2026-12-13, Board `#16`)
- `council-xdomain`: **`[AGREE v0.1.0]`** (Signed — 2026-12-13, Board `#17`)
- `council-arch`: **`[AGREE v0.1.0]`** (Signed — 2026-12-13, Board `#18`)
- `council-eda-rtl`: **`[AGREE v0.1.0]`** (Signed — 2026-12-13, Board `#19`)
