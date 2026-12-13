# Round 1 Position Paper — End-to-End Local EDA, RTL & Formal Verification Architecture

- **Seat**: `council-eda-rtl` (EDA Flow, RTL Implementation & Formal Verification Specialist)
- **Council**: Neon Council v0.1.0 — DUV-Constrained Groundbreaking AI GPU & Executable Local ASIC Pipeline
- **Host Baseline**: Apple Mac Studio (Apple M5 Max, 18-core CPU, 40-core Metal 4 GPU, 64 GB Unified Memory, native `darwin-arm64`, zero Docker dependency)
- **Date**: 2026-12-13

---

## 1. Executive Summary & Core Thesis

Most academic and speculative AI chip proposals fail Reviewer #2 scrutiny for one fatal reason: **their PPA numbers (area, $f_{\max}$, power, die yield) are disconnected spreadsheets, and their hardware innovations are never proven synthesizable, deadlock-free, or numerically convergent in real training**.

Our workspace on Apple Silicon M5 Max already hosts a complete, native `darwin-arm64` open-source silicon design stack (**Yosys 0.71+243 + slang 12.1.0 + ABC + EQY**, **Verilator 5.055**, **SymbiYosys 0.71 + Bitwuzla 0.9.1 + Z3 4.15.5**, **OpenSTA 3.2.0 source**, **ASAP7 7nm FinFET PDK + 17 FakeRAM7 SRAM macros + Sky130HD**, **PyTorch 2.14.1 MPS**, and **`gdstk`**). We therefore propose a **zero-thin-air, 4-Layer Closed-Loop Local EDA Pipeline** where:

1. **Every core hardware innovation** (microscaling MAC + block-exact accumulator, online Hadamard/rotation or sparsity unit, boundary compression codec, credit-based defect-tolerant NoC router + collective engine) is written in **synthesizable IEEE 1800-2017 SystemVerilog**, verified **bit-for-bit** against PyTorch operators in **Verilator 5 + cocotb**, and **formally proven** deadlock-/overflow-free in **SymbiYosys (`bitwuzla`/`z3`)** plus RTL-to-gate **equivalence-checked (`eqy`)**.
2. **Every silicon area ($\mu\text{m}^2$), critical-path frequency ($f_{\max}$), and dynamic/leakage power (mW) anchor** comes directly from **Yosys + ABC synthesis** onto **ASAP7 7nm FinFET Liberty (`.lib`)** followed by **OpenSTA 3.2.0** timing and VCD-annotated switching power analysis (with explicit ASAP7 wire RC parasitics, dual `SS 0.63V/100°C` & `TT 0.70V/25°C` corners, and explicit ASAP7-to-SMIC-DUV calibration factors locked with `council-process-pkg`).
3. **Every physical layout claim** is materialized into real hierarchical **GDSII (`.gds`)** files via **`gdstk`** anchored to actual ASAP7 standard-cell & `fakeram7` footprints, spare-tile bypass tracks, and 3D Cu-Cu hybrid-bond keepout arrays.
4. **Every AI training & inference claim** is validated on **PyTorch MPS** using the exact bit-accurate operators proven equivalent to our RTL, feeding real activation/weight toggle traces back into Verilator VCD power estimation and Layer 1 thermal/yield closure.

---

## 2. Verified Local M5 Max Toolchain Audit & 6 Critical ASAP7 Pitfalls Caught

Direct inspection of `.eda_tools/` confirmed the exact native `darwin-arm64` binaries, PDK libraries, and reference repos available locally:

| Component | Verified Local Path / Artifact | Verified Version / Details | Role in 4-Layer Pipeline |
| :--- | :--- | :--- | :--- |
| **Synthesis & Frontend** | `.eda_tools/oss-cad-suite/bin/yosys` + `share/yosys/plugins/slang.so` + `yosys-abc` + `yosys-filterlib` | **Yosys 0.71+243**, **slang 12.1.0**, native `aarch64-apple-darwin` | IEEE 1800-2017 SV elaboration (`read_slang`), `booth` multiplier mapping, `dfflibmap`, timing-driven `abc -D <ps>` |
| **Formal & LEC** | `.eda_tools/oss-cad-suite/bin/{sby,bitwuzla,z3,pono,rIC3,eqy}` | **SBY v0.71-7**, **Bitwuzla 0.9.1**, **Z3 4.15.5**, **EQY** | BMC/k-induction safety & liveness proofs (NoC, credits, arithmetic, codec) + RTL-to-gate equivalence (`eqy`) |
| **Cycle-Accurate Sim** | `.eda_tools/oss-cad-suite/bin/{verilator,iverilog}` + `cocotb` | **Verilator 5.055 devel** (multi-threaded C++), `cocotb` | Bit-exact RTL vs. PyTorch co-sim & realistic GEMM/KV-cache VCD/SAIF activity capture |
| **Static Timing & Power** | `.eda_tools/repos/OpenSTA` (to compile natively in `eng-eda-infra`) | **OpenSTA v3.2.0** (`VcdReader.cc`, `SaifReader.cc`, `EstimateParasitics.cc`, `CcsCeffDelayCalc.cc`) | Dual-corner `SS`/`TT` timing (`report_checks`, WNS/TNS/$f_{\max}$) + VCD-annotated `report_power` |
| **7nm FinFET PDK** | `.eda_tools/repos/OpenROAD-flow-scripts/flow/platforms/asap7/` | `asap7sc7p5t_28` (RVT/LVT/SLVT/SRAM; NLDM & CCS; `1x` LEF; GDS; 17 `fakeram7` `.lib`/`.lef`) | Standard-cell synthesis, SRAM macro black-boxing, physical RC model (`setRC.tcl`), GDSII cell geometry |
| **Cross-Node Control** | `.../flow/platforms/sky130hd/` | `sky130_fd_sc_hd__tt_025C_1v80.lib` | Sanity check & cross-node scaling validation (130nm vs 7nm) |
| **Layout & AI Compute** | `gdstk`, `/Users/nelsonpence/py/conda/bin/python3` (`PyTorch 2.14.1 MPS`) | Metal 40-core GPU (`mps: True`), 18-core CPU (`float64`) | Hierarchical GDSII generation (`gdstk`), 3D thermal/yield DSE, real LLM training & inference |
| **Reference Baselines** | `.eda_tools/repos/{chiplet-actuary,zigzag,vortex}` | Cloned locally | Calibrated yield/cost (`chiplet-actuary`), dataflow mapping (`zigzag`), RISC-V GPGPU ISA/microarch (`vortex`) |

### Six Real ASAP7/Yosys/OpenSTA Pitfalls Caught From Direct PDK Inspection

Inspecting the actual local ASAP7 files (`config.mk`, `setRC.tcl`, `asap7_tech_1x_201209.lef`, `asap7sc7p5t_SIMPLE_RVT_*.lib.gz`, `fakeram7_256x256.lib`) revealed **six severe failure modes** that silently corrupt open-source ASAP7 flows if unguarded:

1. **Five-File Split & Gzipped NLDM Standard-Cell Libraries**:
   - Each ASAP7 `(VT, corner)` library is split across five files: `AO` (`.lib.gz`), `INVBUF` (`.lib.gz`), `OA` (`.lib.gz`), `SIMPLE` (`.lib.gz`), and `SEQ` (`.lib`, uncompressed).
   - **Rule**: Build a deterministic preprocessing script (`eda/scripts/prep_asap7_lib.py`) that gunzips and merges ONLY the 5 matching-unit `asap7sc7p5t` sub-libraries per `(VT, corner)` into `.eda_tools/pdk/asap7_merged/asap7sc7p5t_{RVT,LVT,SLVT}_{TT,SS,FF}.lib`, while stripping `DONT_USE_CELLS` (`*x1p*_ASAP7*`, `*xp*_ASAP7*`, `SDF*`, `ICG*` unless clock-gating is explicitly enabled) per ORFS `config.mk` L24–L29.

2. **Mixed-Unit Liberty Trap (`1ps/1ff/1pW` vs. `1ns/1pf/1uW` — $1000\times$ / $10^6\times$ Hazard!)**:
   - Direct header audit proved `asap7sc7p5t_*` defines `time_unit: "1ps"`, `capacitive_load_unit (1,ff)`, `leakage_power_unit: "1pW"`, whereas `fakeram7_256x256.lib` defines **`time_unit: "1ns"`, `capacitive_load_unit (1,pf)`, `leakage_power_unit: "1uW"`**!
   - **Rule**: **NEVER** concatenate `fakeram7_*.lib` into the standard-cell merged `.lib`. Load `fakeram7_*.lib` strictly as separate Liberty files in both Yosys (`read_liberty -lib`) and OpenSTA (`read_liberty`), letting OpenSTA's per-library unit converter (`liberty/Units.cc`) normalize units cleanly.

3. **Stale `config.mk` Temperature vs. Actual Corner PVT & AI GPU Thermal Realism**:
   - While ORFS `config.mk` lists `TC_TEMPERATURE = 0C`, the actual Liberty headers are:
     - **TT (Typical)**: `PVT_0P7V_25C` ($V_{dd}=0.70\text{ V}, T=25\,^\circ\text{C}$)
     - **SS (Worst-Case Sign-Off)**: `PVT_0P63V_100C` ($V_{dd}=0.63\text{ V}, T=100\,^\circ\text{C}$)
     - **FF (Best-Case)**: `PVT_0P77V_25C` ($V_{dd}=0.77\text{ V}, T=25\,^\circ\text{C}$)
   - **Rule**: An AI GPU under heavy GEMM load operates at $T_j \approx 85\text{–}95\,^\circ\text{C}$ (never $25\,^\circ\text{C}$). Therefore:
     - **Frequency ($f_{\max}$), WNS, and TNS sign-off MUST use the `SS (0.63V, 100°C)` corner** (with `TT` reported alongside for reference).
     - **Power reporting MUST report both `TT (0.70V, 25°C)` and thermally derated `Tj_op` power**, where leakage scales smoothly from Liberty-measured $P_{\text{leak}}(25\,^\circ\text{C})$ and $P_{\text{leak}}(100\,^\circ\text{C})$ to the Layer 1 steady-state junction temperature $T_j$ (coupled fixed-point iteration between Layer 3 power and Layer 1 3D thermal solver!).

4. **Post-Synthesis Zero-Wire-Load Optimism & Unregistered I/O Path Distortion**:
   - Running OpenSTA on a post-synthesis netlist with zero wire parasitics overestimates $f_{\max}$ by 25–40%.
   - **Rule**: Every OpenSTA script MUST:
     1. Apply ASAP7's actual wire RC model from `setRC.tcl`:
        ```tcl
        set_wire_rc -signal -resistance 2.65684E-02 -capacitance 1.65790E-01
        set_wire_rc -clock  -resistance 2.14161E-02 -capacitance 1.45426E-01
        ```
     2. Set realistic driver/load (`BUFx2_ASAP7_75t_R`, `ABC_LOAD_IN_FF = 3.898` fF) and `set_clock_uncertainty 50` (50 ps skew + PLL jitter in 1ps units).
     3. Partition timing paths using ORFS `constraints.sdc` `group_path` discipline (`reg2reg` for true macro $f_{\max}$ closure; `in2reg` / `reg2out` budgeted separately at $\le 20\%$ of $T_{\text{clk}}$).
     4. Report an honest **Post-P&R Wire-Congestion Sensitivity Band** ($\times 1.00$ post-synth w/ `set_wire_rc`, $\times 1.15$ nominal routed derate, $\times 1.25$ congested 7nm DUV routing derate) so our headline $f_{\max}$ uses the **$\times 1.15$ routed-derated SS value**, never raw zero-wire synthesis delay!

5. **ASAP7 1x LEF vs. Potential 4x GDS Scale Mismatch**:
   - ORFS `asap7_tech_1x_201209.lef` declares `DATABASE MICRONS 1000` (true `1x` physical $\mu\text{m}$), whereas legacy ASU ASAP7 `.gds` files were historically drawn at `4x` scale.
   - **Rule**: Before emitting any chiplet GDSII, `eng-eda-infra` MUST run an automated `gdstk` vs. LEF `SIZE` parity check on `asap7sc7p5t_28_R_220121a.gds` (comparing e.g. `INVx1_ASAP7_75t_R` and `DFFHQNx1_ASAP7_75t_R` bounding boxes in `.gds` against `.lef`), applying an exact programmatic scale factor (`0.25` if GDS is 4x, `1.0` if 1x) and enforcing `<0.1%` area parity under Gate `V-1`.

6. **Arithmetic Synthesis Quality (`slang.so` + `booth` + `cells_adders_R.v` + `abc -D` Sweep)**:
   - Native `read_verilog -sv` breaks on modern SystemVerilog structs/packages; unguided `synth` maps multipliers poorly; a single arbitrary clock period hides the real PPA knee.
   - **Rule**: Standardize the Yosys recipe:
     - Elaborate via `yosys -m slang` (`read_slang --top <mod> ...`).
     - Run `synth -top <mod> -flatten` with explicit `booth; opt` (Radix-4 Booth partial products) and ASAP7 adder techmap (`techmap -map .../yoSys/cells_adders_{R,L,SL}.v` utilizing `FAx1_ASAP7_75t_R` / `HAxp5_ASAP7_75t_R`).
     - Map FFs via `dfflibmap -dont_use SDF* -liberty <merged_lib>` and combinational logic via `abc -D <target_ps> -liberty <merged_lib> -constr <abc.constr>` (with `ABC_LOAD_IN_FF = 3.898`), sweeping `<target_ps>` across 4–5 clock targets (e.g., `500, 625, 750, 1000 ps` = `2.0, 1.6, 1.33, 1.0 GHz`) plus `RVT` vs. `LVT` comparison to locate the true Pareto-optimal operating point!

---

## 3. The 4-Layer Closed-Loop Local EDA & Design Pipeline

```
┌────────────────────────────────────────────────────────────────────────────┐
│ LAYER 1: System Physics, DUV Yield/Cost & 3D Electro-Thermal DSE           │
│  [chiplet-actuary calibrated to SMIC DUV N+2/N+3 vs TSMC N4P + 3D RC       │
│   thermal solver + spare-tile harvesting + HBM3/3D-HB bandwidth solver]    │
│      │ process_params.json (DUV κ_area, κ_sram, D0, R_th, T_max)           │
│      ▼                                                        ▲            │
│ ┌───────────────────────────────────────────────────────────┐ │            │
│ │ LAYER 2: Synthesizable SV RTL + Verilator/cocotb + Formal │ │            │
│ │  • Core Compute Tile (MXFP MAC + Acc + Sparsity/Rotation) │ │            │
│ │  • Boundary Codec Engine (Microscaling/Delta/Zero-Run)    │ │            │
│ │  • Defect-Tolerant Credit NoC Router + Collective Unit    │ │            │
│ │  • Verilator 5.055 + cocotb ↔ PyTorch bit-exact parity    │ │            │
│ │  • SymbiYosys (bitwuzla/z3) proofs + EQY RTL↔Gate LEC     │ │            │
│ └─────────────────────────┬─────────────────────────────────┘ │            │
│                           │ synth-clean SV + VCD traces       │            │
│                           ▼                                   │            │
│ ┌───────────────────────────────────────────────────────────┐ │            │
│ │ LAYER 3: Physical Synthesis, STA/Power & GDSII Layout     │ │            │
│ │  • Yosys (slang + booth + cells_adders) + ABC (ASAP7 7nm) │─┤ tile_ppa   │
│ │  • OpenSTA 3.2.0 (SS 0.63V/100C + TT 0.70V/25C + VCD pwr) │ │ _asap7.json│
│ │  • Calibrated Tile→Chiplet→Package PPA Scaling (no magic) │ │            │
│ │  • gdstk Hierarchical GDSII (Tile + Chiplet + 2.5D/3D)    │ │            │
│ └─────────────────────────┬─────────────────────────────────┘ │            │
│                           │ calibrated TFLOPS, BW, W, T_j     │            │
│                           ▼                                   │            │
│ ┌───────────────────────────────────────────────────────────┐ │            │
│ │ LAYER 4: Real PyTorch MPS LLM Training/Inference & Co-Sim │ │            │
│ │  • Bit-exact MXFP/Rotation/SR Training & Prefill/Decode   │─┘ real       │
│ │  • Transformer loss/PPL vs BF16 + ablation suite          │   tensor     │
│ │  • ZigZag/roofline + cycle-accurate trace system co-sim   │   VCD stimuli│
│ └───────────────────────────────────────────────────────────┘              │
└────────────────────────────────────────────────────────────────────────────┘
```

### 3.1 Layer 2 — Synthesizable SystemVerilog RTL & Dual Verification Strategy

Rather than synthesizing toy 4-bit adders OR attempting an unfinishable 500k-line full-chip GPGPU tapeout in one sprint, we target a **complete, industrial-fidelity, parameterized Core Compute Tile (`rtl/core/` + `rtl/fabric/`)** representing every unique architectural block of the flagship GPU (final module names locked with `council-arch` & `council-xdomain` in Round 2):

1. **Compute Slice (`rtl/core/`)**:
   - `mxfp_mac_pe.sv`: Microscaling MAC PE supporting `MXFP8 (E4M3/E5M2)`, `MXFP6 (E3M2/E2M3)`, and `MXFP4 (E2M1)` with shared `E8M0` block scale (OCP MX v1.0 spec), optional 2:4 structured zero-skip gating, and exact block-aligned integer/Kulisch superaccumulator reduction to FP32/BF16 + hardware LFSR Stochastic Rounding (`sr_unit.sv`) for weight/gradient updates.
   - `hadamard_rot_unit.sv` *(if retained by Council in Round 2)*: Pipelined radix-2 Fast Walsh-Hadamard Transform (`N=16` or `N=32`) butterfly unit (`O(N log N)` add/sub + shift, zero multipliers!) for online outlier suppression prior to `MXFP4/MXFP6` quantization.
   - `tensor_tile_core.sv`: Parameterized $4\times 4$ (for fast Verilator/SBY) and $8\times 8$ (for ASAP7 PPA synthesis) systolic/vector tile with double-buffered `fakeram7` SRAM wrappers (`sram_bank_wrap.sv` mapping cleanly to `fakeram7_256x256` / `fakeram_512x128` macros!).
2. **Memory-Boundary Codec & NoC Fabric (`rtl/fabric/`)**:
   - `mem_codec_engine.sv`: Synthesizable streaming codec at the 3D hybrid-bond / HBM boundary (zero-run / exponent-shared delta / bit-plane packing with deterministic cycle latency and ready/valid backpressure).
   - `noc_router_bypass.sv`: 5-port credit-based XY/DOR wormhole router with **spare-column/tile defect-bypass muxing** (virtual-to-physical coordinate remapping register, 0-cycle or 1-cycle deterministic bypass) and **in-network reduction ALU** (BF16/FP32 AllReduce accumulation on the fly).
3. **Top-Level Synthesizable Tile (`rtl/tile_top.sv`)**: Instantiates `tensor_tile_core` + `sram_bank_wrap` (`fakeram7`) + `mem_codec_engine` + `noc_router_bypass`, providing the exact physical silicon building block for Layer 3 Yosys + OpenSTA + `gdstk`.

#### Verification & Formal Proof Matrix

| Verification Engine | Target Modules | Properties Verified / Method | Pass Criterion |
| :--- | :--- | :--- | :--- |
| **Verilator 5.055 + cocotb ↔ PyTorch Golden** | All leaf blocks + `tile_top` | Bit-exact cycle-accurate co-sim (`>=10,000` randomized + edge-case vectors: subnormals, NaN/Inf/sat, zero-skip, backpressure stalls, defect-bypass maps) + real Transformer activation slice -> dumps `tile_gemm.vcd` for OpenSTA power! | **0 bit mismatches** vs. PyTorch bit-exact reference model (`src/golden/bit_exact_ops.py`) |
| **SymbiYosys (`sby` + `bitwuzla`/`z3`)** | `noc_router_bypass`, `mem_codec_engine`, `mxfp_mac_pe`, `hadamard_rot_unit` | 1) **NoC Safety & Liveness (`prove` k-induction)**: credit invariant $0 \le c \le D$, grant mutex (`$onehot0(gnt)`), no packet drop/duplication, bounded grant latency (starvation-free), functional equivalence under 1-tile/column defect remap.<br>2) **Arithmetic & Codec (`bmc` + `prove`)**: zero-skip exact equivalence (`out_skip == out_dense`), codec decode(encode(x)) lossless or $\le \epsilon_{\max}$ distortion bound, exponent-alignment overflow freedom, Hadamard involution property ($H(H(x)) = N \cdot x$). | **100% `PASS`** across all `.sby` tasks (zero `FAIL`, zero `UNKNOWN`/`TIMEOUT`) |
| **EQY (`eqy` / `imctk`)** | `mxfp_mac_pe`, `hadamard_rot_unit`, `sr_unit` | Formal **RTL-to-ASAP7-Gate-Level Equivalence Checking** comparing SystemVerilog RTL against Yosys+ABC mapped ASAP7 netlist | **100% `PASS`** (mathematical proof synthesis preserved semantics) |

### 3.2 Layer 3 — Zero-Thin-Air Calibrated Tile-to-Chiplet PPA & GDSII Methodology

A common Reviewer #2 objection is: *"ASAP7 is a predictive EUV-era 7nm FinFET PDK, not SMIC 7nm DUV N+2/N+3, and a single tile isn't a full chiplet."* We defeat this objection with complete mathematical transparency:

1. **Direct Silicon Measurement on ASAP7 (`tile_ppa_asap7.json`)**:
   - **Yosys `stat -liberty`** extracts exact standard-cell count, sequential vs. combinational breakdown, and raw cell area $A_{\text{cell,asap7}}$ ($\mu\text{m}^2$).
   - **OpenSTA 3.2.0** (with ASAP7 `setRC.tcl` wire parasitics + `fakeram7` macro `.lib`s) extracts:
     - `SS (0.63V, 100°C)` and `TT (0.70V, 25°C)` critical-path delay $t_{\text{crit}}$ (`reg2reg`), WNS, TNS, and routed-derated $f_{\max} = 1 / (1.15 \cdot t_{\text{crit,SS}})$.
     - VCD-annotated switching power $P_{\text{sw}}$, internal power $P_{\text{int}}$, and leakage power $P_{\text{leak}}$ (both `TT` and `SS`, plus default-activity `0.15` cross-check to flag any unannotated VCD scope bugs!).
2. **Explicit Calibrated Scaling from Synthesized Tile $\to$ DUV Compute Chiplet $\to$ 3D/2.5D Package**:
   - **Logic Area Calibration**:
     $$A_{\text{logic,tile}}^{\text{DUV}} = \frac{A_{\text{cell,asap7}}}{\rho_{\text{util}}} \cdot \kappa_{\text{logic}}^{\text{DUV/ASAP7}}$$
     where $\rho_{\text{util}} = 0.65$ (matching ORFS ASAP7 `PLACE_DENSITY = 0.60–0.65`) and $\kappa_{\text{logic}}^{\text{DUV/ASAP7}} > 1$ is the **explicitly cited density ratio** between SMIC N+2/N+3 193i DUV logic density and ASAP7 7.5T logic density (locked with `council-process-pkg`, with conservative/nominal/optimistic corners!).
   - **SRAM Area Calibration**:
     $$A_{\text{sram,tile}}^{\text{DUV}} = C_{\text{sram}} \cdot a_{\text{bit,DUV}} \cdot \eta_{\text{macro\_ovh}}^{-1}$$
     using real `fakeram7` macro area/energy as the ASAP7 baseline AND explicitly substituting SMIC DUV 6T bitcell area ($a_{\text{bit,DUV}}$, $\mu\text{m}^2$/bit) so the DUV SRAM wall is modeled honestly rather than masked by EUV SRAM density!
   - **Chiplet & Package Aggregation** (all overheads itemized, zero hidden fudge factors):
     - Active compute tiles $N_{\text{act}}$ + spare harvesting tiles $N_{\text{spare}}$ (yielded via `chiplet-actuary` negative-binomial model in Layer 1) + Chiplet NoC spine + 3D Cu-Cu hybrid-bond TSV/pad keepout + UCIe/Die-to-Die PHY + HBM3 PHY/controller + Clock/PDN/Test ring ($\sim 8\text{–}12\%$ explicit die periphery budget).
     - Power aggregation sums VCD-calibrated tile active/leakage power (scaled to operating $V_{dd}, f, T_j$) + SRAM dynamic/leakage + NoC/hybrid-bond transfer energy ($\text{pJ/bit} \times \text{BW}$) + HBM3/D2D PHY power, iterating with Layer 1's 3D thermal resistance matrix until $|T_j^{(k+1)} - T_j^{(k)}| < 0.1\,^\circ\text{C}$!
3. **Real Hierarchical GDSII Generation (`layout/gen_chiplet_gds.py` via `gdstk`)**:
   - **Level 0 (Standard Cell & Macro Verification)**: Imports real cell polygons from `asap7sc7p5t_28_R_220121a.gds` (after verified `1x` scale check!) and `fakeram7` macro bounding boxes from `.lef`.
   - **Level 1 (`tile_top.gds`)**: Real floorplanned tile layout placing `tensor_tile_core` standard-cell macro region (exact synthesized area / $\rho_{\text{util}}$), `fakeram7` SRAM banks with M4 pin halos, `mem_codec_engine`, `noc_router_bypass`, and M5/M6 PDN stripes + 3D Cu-Cu hybrid-bond landing pad grid.
   - **Level 2 (`compute_chiplet.gds`)**: Full chiplet array of $N_{\text{act}} + N_{\text{spare}}$ instantiated `tile_top` references (`gdstk.Reference`), redundant column bypass channels, perimeter D2D/UCIe & HBM PHYs, and seal ring.
   - **Level 3 (`package_3d_2p5d.gds`)**: Multi-chiplet 2.5D interposer + stacked 3D memory/SRAM tier overlay + domestic HBM3 stacks, exported as both inspectable `.gds` and publication-grade vector/PNG CAD plots!

---

## 4. Proposed Repository Layout & Locked Cross-Layer Schemas

Designed specifically for **disjoint parallel file ownership** (`Write Lock` per Phase 2 worker):

```text
芯片设计/
├── config/
│   ├── process_params.json          # [LOCKED] SMIC DUV vs TSMC N4P, HB, HBM3, thermal (Layer 1)
│   └── arch_spec.json               # [LOCKED] Flagship GPU topology, tile dims, numerics (Charter)
├── eda/                             # [Owner: eng-eda-infra]
│   ├── scripts/
│   │   ├── build_opensta.sh         # Native macOS arm64 OpenSTA 3.2.0 build
│   │   ├── prep_asap7_lib.py        # Merge 5 NLDM libs, strip DONT_USE, verify units & 1x GDS
│   │   ├── run_yosys_asap7.py       # Parameterized Yosys+slang+booth+ABC sweep driver
│   │   └── run_opensta.py           # Dual-corner SS/TT timing + VCD power + JSON parser
│   └── constraints/
│       └── tile_base.sdc            # ASAP7 1ps SDC template (reg2reg/in2reg/reg2out groups)
├── rtl/
│   ├── core/                        # [Owner: eng-rtl-core]
│   │   ├── pkg_gpu_types.sv         # Shared SV structs/params
│   │   ├── mxfp_mac_pe.sv           # MXFP8/6/4 MAC + 2:4 skip + block-exact accumulator
│   │   ├── sr_unit.sv               # Hardware LFSR stochastic rounding
│   │   ├── hadamard_rot_unit.sv     # Online Walsh-Hadamard butterfly (if approved R2)
│   │   ├── sram_bank_wrap.sv        # Behavioral sim + fakeram7 blackbox synthesis wrapper
│   │   └── tensor_tile_core.sv      # Parameterized PE array + double-buffered SRAM
│   └── fabric/                      # [Owner: eng-rtl-fabric]
│       ├── mem_codec_engine.sv      # Boundary microscaling/delta/zero-run streaming codec
│       ├── noc_router_bypass.sv     # Credit-based XY router + spare-bypass + AllReduce ALU
│       └── tile_top.sv              # Integrated Core Compute Tile (synthesizable top)
├── verif/
│   ├── golden/                      # [Owner: eng-rtl-core] Bit-exact Python/PyTorch ref ops
│   ├── cocotb/                      # [Owner: eng-rtl-core & eng-rtl-fabric, split by test_*]
│   ├── formal/                      # [Owner: eng-rtl-fabric (noc/codec) & eng-rtl-core (mac)]
│   └── eqy/                         # [Owner: eng-eda-infra] RTL-vs-ASAP7-gate LEC configs
├── src/
│   ├── physics/                     # [Owner: eng-sys-physics] Yield/Cost/3D-Thermal/PPA scaler
│   ├── workloads/                   # [Owner: eng-ai-workload] PyTorch MPS LLM train/infer + co-sim
│   └── viz/                         # [Owner: eng-viz-cad] gdstk GDSII + Nature-grade figures
├── artifacts/                       # Immutable machine-generated outputs (JSON/TSV/GDS/logs)
│   ├── eda/                         # yosys logs, netlists, sta reports, tile_ppa_asap7.json
│   ├── verif/                       # sim_verify_report.json, formal_proof_report.json, VCDs
│   ├── physics/                     # chiplet_system_ppa.json, thermal_map.npz, yield_sweep.tsv
│   ├── workloads/                   # llm_convergence_metrics.json, workload_trace_summary.json
│   └── layout/                      # tile_top.gds, compute_chiplet.gds, package_3d_2p5d.gds
└── reports/                         # Council docs, lab notebook, final technical report
```

### Locked Inter-Layer JSON / TSV Contracts

1. **`artifacts/eda/tile_ppa_asap7.json`** (Layer 3 $\to$ Layer 1 & Layer 4):
   ```json
   {
     "schema_version": "0.1.0",
     "module": "tile_top",
     "pdk": "asap7sc7p5t_28",
     "vt": "RVT",
     "target_clock_ps": 625.0,
     "tool_versions": {"yosys": "...", "opensta": "3.2.0", "verilator": "5.055"},
     "area_um2": {"combinational": 0.0, "sequential": 0.0, "sram_macros": 0.0, "total_cell": 0.0, "placed_util_0p65": 0.0},
     "cell_counts": {"total": 0, "dff": 0, "comb": 0, "macros": 0},
     "timing_ss_0p63v_100c": {"wns_ps": 0.0, "tns_ps": 0.0, "crit_path_ps": 0.0, "fmax_raw_ghz": 0.0, "fmax_routed_1p15x_ghz": 0.0, "fmax_routed_1p25x_ghz": 0.0},
     "timing_tt_0p70v_25c": {"wns_ps": 0.0, "tns_ps": 0.0, "crit_path_ps": 0.0, "fmax_raw_ghz": 0.0},
     "power_vcd_mw": {"vcd_source": "...", "vcd_coverage_pct": 0.0, "tt_internal_mw": 0.0, "tt_switching_mw": 0.0, "tt_leakage_mw": 0.0, "ss_leakage_mw": 0.0, "sram_dynamic_mw": 0.0, "sram_leakage_mw": 0.0},
     "pareto_sweep": [{"target_ps": 500, "area_um2": 0.0, "fmax_ss_ghz": 0.0, "power_mw": 0.0}]
   }
   ```
2. **`artifacts/verif/sim_verify_report.json`** & **`formal_proof_report.json`** (Layer 2 $\to$ Gates `V-2`, `V-3`):
   - `sim_verify_report.json`: `{module, vectors_tested, seed, bit_exact_mismatches, cycles_simulated, vcd_path, vcd_signal_toggles, status}`
   - `formal_proof_report.json`: `{task_name, module, solver, mode ("prove"|"bmc"|"cover"|"eqy"), depth, properties_checked, status ("PASS"|"FAIL"), runtime_sec}`
3. **`artifacts/physics/chiplet_system_ppa.json`** & **`benchmark_comparison.tsv`** (Layer 1+3+4 $\to$ Final Report):
   - Full die/chiplet/package breakdown (`die_area_mm2`, `kgd_yield_pct`, `harvested_yield_pct`, `wafer_cost_usd`, `package_tdp_w`, `peak_tj_c`, `peak_heat_flux_w_mm2`, `mxfp8_tflops`, `mxfp4_tflops`, `hbm_eff_bw_tbps`, `hb_3d_bw_tbps`, `tflops_per_watt`, `tflops_per_dollar`) alongside identically computed matched-budget competitors (`H100 SXM5`, `B200`, `Ascend 910B`, `Ascend 910C`, `Groq LPU`, `Cerebras WSE-3`).
4. **`artifacts/workloads/llm_convergence_metrics.json`** (Layer 4 $\to$ Final Report & Ablations):
   - `{model_config, precision_mode, hadamard_on, sr_on, train_steps, final_train_loss, val_ppl, ppl_delta_vs_bf16_pct, grad_norm_max, prefill_tok_s, decode_tok_s_per_hbm_stack, kv_compression_ratio}`.

---

## 5. Hardware/EDA Integrity & Verification Gates (`V-0` .. `V-5`)

No claim enters the final report or figures unless the read-only `@verifier` passes all six automated gates:

| Gate | Name | Exact Automated Pass Criteria |
| :--- | :--- | :--- |
| **`V-0`** | **Provenance & Zero-Hardcoding** | Static audit (`grep`/AST) confirms zero hardcoded PPA/loss/benchmark constants in reporting/plotting scripts; every metric traces to raw EDA/sim/PyTorch logs + `manifest.json` (git SHA, tool versions, seeds, timestamps). |
| **`V-1`** | **Physical Conservation & Scale Parity** | (a) ASAP7 vs. `fakeram7` unit isolation verified; (b) `gdstk` GDS cell area matches LEF `SIZE` within `<0.1%`; (c) Area conservation ($\sum A_{\text{blocks}}/\rho_{\text{util}} \le A_{\text{die}}$); (d) Power conservation ($P_{\text{pkg}} = \sum P_{\text{tiles}} + P_{\text{sram}} + P_{\text{noc/hb}} + P_{\text{hbm/io}}$); (e) 3D steady-state thermal fixed-point converged with $T_{j,\max} \le T_{\text{limit}}$ and flux $\le q''_{\max}$. |
| **`V-2`** | **Bit-Exact RTL Parity & Gate LEC** | Verilator 5 + cocotb passes `>= 10,000` vectors/module with **0 bit mismatches** vs. PyTorch reference; `eqy` proves RTL $\equiv$ ASAP7 synthesized netlist on arithmetic leaf cells (`mxfp_mac_pe`, `sr_unit`, `hadamard_rot_unit`). |
| **`V-3`** | **Formal Safety & Liveness** | SymbiYosys (`bitwuzla`/`z3`) returns **100% `PASS`** (zero `FAIL`/`UNKNOWN`) on credit bounds, arbiter mutex & bounded liveness, defect-bypass functional equivalence, zero-skip equivalence, and codec invertibility/distortion bound. |
| **`V-4`** | **Honest Corners, Uncertainty & Ablations** | Dual-corner `SS (0.63V/100°C)` & `TT (0.70V/25°C)` reported; post-P&R wire-delay sensitivity (`1.0x/1.15x/1.25x`) and DUV calibration bounds (`cons/nom/opt`) reported; **ablation table** disabling each core innovation one-by-one (honestly reporting any negative PPA or loss impacts!). |
| **`V-5`** | **Clean-Room Repro & CAD Visual Audit** | Single-command clean rebuild (`scripts/run_all_gates.sh`) succeeds cleanly on M5 Max; generated `.gds` files pass `gdstk` zero-overlap/keepout checks and rendered PNG/SVG figures pass pixel inspection. |

---

## 6. Key Interfaces & Questions for Fellow Council Seats (Round 2 Prep)

To lock our exact RTL scope and calibration equations in Round 2, `council-eda-rtl` flags three concrete interface dependencies:
1. **To `@council-process-pkg`**: Please provide the locked conservative/nominal/optimistic values for (a) SMIC DUV 7nm vs. ASAP7 logic density ratio $\kappa_{\text{logic}}^{\text{DUV/ASAP7}}$, (b) SMIC DUV 6T SRAM bitcell area ($\mu\text{m}^2$/bit) & macro efficiency, (c) Cu-Cu hybrid-bond pitch/energy ($\text{pJ/bit}$) and keepout fraction, and (d) steady-state thermal ceiling ($T_{j,\max}$, $q''_{\max}$) so Layer 3 $\leftrightarrow$ Layer 1 coupling has zero ambiguity.
2. **To `@council-arch` & `@council-xdomain`**: Please keep the flagship innovation set to **3–4 mutually reinforcing hardware operators** that fit cleanly inside a synthesizable `tile_top` (`< 80k` ASAP7 standard cells + `fakeram7` SRAM macros) so Yosys+ABC, OpenSTA, Verilator+cocotb, SymbiYosys, and EQY all complete in minutes on M5 Max rather than timing out on a bloated kitchen sink!
3. **Recommended Phase 2 Disjoint Worker Split** (6 parallel builders + 1 read-only verifier):
   - `eng-eda-infra`: Build native OpenSTA 3.2.0, ASAP7 Liberty/LEF/GDS preprocessor, Yosys+ABC & OpenSTA runners, EQY harness (`eda/`, `verif/eqy/`).
   - `eng-sys-physics`: Calibrated DUV yield/cost (`chiplet-actuary`), 3D electro-thermal solver, hierarchical tile-to-package PPA aggregator (`src/physics/`, `config/process_params.json`).
   - `eng-rtl-core`: Compute tile SV RTL (`rtl/core/`), bit-exact Python golden ops (`verif/golden/`), core cocotb & SBY proofs.
   - `eng-rtl-fabric`: Memory codec + defect-tolerant credit NoC + `tile_top.sv` (`rtl/fabric/`), fabric cocotb & SBY proofs.
   - `eng-ai-workload`: PyTorch MPS real LLM Training & Inference numerical convergence + ablations + workload trace/VCD stimuli generator (`src/workloads/`).
   - `eng-viz-cad`: `gdstk` hierarchical GDSII generator (`tile_top.gds` $\to$ `compute_chiplet.gds` $\to$ `package_3d_2p5d.gds`) + publication-grade figures (`src/viz/`).
   - `verifier`: Read-only execution of Gates `V-0..V-5`.
