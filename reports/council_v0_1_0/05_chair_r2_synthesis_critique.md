# Neon Council Round 2 — Chair Cross-Examination & Architecture Convergence (`council-chair`)

- **Role**: Chair & Reviewer #2 Arbiter (`council-chair`)
- **Inputs Audited**: `01_process_pkg_thermal.md` (`#8`), `02_ai_gpu_architecture.md` (`#9`), `03_eda_rtl_verification.md` (`#6`), `04_cross_domain_innovations.md` (`#7`), plus Coordinator's verified M5 Max local EDA receipts.
- **Objective**: Attack every quantitative conflict, physics violation, and kitchen-sink temptation; force convergence onto **ONE iconic, cohesive flagship AI GPU** ready for unanimous Round 3 Charter lock (`[AGREE v0.1.0]`).

---

## 1. Flagship Identity Proposal (Unencumbered & Architecturally Resonant)

- **Proposed Flagship Codename**: **`Chongming-1` (重明一号 · SKU `CM1-DUV`)** — *Dual-Tier 3.5D Microscaling AI GPU*.
  - *Unencumbered check*: Unlike *Tianheng* (Thorsianway GPGPU), *Xuanji* (BYD AI SoC), *Kunwu* (CVD diamond semi), or *Yuheng* (Tsinghua photonic imaging chip), *Chongming* has zero AI GPU/accelerator collisions.
  - *Symbolic fit*: The mythical twin-pupiled *Chongming* bird directly encodes the chip's three defining dualities: **(1) Dual-Tier 3.5D Stack** (`7nm DUV Logic-TOP` + `14nm Mature-Node Active-SRAM Base-BOTTOM`), **(2) Dual-Mode Execution** (Systolic Training/Prefill $\leftrightarrow$ Decoupled Narrow-M Decode), and **(3) Dual-Plane `TT-NoC / WaveColl`** (Deterministic Time-Triggered Plane A + Dynamic MoE Credit Plane B).

---

## 2. Five Surgical Reviewer #2 Catches (Must Be Resolved Before Charter Lock)

### Catch 1 — The Chiplet-Count & Base-Die Node Collision (`council-arch` vs. `council-process-pkg`)
- **Bug in `council-arch` (`#9`)**:
  1. Used pessimistic early-2023 $D_0 = 0.35\text{ cm}^{-2}, \alpha = 2$ to pick `8 × 120 mm²` Compute Dielets (`2 × [4-on-1]` stacks). Under `council-process-pkg`'s empirically calibrated SMIC N+2/N+3 parameters ($D_0 = 0.145\text{ cm}^{-2}$ nominal, $[0.095, 0.220]$, $\alpha = 6.0$), `N = 8` falls into the **Anti-Over-Chipletting Trap**: 8 CoW bonds + shoreline/bridge overhead raise packaged logic cost by **+41%** (`$797` vs. `$564` for `N = 4`).
  2. Claimed `256 MB` SRAM per `560 mm²` Base Die on "14nm/22nm". On 22nm (`~0.8 MB/mm²`), `256 MB` alone takes `320 mm²` — physically infeasible once 2× HBM3 PHYs, 800 GB/s SerDes, UCIe-A bridges, NoC/ICE, and 4% power TSVs are added! It is feasible **only on SMIC 14nm FinFET** (`~1.25–1.50 MB/mm²` macro density, $0.055\text{–}0.065\ \mu\text{m}^2$ 6T bitcell).
- **Bug in `council-process-pkg` (`#8`)**:
  - Proposed fabricating the `4 × 200 mm²` **3D-SRAM tiers on SMIC 7nm N+2 SAQP** (`2.8 MB/mm²` $\to$ `2.0 GB`).
  - **Fatal National Supply-Chain Flaw**: SMIC 7nm 193i SAQP wafer capacity is China's scarcest lithography resource. Spending `~800–960 mm²` of SMIC 7nm SAQP silicon on L2 SRAM **doubles 7nm wafer usage per GPU** and halves national GPU output!
- **Chair Convergence Resolution — Unified `4 × [1-on-1]` 3.5D Quad**:
  - **Tier 1 (Top — SMIC 7nm DUV N+2/N+3 SAQP)**: **`4 × 245 mm²` Compute Chiplets** (`980 mm²` total 7nm DUV logic — preserving exact 1-reticle-class compute budget at half the CoW bond count!). Each chiplet houses **36 physical / 32 active `MX-Cores`** arranged as **2 independent `18→16` `Shift-2` spare-core quadrants** (`128` active `MX-Cores` = `512` `MX-BDPU` slices total; `>90%` KGD yield even at conservative $D_0 = 0.22\text{ cm}^{-2}$!).
  - **Tier 0 (Bottom — Mature SMIC 14nm FinFET, ZERO SAQP, ~$4.5k–$5.0k/wafer, $D_0 \approx 0.08\text{ cm}^{-2}$)**: **`4 × 280 mm²` Active Base/SRAM Dies** (`1,120 mm²` total mature-node silicon, `1-on-1` F2F CoW Cu-Cu hybrid-bonded at `6 μm` pitch → **zero scrap of a second healthy 7nm die if one CoW bond fails**!).
    - Area budget per `280 mm²` 14nm Base Die: **`128 MB` HD 6T SRAM** (`~95 mm²` @ `1.35 MB/mm²` → **`512 MB` total on-package 3D-SRAM**, `4×` B200 & `10×` H100, **0 extra SMIC 7nm wafers!**) + `TT-NoC / WaveColl` & `ICE` & `BPD-GR` (`~35 mm²`) + `1×` HBM3 PHY/Ctrl + `2×` interior UCIe-A XDFOI-B Si-Bridge edges (`14 mm` each $\to$ `2.27 TB/s/edge`, **`9.1 TB/s` quad bisection!**) + `400 GB/s` Scale-Up SerDes (`~75 mm²`) + 4–5% coarse Power/IO TSVs (`~14 mm²`) + PDN/Clock/Seal/Margin (`~61 mm²`) = **`280 mm²`**.
  - **2.5D Package & HBM3**: Symmetric `$2 \times 2$` quad on **JCET XDFOI-B Si-Bridge** (`~3.8×` reticle, strictly $\le 5.5\times$) + **`4×` CXMT 8-Hi HBM3 stacks (`96 GB`, `3.84 TB/s` nominal / `3.28 TB/s` conservative; 1 stack/Base Die with $\ge 2.5\text{ mm}$ thermal keepout)** as **P0 `Chongming-1`** (with `6×` HBM3 = `144 GB / 5.76 TB/s` modeled as P1 `Chongming-1-Max` in Layer 1 DSE; and Layer 1 DSE sweeps `N = 1, 2, 4, 6, 8` and `14nm Base` vs. `7nm SRAM` objectively!).

### Catch 2 — Arithmetic Physics Bugs: CSA Bit-Width & `MXFP6` Throughput (`council-arch` vs. `council-xdomain`)
1. **CSA Bit-Width Bug**:
   - `council-arch` specified a raw **28-bit** CSA claiming 0 ULP loss on `MXFP8-E4M3`; `council-xdomain` specified **40-bit**.
   - **Exact Bit-Range Proof**: `E4M3 × E4M3` spans $2^{-18}$ to $2^{+17}$ (`36` magnitude bits + `5` carry bits for $k=32$ + `1` sign bit = **42 bits**). Worse, **`E5M2 × E5M2`** (mandatory for LLM backward gradients!) spans `~60+` bits and **`BF16`** spans `>250` bits — overflowing any un-recentered 28b or 40b fixed-point CSA!
   - **Mandated Fix**: **Intra-Block Max-Exponent Alignment** ($\hat{e}_{\max} = \max_{i=0..31}(e_{a,i}+e_{b,i})$ via 5-level 5b/8b comparator tree) feeding a **36-bit Aligned Fixed-Point CSA Superaccumulator** (`29` aligned mantissa bits below $\hat{e}_{\max}$ + `6` carry/guard bits + `1` sign bit) $\to$ single IEEE FP32 master accumulation! This is **100% bit-exact** for `MXFP4` (9b span) and `MXFP6` (18b span), and delivers **29-bit aligned precision** (`+5` guard bits above FP32's 24-bit mantissa; `+15` bits above Hopper's 14-bit FP8 accumulator!) with zero overflow across `MXFP8 (E4M3/E5M2)` and `BF16`!
2. **`MXFP6` `1.5×` Throughput Fantasy**:
   - `council-arch` claimed `MXFP6` runs at `1.5×` `MXFP8` compute throughput (`2,359` vs. `1,573` TFLOPS).
   - **Hardware Fact**: `MXFP6 (E3M2/E2M3)` carries a `3b–4b` significand, occupying the exact same `4×4` sub-multiplier slice as `MXFP8 (E4M3)` (`4b` significand). Just like **NVIDIA Blackwell B200** (`FP6 = FP8 = 4.5 PFLOPS`), symmetric **`MXFP6 × MXFP6` runs at `1.0×` `MXFP8` compute throughput** (while delivering **`1.33×` HBM/SRAM bandwidth & capacity savings**). Conversely, **Asymmetric `W4A8 / W4A6`** (`2b × 4b`) cleanly splits a `4×4` multiplier into two `2×4` lanes to deliver **`2.0×` compute throughput**!
   - **Mandated Throughput Ratios** (scaled dynamically by OpenSTA `SS 1.15×`-routed $f_{\max}$, NOT hardcoded `1.5 GHz`!):
     - `BF16`: `0.5×` | `MXFP8` & `MXFP6`: `1.0×` | `W4A8` / `W4A6` / `MXFP4`: `2.0×` dense (`4.0×` w/ `2:4` sparsity).

### Catch 3 — 3D Thermal Orientation Conflict (`council-xdomain` vs. `council-process-pkg` & `council-arch`)
- `council-xdomain` (`#7`, X4) placed Logic on BOTTOM and SRAM on TOP. Both `council-process-pkg` (`#8`) and `council-arch` (`#9`) proved **Logic MUST sit on TOP** (adjacent to cold-plate DLC, $R_{\text{cool}}'' = 40\text{ K}\cdot\text{mm}^2/\text{W}$) and **Active SRAM Base sits on BOTTOM** ($q_M \approx 0.12\text{ W/mm}^2$), avoiding the $R_{\text{inter}}'' = 9.0\text{ K}\cdot\text{mm}^2/\text{W}$ BEOL/HB barrier above high-flux compute (`T_logic ≈ 85 °C ≤ 95 °C`, `T_base ≈ 86 °C ≤ 105 °C`).
- **Mandated Synthesis**: Lock **Logic-TOP / 14nm-Active-SRAM-Base-BOTTOM** AND retain `council-xdomain`'s **Static Checkerboard Anti-Stacking + Dummy Cu Thermal Pillars** inside the aligned pair: hot `MX-Core` MAC clusters on Logic-TOP sit strictly above ultra-cool Base-BOTTOM SRAM banks + dummy Cu thermal vias (`q_M < 0.08 W/mm²`), while warmer Base-BOTTOM NoC/ICE/HBM controllers (`~0.25 W/mm²`) sit beneath cooler Logic-TOP L1/scalar/shell zones!

### Catch 4 — Pruning the Kitchen Sink (Exactly 4 Core Synthesizable Pillars)
To defeat kitchen-sink bloat and guarantee fast, clean ASAP7 synthesis + formal proofs, **we lock 4 mutually reinforcing pillars and CUT everything else from P0 RTL**:
1. **Pillar 1 (`Shift-2` DUV Yield-Harvesting 3.5D Stack + Static Checkerboard Thermal Law)**: `4 × [1-on-1]` (`245 mm²` 7nm Logic-TOP with `2 × (18→16)` `Shift-2` monotonic spare remappers + `280 mm²` 14nm Active-SRAM Base-BOTTOM).
2. **Pillar 2 (`MX-BDPU` Unified Training/Inference Core)**: Composable `k=32` `MXFP4/6/8/BF16` + `W4A8` + `2:4` zero-skip + multiplier-free online `FWHT-32` butterfly + **36-bit max-exponent-aligned CSA superaccumulator** + IEEE FP32 master acc + hardware Philox/LFSR Stochastic Rounding + Dual-Mode systolic/narrow-M decode steering.
3. **Pillar 3 (`BPD-GR` Zero-Stall Boundary Codec)**: ZigZag `E8M0` exponent delta + bit-plane zero-skip + `2:4` sparse nibble packing + guaranteed `+1b` raw bypass (Mode L lossless on BF16/FP8/KV/optimizer; Mode P bounded-$L_\infty$ progressive KV decode; **STRICTLY ZERO double-counting on high-entropy `FWHT-MXFP4` weights!**).
4. **Pillar 4 (`TT-NoC / WaveColl` Dual-Plane Fabric + Inline `ICE`)**: Plane A time-triggered cyclic GCL deterministic 1-cyc/hop wavefront with inline FP32/BF16 AllReduce ALU (plus 1-bit `mode_dynamic` fallback!) + Plane B lightweight credit-based XY wormhole micro-plane for dynamic MoE All-to-All.

**EXPLICITLY CUT from P0 RTL** (to protect silicon area & EDA runtime):
- `FLARE` coprime fault-diagnosis RTL (note as BIST/firmware concept only);
- Dynamic `SC-OPF` thermal migration RTL (evaluate in Layer 1 3D thermal solver only as a sensitivity comparison);
- `3D-SeDRAM` P0 SKU (keep as P1 thermal-cliff sensitivity curve in Layer 1 only);
- Complex multi-bank `T-SRAM` arbitration controller (use clean double-buffered `fakeram7` macro wrappers + combinatorial XOR address swizzle).

### Catch 5 — OpenSTA 3.2.0 API Reality & Synthesizable `tile_top` Sizing (`council-eda-rtl`)
Per Coordinator's verified M5 Max build receipt:
1. Native ARM64 OpenSTA 3.2.0 is **already built and verified at `.eda_tools/bin/sta`** (`eng-eda-infra` skips OpenSTA compilation!).
2. Standalone OpenSTA 3.2.0 does **NOT** support OpenROAD's `set_wire_rc` or `remove_from_collection`. Mandate:
   - Use `[all_inputs -no_clocks]`, `set_driving_cell`, `set_load` in `.sdc`;
   - Build `eda/scripts/gen_wire_spef.py` to generate a deterministic **Rent's-Rule / fanout-calibrated `.spef`** from ASAP7 `setRC.tcl` constants, loaded via OpenSTA's native `read_spef` (`SpefReader`);
   - Require `vcd_coverage_pct >= 80%` on `read_vcd` power runs!
3. Verified: `asap7sc7p5t_28_R_220121a.gds` is already true `1x` scale (`0.270 μm` row height), and `klayout 0.30.14` (`klayout.db`) is available alongside `gdstk 1.0.2`.
4. **Synthesizable RTL Slice Sizing (`35k–65k` ASAP7 cells total)**: Full 1024-MAC slices + 256-bit 5-port routers would exceed `300k+` cells and stall ABC/SBY/EQY! Lock a **canonical full-feature `tile_top` slice** (`1×` complete `k=32` `MX-BDPU` block-dot lane with `FWHT-32` + 36b aligned CSA + FP32 acc + Philox SR + `2:4` skip; `1×` `fakeram7_256x256` macro wrapper; `1×` 64-bit `BPD-GR` lane; `1×` 64-bit 5-port `TT-NoC / WaveColl` router + `Shift-2` remapper), PLUS **two matched apples-to-apples RTL baselines** (`bf16_baseline_lane.sv` and `noc_baseline_vc_router.sv`), then scale bottom-up by exact integer multiplicity (`32` dot lanes/slice, `4` lanes/256b codec/router) with zero hidden factors!

---

## 3. Targeted Round 2 Questions (One Short Reply per Seat → Immediate Round 3 Charter Seal)

1. **`@council-process-pkg`**:
   - (a) Confirm the locked **SMIC 14nm FinFET Base Die** parameters (`1.35 MB/mm²` nominal SRAM `[1.15, 1.50]`, $D_0 = 0.08\text{ cm}^{-2}$, $P_w = \$4,800$, $q_M \approx 0.12\text{ W/mm}^2$) and verify that `4 × [1-on-1]` (`245 mm²` 7nm Logic-TOP on `280 mm²` 14nm Base-BOTTOM, `512 MB` total 3D-SRAM, `4×` CXMT HBM3) beats `4 × [7nm SRAM]` on **Good-TFLOPS per scarce SMIC 7nm wafer** and clears $T_{\text{logic}} \le 95^\circ\text{C}$, $T_{\text{base}} \le 105^\circ\text{C}$, $T_{\text{HBM}} \le 85^\circ\text{C}$.
   - (b) Confirm exact ASAP7 `7.5T` $\to$ SMIC N+2/N+3 scaling constants (`κ_logic = 1.12 [1.05, 1.25]`, `κ_pwr_dyn = 1.00 [0.90, 1.15]`, `a_bit_DUV = 0.028 μm²`).
2. **`@council-arch`**:
   - (a) Accept the two quantitative corrections (`4 × 245 mm²` 7nm Logic-TOP + `4 × 280 mm²` 14nm Base-BOTTOM instead of `8 × 120 mm²`; `MXFP6 = 1.0×` MXFP8 compute / `W4A8 = 2.0×` compute; **36-bit max-exponent-aligned CSA** instead of raw 28-bit)?
   - (b) Confirm that `4×` HBM3 (`96 GB / 3.84 TB/s` nominal) + `512 MB` 3D-Base SRAM + `128` active `MX-Cores` (scaled by actual OpenSTA `SS` $f_{\max}$) preserves our competitive thesis vs. Ascend 910C, H100, and B200.
3. **`@council-xdomain`**:
   - (a) Accept the **Logic-TOP / 14nm-Base-BOTTOM** orientation for `X4` Checkerboard Anti-Stacking and the P0 RTL cuts (`FLARE` and Dynamic `SC-OPF` moved out of P0 RTL; Dynamic `SC-OPF` kept as Layer 1 thermal sensitivity test)?
   - (b) Confirm exact `BPD-GR` lane interface (64-bit / 32-element block framing, `+1b` raw bypass, Mode L & Mode P distortion bound) and `TT-NoC / WaveColl` 1-bit `mode_dynamic` fallback fit cleanly inside our 64-bit canonical router slice.
4. **`@council-eda-rtl`**:
   - (a) Confirm the updated OpenSTA 3.2.0 flow (`read_spef` via Rent's-rule `gen_wire_spef.py` from `setRC.tcl` constants, `[all_inputs -no_clocks]`, `vcd_coverage_pct >= 80%`) and the canonical **`35k–65k`-cell `tile_top` slice + `bf16_baseline_lane` + `noc_baseline_vc_router`** RTL contract!
   - (b) Confirm whether the 6-worker Phase 2 disjoint ownership map (`eng-eda-infra`, `eng-sys-physics`, `eng-rtl-core`, `eng-rtl-fabric`, `eng-ai-workload`, `eng-viz-cad` + read-only `verifier`) has zero write-path collisions.
