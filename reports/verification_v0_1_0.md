# Chongming-1 (`CM1-DUV`) Independent Hostile Verification Report — `v0.1.0`

- **Audit Role**: Independent Hostile Read-Only `@verifier` (zero code, RTL, config, physics, EDA, or workload authorship)
- **Target Baseline**: `v0.1.0-frozen` — Git commit `e5d0d6811b18fab2aec550c6667d68c8ce2ee1a7` (annotated tag object `0f174cfe9838766d8a9371e78001488a116840b3` dereferencing identically to `HEAD`)
- **Pass 1 Verdict (Pre-Plotting Gates `V-0 .. V-4`)**: **`PASS` (`[pre-plotting-PASS]`)** — Cleared for Wave 3 GDSII CAD & publication visualization subject to mandatory `H2`, `H4`, and post-STA clock-coupling disclosures codified in `artifacts/verif/verified_facts_for_viz.json`.
- **Pass 2 Verdict (Gate `V-5` Clean-Room Repro & CAD/Pixel Audit)**: **`PENDING_PASS2`**

---

## 1. Executive Summary & Pass 1 Gate Matrix

| Gate | Scope | Status | Hostile Verification Summary |
| :--- | :--- | :---: | :--- |
| **`V-0`** | Provenance & Zero-Hardcoding | **`PASS`** | `HEAD == v0.1.0-frozen^{commit}` (`e5d0d68`); clean tracked working tree; append-only archives (`attempt01..03` EDA, `attempt01` physics) intact; AST audit across all 17 Python scripts (8,874 LOC) found **0** hardcoded PPA/loss/benchmark outputs; 15 primary ledgers SHA-256 sealed. |
| **`V-1`** | Physical Conservation & PDK Parity | **`PASS`** | `asap7sc7p5t_28` (`1ps/1ff/1pW`) strictly isolated from `fakeram7_256x256` (`1ns/1pf/1uW`); `212/212` `1x` GDS/LEF cells match at `0.0%` error (`0.270 μm` row height); `0` `dont_use` cells across all 5 merged libs and all 9 synthesized gate netlists; `0.0%` EDA area diff; `100.0%` gate-level VCD pin coverage; `tile_top` SPEF delay shift `+23.345 ps` (`+2.839%`); `0.0 mm²` & `0.0 W` system conservation errors; 3D thermal fixed-point converged (`|ΔT| <= 6.60e-4 °C`, energy balance `<= 3.85e-14`), all corners below `95 / 105 / 85 °C`. |
| **`V-2`** | Bit-Exact RTL Parity & Gate LEC | **`PASS`** | Verilator `5.055` + `cocotb 2.1.0` passed **`122,400`** total vectors/cycles (`72,000` core + `48,000` fabric + `2,400` coupled `tile_top` cycles) with **`0`** bit-exact mismatches (`11/11 PASS`). `EQY v0.71` proved **`6/6 PASS`** formal RTL-to-ASAP7-gate equivalence across P1, P2, P4, and infra arithmetic blocks. |
| **`V-3`** | Formal Safety & Liveness | **`PASS`** | SymbiYosys `0.71` + `Bitwuzla 0.9.1` passed **`8/8 PASS`** (`4/4` core + `4/4` fabric, `0 FAIL`, `0 UNKNOWN`), including **unbounded k-induction (`mode: prove`)** on `shift2_bijection` (all $2^{18}$ defect masks) and `tt_noc_plane_b_safety` (credit conservation, `$onehot0` mutex, XY DOR deadlock-freedom, flit conservation). |
| **`V-4`** | Honest Corners, Ablations & `H1–H5` | **`PASS`** | Live `pytest` passed **`8/8`** (`tests/test_physics.py`, `0` skips) and **`30/30`** (`tests/test_workloads.py`, `0` skips). Independent ledger recomputation confirms **`H1: PASS`**, **`H2: PARTIAL_PASS_WITH_CHARTER_PIVOT`**, **`H3: PASS`** (zero double-counting on `FWHT-MXFP4`: `95.41%` bypass, `0.9900×` CR), **`H4: PASS_WITH_CORNER_DENOMINATOR_NOTE`**, and **`H5: PASS`**. |
| **`V-5`** | Clean-Room Repro & CAD/Pixel Audit | **`PENDING_PASS2`** | Deferred to Pass 2 following `@eng-viz-cad` hierarchical GDSII & Nature-grade figure generation. |

---

## 2. Gate `V-0`: Frozen Baseline, Provenance & AST Zero-Hardcoding Audit

### 2.1 Git Baseline & Append-Only Archive Integrity
- `git rev-parse HEAD` = `e5d0d6811b18fab2aec550c6667d68c8ce2ee1a7`.
- `git rev-parse v0.1.0-frozen` = `0f174cfe9838766d8a9371e78001488a116840b3` (annotated tag object), and `git rev-parse v0.1.0-frozen^{commit}` = `e5d0d6811b18fab2aec550c6667d68c8ce2ee1a7` (`== HEAD`).
- `git status -uno --short` and `git status --short` returned empty prior to writing the three permitted verification deliverables.
- Append-only historical archives verified on disk:
  - `artifacts/eda/attempt01/` (`tile_ppa_asap7.json`, `eqy_lec_report.json`, `pdk_manifest.json`, `eda_infra_smoke.json`)
  - `artifacts/eda/attempt02/` (`tile_ppa_asap7.json`, `eqy_lec_report.json`)
  - `artifacts/eda/attempt03/` (`tile_ppa_asap7.json`, `eqy_lec_report.json`)
  - `artifacts/physics/attempt01/` (`chiplet_system_ppa.json`, `benchmark_comparison.tsv`)

### 2.2 AST & Source Inspection (`src/physics/*.py`, `src/workloads/*.py`, `eda/scripts/*.py`)
An automated `ast.parse` literal scan + line-by-line inspection across all 17 Python scripts (`eda/scripts/{gen_wire_spef,prep_asap7_lib,run_eqy,run_eqy_suite,run_full_eda,run_gate_vcd_power,run_opensta,run_yosys_asap7}.py`, `src/physics/{ppa_aggregator,thermal_3d_solver,yield_cost_model}.py`, `src/workloads/{bench_bpd_gr_tensors,mx_quant_layers,system_workload_cosim,train_llm_convergence}.py`) verified:
1. **Zero hardcoded headline outputs**: No TFLOPS, BOM, yield, junction temperature, perplexity, compression ratio, or competitor output value is hardcoded in any calculation or aggregator script.
2. **True dynamic cross-layer coupling**:
   - `ppa_aggregator.py --mode post_eda_sealed` dynamically extracts `f_op_ss_1p15x_ghz = 1.0282 GHz` from `artifacts/eda/tile_ppa_asap7.json` (`tile_top.timing_ss_0p63v_100c.fmax_routed_1p15x_ghz`), scaling conservative DUV clock by `1.20 / 1.50 = 0.80` (`0.8226 GHz`) and capping optimistic at `1.0282 GHz` (never fudging back to the pre-RTL `1.50 GHz` target).
   - `ppa_aggregator.py` dynamically derives the `w/o P4` 4-VC baseline router area multiplier (`13,005.7413 / 3,625.5974 = 3.5872×`) from synthesized ASAP7 LVT netlists and averages the 6 measured `*kv*` compression entries (`1.25285×`) from `llm_convergence_metrics.json`.
   - `system_workload_cosim.py` dynamically reads `f_op_ghz = 1.0282 GHz` from `tile_ppa_asap7.json` and mode-specific measured compression ratios (`BF16_KV_cache Mode_L = 1.3167×`, `Mode_P_q1 = 1.3191×`, `BF16_activations Mode_L = 1.3150×`, `FWHT_MXFP4_rotated_weights = 0.9900×` capped `<= 1.00×`) from `codec_benchmarks.json`.
3. **Minor structural modeling constants noted for transparency** (non-blocking, physically reasonable):
   - `ppa_aggregator.py` includes an explicit `12.0 * (4/N) mm²` Base-Die DMA/ICE/link fabric shell alongside 7nm-to-14nm density-scaled `tt_noc_router` + `bpd_gr_lane` macro areas, and uses a `1.48×` Base-Die `noc_ice_bpd_gr` dynamic-power factor when `TT-NoC` is disabled in the `w/o P4` ablation.
   - `thermal_ablation.json` records the Wave 2A standalone 3D floorplan/SC-OPF/SeDRAM sensitivity studies evaluated at the pre-RTL per-stack thermal reference (`169.25 W` top + `34.78 W` bottom), whereas `chiplet_system_ppa.json` re-solves the identical `Thermal3DSolver.solve_coupled_leakage_fixed_point()` live at post-EDA sealed `1.0282 GHz` power (`639.83 W` package TDP). Both datasets are clearly distinguished in `verified_facts_for_viz.json`.

### 2.3 Primary Ledger SHA-256 Digest Map (`v0.1.0-frozen`)

| Primary Ledger Path | SHA-256 Digest |
| :--- | :--- |
| `config/process_params.json` | `ddad011727ad8992523ff9ba67dfd09c3d436df46ed6ca6f6808a7b4721d7f45` |
| `config/arch_spec.json` | `0e5ac7d3c1088148dabb2a6c7cf2b71dd8488a6fddb9d6596baa3c8e186f0aa4` |
| `artifacts/eda/tile_ppa_asap7.json` | `9f50aea7e93c0473f2a4f072225fcdebb2f59445f86ec4ae4e0577e6a62c29a2` |
| `artifacts/eda/pdk_manifest.json` | `ec3a2fde9c1474674e870466dd23db45f41fa7c06de793f47bf6b56eb00a86e9` |
| `artifacts/eda/eqy_lec_report.json` | `8fbd805632a9e4e8139417ee0bb0a9d7511ea063c794dd68a4083f20973bad20` |
| `artifacts/physics/chiplet_system_ppa.json` | `f79987f7e602222238a1569efce809fb6b18ff65a83f13cef83986aba6cd4977` |
| `artifacts/physics/benchmark_comparison.tsv` | `b7d79b21573aa3e1e38c595d3ceba28da232df5c565871eaf7de067842b1a1b5` |
| `artifacts/physics/thermal_ablation.json` | `57ef50ed9899051be8fbc81a63c5eb66092a3edf8f8f45c0e80a9042295b51e4` |
| `artifacts/physics/yield_sweep.tsv` | `2e7029fbf763f98c33978533977d5034f5cd64510707c256221578e77344e5c5` |
| `artifacts/workloads/llm_convergence_metrics.json` | `43589ed6670c15b16da3cee4a51bfddd9f0b5a26ad8f262521c8c29616d91f26` |
| `artifacts/verif/core/sim_verify_report.json` | `bae7a0b45a6102025b031132045526dc04101e765914f1f05b2361be18c30ddc` |
| `artifacts/verif/core/formal_proof_report.json` | `2f1041a275eb5a5176581678a76b891561d85d8f5518ae1ae1dcb75e1091c967` |
| `artifacts/verif/fabric/sim_verify_report.json` | `ecb77b3e1410ba7523391c31dc28e4ec23a64ab39fa28297a32b1644bcf23565` |
| `artifacts/verif/fabric/tile_top_sim_report.json` | `726b1bfe8d3d52dca8c50e01b75ae4e65c5070e34329530733a294dc6653128d` |
| `artifacts/verif/fabric/formal_proof_report.json` | `0e164e33bdda5b2d85b0c9ee10d796869cfda36aece2f56c9fe4821e07f6366f` |

---

## 3. Gate `V-1`: Physical Conservation, PDK Parity & Silicon Timing Closure

### 3.1 ASAP7 PDK Unit Isolation, `1x` GDS/LEF Parity & `dont_use` Audit
- **Mixed-Unit Isolation (`artifacts/eda/pdk_manifest.json`)**: All 5 merged `asap7sc7p5t` NLDM libraries (`RVT_TT`, `RVT_SS`, `RVT_FF`, `LVT_TT`, `LVT_SS`) strictly enforce `1ps / 1ff / 1pW` units (`202` cells, `121` usable, `81` `dont_use`), while `fakeram7_256x256.lib` (`1ns / 1pf / 1uW`, `2,751.883 μm²`) is never concatenated (`isolated_from_stdcell_merged_libs == true`) and is read via separate `read_liberty` commands in Yosys and OpenSTA `3.2.0`.
- **`1x` Physical GDS vs. LEF `SIZE` Parity**: Across `asap7sc7p5t_28_R_220121a.gds` (boundary layer `100:0`) and `asap7sc7p5t_28_R_1x_220121a.lef`, **`212 / 212`** cells matched with **`0.0%`** maximum relative bounding-box error (`< 0.1%` gate) at uniform **`0.270 μm`** row height.
- **Direct Gate-Netlist `dont_use` Scan**: Direct regex parsing of all 9 nominal synthesized ASAP7 LVT `.v` netlists on disk confirmed **`0`** instances matching `*x1p*_ASAP7*`, `*xp*_ASAP7*`, `SDF*`, or `ICG*`.

### 3.2 Sealed 9-Module ASAP7 LVT (`650 ps`) PPA & `attempt01 -> 02 -> 03` Timing Progression

| Module (`ASAP7 LVT`, `650 ps`) | Cells (`DFFs` / `Macros`) | Cell Area (`μm²`) | Placed `0.65` (`μm²`) | `SS` Crit (`ps`) | `SS 1.00×` (`GHz`) | `SS 1.15×` (`GHz`) | `TT 1.00×` (`GHz`) | `TT` / `SS` VCD Power (`mW`) | VCD Cov. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mx_bdpu_lane` | `36,977` (`5,490` / `0`) | `5,420.20` | `8,338.77` | `779.08` | `1.2836` | **`1.1161`** | `1.7844` | `27.313` / `23.017` | `100.0%` |
| `bf16_baseline_lane` | `49,879` (`9,121` / `0`) | `7,389.26` | `11,368.09` | `789.79` | `1.2662` | **`1.1010`** | `1.7779` | `42.821` / `35.984` | `100.0%` |
| `fwht32_unit` | `22,663` (`2,569` / `0`) | `3,081.32` | `4,740.50` | `752.61` | `1.3287` | **`1.1554`** | `1.8606` | `22.499` / `18.696` | `100.0%` |
| `sr_philox` | `24,389` (`5,372` / `0`) | `3,918.78` | `6,028.90` | `759.58` | `1.3165` | **`1.1448`** | `1.8356` | `25.871` / `21.659` | `100.0%` |
| `bpd_gr_lane` | `5,222` (`901` / `0`) | `745.55` | `1,147.00` | `535.07` | `1.8689` | **`1.6251`** | `2.5691` | `4.413` / `3.707` | `100.0%` |
| `tt_noc_router` | `15,353` (`3,095` / `0`) | `2,356.64` | `3,625.60` | `636.88` | `1.5701` | **`1.3653`** | `2.1691` | `11.837` / `9.999` | `100.0%` |
| `noc_baseline_vc_router` | `72,592` (`5,695` / `0`) | `8,453.73` | `13,005.74` | `1,532.41` | `0.6526` | **`0.5675`** | `0.9221` | `12.925` / `11.677` | `100.0%` |
| `shift2_remapper` | `7,986` (`2,339` / `0`) | `1,508.71` | `2,321.09` | `268.37` | `3.7262` | **`3.2401`** | `4.9169` | `4.950` / `4.346` | `100.0%` |
| **`tile_top`** | **`116,216`** (`20,086` / `2`) | **`22,922.08`** | **`35,264.74`** | **`845.69`** | **`1.1825`** | **`1.0282`** | **`1.6243`** | **`103.222` / `88.268`** | **`100.0%`** |

- **Area & SPEF Verification**: Every module satisfies `comb + seq + sram_macros == total_cell` (`0.000000 μm²` discrepancy) and `area_conservation_diff_pct == 0.0%` vs. Yosys `stat`. On `tile_top`, Rent's-rule IEEE 1481 SPEF (`121,411` nets, `166,355 μm` wirelength, `27,576 fF`, `4,419 kΩ`) shifts `SS` critical path delay from `822.341 ps` (no SPEF) to `845.686 ps` (`+23.345 ps` / `+2.839%`, `spef_shifted_realistically == true`).
- **Append-Only Timing Closure Progression (`attempt01 -> attempt02 -> attempt03`)**:
  1. **`attempt01` (`ASAP7 RVT`, `667 ps` target)**: Unpipelined single-cycle IEEE FP32 adders in `mx_bdpu_lane` (`3,440.9 ps`), `bf16_baseline_lane` (`3,792.5 ps`), and `tt_noc_router` ICE (`3,685.3 ps`) limited `tile_top` to `3,819.613 ps` (`fmax_routed_1p15x = 0.2277 GHz`; archived honestly in `artifacts/physics/attempt01/chiplet_system_ppa.json` at `477.52 TF` MXFP4 / `294.32 W` TDP).
  2. **`attempt02` (`ASAP7 LVT`, `650 ps` target)**: Explicit Kogge-Stone/radix-4 arithmetic (`pkg_cm1_arith.sv`), 17-stage `mx_bdpu_lane` + 6-slot interleaved 6-stage `cm1_fp32_add_pipe` (`779.08 ps`, `1.1161 GHz` `SS 1.15×`), matched 36-stage `bf16_baseline_lane` (`789.79 ps`, `1.1010 GHz`), 6-stage `sr_philox` (`759.58 ps`, `1.1448 GHz`), pipelined Plane A ICE in `tt_noc_router` (`636.88 ps`, `1.3653 GHz`), and registered static eFuse mask in `shift2_remapper` (`268.37 ps`, `3.2401 GHz`) closed all leaf pillars above `1.10 GHz` `SS 1.15×`, bringing `tile_top` to `1,132.313 ps` (`0.7680 GHz` `SS 1.15×`, `116,069` cells).
  3. **`attempt03` == Sealed `tile_ppa_asap7.json` (`ASAP7 LVT`, `650 ps` target)**: Inter-pillar boundary retiming inside `tile_top.sv` (`+321` DFFs, `116,216` cells) reduced `tile_top` `SS` critical path to **`845.686 ps`** (**`1.0282 GHz` `SS 1.15×` routed**, `1.1825 GHz` `SS 1.00×` SPEF, `0.9460 GHz` `SS 1.25×` congested DUV, `1.6243 GHz` `TT` SPEF) — a **`4.516×`** clock speedup over `attempt01`.

### 3.3 System Area, Power & 3D Electro-Thermal Conservation (`chiplet_system_ppa.json` & `thermal_ablation.json`)
- **Exact Area & Power Conservation**: Across all 6 SKU-corner configurations (`P0 4-HBM` and `P1 6-HBM` $\times$ `conservative`/`nominal`/`optimistic`), `max_area_conservation_err_mm2 == 0.0` (positive routing whitespace margin `93.38–113.91 mm²` on `245.0 mm²` Logic-TOP and `78.52–78.68 mm²` on `269.95–294.55 mm²` Base-BOTTOM) and `max_power_conservation_err_w == 0.0`.
- **3D Coupled Leakage-Thermal Fixed-Point & Energy Balance**:
  - `1D` analytical upper-bound check matches the 3D `24×24×3` sparse finite-difference solver to **`3.84e-13 °C`** (`76.800 °C` top, `77.880 °C` bottom) with `1.61e-14` energy balance error.
  - All 6 P0/P1 corners converged in `4–5` iterations with `|ΔT| <= 6.60e-4 °C << 0.1 °C` and global heat-in vs. heat-out relative error `<= 3.85e-14 << 1e-12`.
  - **All junction ceilings (`T_logic <= 95 °C`, `T_base <= 105 °C`, `T_HBM <= 85 °C`) satisfied**:
    - P0 Conservative (`628.64 W`): `62.688 °C` / `62.812 °C` / `55.547 °C`
    - P0 Nominal (`639.83 W`): `60.269 °C` / `60.410 °C` / `52.089 °C`
    - P0 Optimistic (`574.15 W`): `49.392 °C` / `49.532 °C` / `43.770 °C`
  - **Floorplan & Exclusion Proofs**: Static checkerboard + dummy Cu pillars cuts peak `T_logic` by **`16.357 °C`** vs. naive hot-on-hot stacking (`71.409 °C` vs. `87.766 °C` at pre-RTL thermal reference; `60.269 °C` vs. `71.011 °C` at post-EDA sealed power), while illegal Logic-on-Logic breaches both logic and base ceilings (`101.074 °C > 95 °C`, `108.901 °C > 105 °C`, `thermally_legal == false`).

---

## 4. Gates `V-2` & `V-3`: Bit-Exact Simulation, Formal Safety/Liveness & Gate LEC

### 4.1 Gate `V-2`: Verilator 5.055 + cocotb Parity (`122,400` Vectors/Cycles) & EQY Gate LEC (`6/6 PASS`)
- **Core RTL (`artifacts/verif/core/sim_verify_report.json`)**: `6/6 PASS`, **`72,000` vectors** (`12,000` each across `cm1_fp32_add_pipe`, `mx_bdpu_lane`, `fwht32_unit`, `sr_philox`, `sram_bank_wrap`, `bf16_baseline_lane`; `72,264` cycles), **`0` bit-exact mismatches** (`sr_philox` midpoint empirical probability `0.49631`).
- **Fabric RTL (`artifacts/verif/fabric/sim_verify_report.json`)**: `4/4 PASS`, **`48,000` vectors** (`12,000` each across `shift2_remapper`, `bpd_gr_lane`, `tt_noc_router`, `noc_baseline_vc_router`; `48,799` cycles), **`0` bit-exact mismatches**.
- **Coupled `tile_top` Integration (`artifacts/verif/fabric/tile_top_sim_report.json`)**: `PASS`, **`2,400` cycles** (`883` coupled BDPU$\to$TT-NoC AllReduce beats, `700` SRAM DMA$\to$BPD-GR codec beats, `800` dynamic MoE fallback cycles across all 7 submodules), **`0` bit-exact mismatches**.
- **Combined Simulation Total**: `72,000 + 48,000 + 2,400 =` **`122,400`** vectors/cycles, **`0`** mismatches.
- **EQY RTL-vs-ASAP7-Gate LEC (`artifacts/eda/eqy_lec_report.json`)**: **`6/6 PASS`** (`all_passed == true`) on `shift2_remapper` (P1, depth 2), `sram_bank_wrap` (P2, depth 2), `cm1_fp32_add_pipe` (P2, depth 6), `cm1_bf16_add` (P4, depth 1), `cm1_fp32_add` (P4, depth 1), and `smoke_mac16` (INFRA, depth 5).

### 4.2 Gate `V-3`: SymbiYosys + Bitwuzla Formal Proofs (`8/8 PASS`)
- **Core Formal (`4/4 PASS`, `0 FAIL/UNKNOWN`)**: `mx_bdpu_zero_skip` (`bmc` d=4), `mx_bdpu_csa_overflow` (`bmc` d=10, proving `|sum| < 2^34` across all 7 formats), `fwht32_involution` (`bmc` d=14, homomorphism + sign symmetry + $H_{32}^2 = 32 I$), and `sr_philox_bounds` (`bmc` d=8, monotonicity + SR bracket + grid invariance).
- **Fabric Formal (`4/4 PASS`, `0 FAIL/UNKNOWN`)**:
  - `shift2_bijection` (**unbounded `mode: prove`**, d=5): proves `repair_ok == ($countones(defect_mask) <= 2)` over all $2^{18}$ masks, shift $\le 2$, healthy targets, strict monotonicity, defective port mute, and exact zero-skew `egress(ingress(x)) == x`.
  - `bpd_gr_lossless` (`bmc` d=12): proves `II=1` zero-stall, `3+3` cycle latency, $\le 73\text{b}$ packet / $\le 65\text{b}$ payload (`+1b` ceiling), and lossless `decode(encode(x)) == x` over all $2^{64}$ inputs.
  - `tt_noc_plane_b_safety` (**unbounded `mode: prove`**, d=2): proves `mode_dynamic=1` Plane A crossbar mirroring, Plane B credit invariant `0 <= cred <= 4`, `$onehot0` arbiter mutex, strict XY DOR `Y->X` turn prohibition (deadlock-freedom), and global flit conservation.
  - `tt_noc_plane_a_ice` (`bmc` d=12): proves Plane A 1-cycle zero-collision forwarding, fixed `ICE_LAT=6` validity, and exact inline INT32 sum.

---

## 5. Gate `V-4`: Live Unit Suites & Independent `H1–H5` Re-Verification

Live execution on Apple M5 Max passed **`8/8`** tests in `tests/test_physics.py` (`0` skips, `0.82s`) and **`30/30`** tests in `tests/test_workloads.py` (`0` skips, `1.06s`). Direct mathematical recomputation from the frozen ledgers yields:

1. **`H1` (Silicon PPA on ASAP7 7nm LVT) — `PASS`**:
   - Amortized `MX-BDPU` slice area per lane (`8,338.7730 + 4,740.4963/32 + 6,028.8973/32 = 8,675.3165 μm²`) is **`1.3104×` smaller** than `bf16_baseline_lane` (`11,368.0933 μm²`), with `FWHT-32` occupying only **`1.708%`** of amortized compute-slice area (`0.312%` of Logic-TOP die area, well below Charter's `8%` pivot cap; `13.443%` inside the single-lane `tile_top` harness).
   - Under Charter §1.3 dual-sublane `MXFP4` dense throughput (`128` FLOPs/cycle vs. `32` FLOPs/cycle for `bf16_baseline_lane` $k=16$): `MXFP4 TFLOPS/mm²` at OpenSTA `SS 1.15×` $f_{\max}$ is **`16.468` vs. `3.099 TFLOPS/mm²` = `5.3135×`** (`>= 2.2×`), and gate-level VCD energy/FLOP is **`0.1687×` (`SS`: `0.1233` vs. `0.7309 pJ/FLOP`) / `0.1683×` (`TT`: `0.1464` vs. `0.8698 pJ/FLOP`)** (`<= 0.50×`).
   - Even under conservative single-block canonical RTL port throughput (`1×` $k=32$ block/cycle = `64` FLOPs/cycle vs. `32` FLOPs/cycle), `MX-BDPU` still achieves **`2.6567×` `TFLOPS/mm²`** (`>= 2.2×`) and **`0.3373×` (`SS`) / `0.3366×` (`TT`) energy/op** (`<= 0.50×`).
   - `tt_noc_router` (`3,625.60 μm²`, `15,353` cells, `1.3653 GHz` `SS 1.15×`) vs. `noc_baseline_vc_router` (`13,005.74 μm²`, `72,592` cells, `0.5675 GHz` `SS 1.15×`) delivers **`72.12%` area reduction (`3.59×` smaller)** (`>= 30%`), `78.85%` cell reduction, `14.37%` `SS` power reduction, and `2.41×` higher `SS 1.15×` $f_{\max}$.

2. **`H2` (Real LLM Numerical Convergence) — `PARTIAL_PASS_WITH_CHARTER_PIVOT`**:
   - Across 6 deterministic `700`-step (`1.4336M`-token) PyTorch `2.14.1` MPS `float32` pre-training runs of a `19.93M`-parameter Llama-style Transformer on real WikiText-2-raw-v1 (`bf16_baseline` `val_ppl = 121.1161`):
     - `cm1_mxfp8_fwht_36bcsa`: `val_ppl = 121.7807` (**`+0.549% <= 1.5%` — `PASS`**)
     - `cm1_mxfp4_fwht_sr_36bcsa`: `val_ppl = 125.7277` (**`+3.808% > 1.5%`**) — cuts `naive_mxfp4_no_fwht_no_sr` error (`128.4650`, **`+6.068%`**) by **`37.2%`**, confirming `FWHT-32 + Philox SR` outlier suppression, but exceeds `1.5%` from-scratch pre-training tolerance.
     - `cm1_hybrid_mxfp4fwd_mxfp6bwd`: `val_ppl = 126.1422` (**`+4.150% > 1.5%`**) — reduces peak gradient spike (`48.71` vs. `60.55`), yet forward `MXFP4` quantization still exceeds `1.5%` at `700` steps.
     - `hopper_fp8_14b_trunc`: `val_ppl = 120.3981` (**`-0.593%`**) — does not diverge in macro PPL at small `$D=512, FF=1280$` scale, whereas on direct bit-exact `$K$-scaling dot-product accumulation (`K = 128..16,384` real trained activation/weight blocks)**, Chongming-1's 36-bit CSA (`0.0` error at `$K=32$`, `1.45e-9..8.49e-7` at `$K=128..16,384$`) achieves **`1,797.8×` to `30,782.9×` lower accumulation error** than Hopper's 14-bit RTZ accumulator (`4.46e-5..2.48e-3`).
   - **Mandatory Charter Pivot & `system_workloads` Caveat**: Per Charter §5.2 `H2`, default from-scratch pre-training is locked to **`MXFP8 / MXFP6 + FWHT-32 + 36b-CSA`** (`1,078.15 TFLOPS` nominal peak), and **`MXFP4`** (`2,156.29` dense / `4,312.58` 2:4 sparse TFLOPS) is locked to **Inference / PTQ / late-stage QAT**. Hostile cross-check of `llm_convergence_metrics.json` `system_workloads` notes two rows labeled `Hybrid MXFP4-FWD/MXFP6-BWD` (`1,951.27 tok/s/pkg` on Llama-3 70B 8-pkg; `3,814.10 tok/s/pkg` on DeepSeek-V3 671B 64-pkg at `1,293.78 TFLOPS` blended peak); Wave 3 plots/reports MUST annotate those two rows as experimental/QAT upper-bound regimes alongside the default `MXFP8` pre-training equivalents (`1,626.06` and `3,178.42 tok/s/pkg` at matched MFU).

3. **`H3` (HBM3 Boundary Compression & Anti-Double-Counting) — `PASS`**:
   - Strictly lossless (`max_abs_err == 0.0`) CR reaches **`1.3842× >= 1.35×`** on `FP32_AdamW_optimizer_states` (`Mode_L`, `+24.22%` net HBM energy saved) and **`1.4088× >= 1.35×`** on `SwiGLU_sparse_activations` (`Mode_SPARSE_24`, `+25.48%` net HBM energy saved), plus `1.3167×` lossless on `BF16_KV_cache` and `1.3150×` on `BF16_activations`.
   - Progressive `Mode_P` ($q=1,2$) satisfies `max_abs_err <= theoretical_linf_bound` on every beat (`0.03125 <= 0.0625` and `0.09375 <= 0.125` on BF16 KV; `0.0625 <= 0.125` and `0.1875 <= 0.25` on FP8 KV) with downstream LM `|ppl_delta_pct| <= 0.0264% << 0.5%` (`+0.0002%` / `+0.0023%` on BF16 KV).
   - Synthesized `bpd_gr_lane` encode+decode energy is `0.1308 pJ/bit` = **`3.54% < 15%`** of HBM3 access energy (`3.70 pJ/bit`), and `<= 14.69% < 15%` of *saved* HBM I/O energy across all active lossless/progressive modes (`CR >= 1.3167×`).
   - **Anti-Double-Counting Proof**: High-entropy `FWHT_MXFP4_rotated_weights` trigger `raw_bypass` on **`95.41%`** of tiles (`cr_measured = 0.9900×`, respecting the `+1b` hardware ceiling), and both `ppa_aggregator.py` (`weight_codec_cr = 1.00`) and `system_workload_cosim.py` (`weight_cr_mxfp4 = 0.99`) enforce zero double-counting on `MXFP4` weights.

4. **`H4` (DUV Yield, Wafer Productivity & 3D Thermal Safety) — `PASS_WITH_CORNER_DENOMINATOR_NOTE`**:
   - **Decode `tok/s` per HBM stack vs. Ascend 910C (`4.375 tok/s/HBM`)**: `18.709` (`4.276×`), `21.904` (`5.007×`; `22.513` = `5.146×` in ZigZag co-sim), and `27.380` (`6.258×`) across conservative/nominal/optimistic — all strictly **`>= 2.5×` (`PASS`)**.
   - **3D Thermal Safety**: All corners strictly satisfy `T_logic <= 95 °C`, `T_base <= 105 °C`, `T_HBM <= 85 °C` (`<= 62.69 / 62.81 / 55.55 °C` on P0; `<= 63.36 / 63.55 / 55.64 °C` on P1 6-HBM).
   - **SMIC 7nm Wafer Productivity (`43.653` cons / `49.207` nom / `52.617` opt `pkgs/wafer`)**: At **Nominal**, `Chongming-1` achieves **`1.7775× >= 1.60×`** vs. Ascend 910C (`27.684 pkgs/wafer`) and **`2.325×`** vs. a 7nm SAQP Base-Die ablation (`21.165 pkgs/wafer`). Across off-nominal corners, comparing against fixed-nominal 910C (`27.684`) gives `1.5768× / 1.7775× / 1.9006×`, whereas comparing against **same-corner SMIC 7nm DUV 910C** (`20.253 / 27.684 / 34.529`) gives `2.1554× / 1.7775× / 1.5239×` (reflecting the physical law that large `400 mm²` dies gain more relative yield when DUV $D_0$ drops to `0.095 cm⁻²`, while `245 mm²` `Shift-2` chiplets dominate `2.16×` when DUV $D_0$ worsens to `0.220 cm⁻²`). Also note that conservative XDFOI-B reticle cap (`3.5×`) flags P0's `3.8×` RDL footprint (`pkg_reticle_legal = False` at conservative vs. `True` at nominal `5.5×` and optimistic `8.0×`). Both curves and the conservative reticle flag are exposed in `verified_facts_for_viz.json`.

5. **`H5` (Formal Safety & Gate Equivalence) — `PASS`**:
   - `8/8` SymbiYosys formal tasks `PASS` (`0 FAIL`, `0 UNKNOWN`) + `6/6` EQY formal RTL-to-ASAP7-gate LEC tasks `PASS`.

---

## 6. Pass 2 Placeholder — Gate `V-5` (Clean-Room Repro, GDSII DRC & Visual Pixel Audit)

> **Status**: `PENDING_PASS2` (to be executed by `@verifier` after `@eng-viz-cad` completes Wave 3 deliverables using `artifacts/verif/verified_facts_for_viz.json`).
>
> **Pass 2 Audit Checklist**:
> - [ ] Verify `git diff v0.1.0-frozen` confirms zero mutations to frozen `rtl/`, `eda/`, `src/{physics,workloads}/`, `config/`, `verif/`, `tests/`, or `artifacts/{eda,physics,workloads}/`.
> - [ ] Inspect `src/viz/*.py` via AST audit to confirm 100% consumption of sealed ledgers / `verified_facts_for_viz.json` (zero hardcoded numbers).
> - [ ] Run `gdstk` / `klayout.db` geometric audit on `artifacts/layout/*.gds` (`tile_top.gds`, `compute_chiplet_245mm2.gds`, `base_die_14nm_280mm2.gds`, `chongming1_package_3p5d.gds`): verify exact die dimensions, zero illegal overlaps, and `>= 2.5 mm` lateral HBM3 keepout.
> - [ ] Visually inspect every rendered PNG/PDF figure in `reports/figures/` for numeric parity against `verified_facts_for_viz.json`, mandatory `H2`/`H4`/`1.0282 GHz` caveats, typography, zero label collisions, and publication visual quality.
> - [ ] Execute `scripts/run_all_gates.sh --verify` clean-room reproducibility check and finalize `artifacts/verif/gate_summary.json` (`V-5: PASS/FAIL`).
