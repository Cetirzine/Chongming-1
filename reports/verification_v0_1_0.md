# Chongming-1 (`CM1-DUV`) Independent Hostile Verification Report — `v0.1.0`

- **Audit Role**: Independent Hostile Read-Only `@verifier` (zero code, RTL, config, physics, EDA, or workload authorship)
- **Target Baseline**: `v0.1.0-frozen` — Git commit `e5d0d6811b18fab2aec550c6667d68c8ce2ee1a7` (annotated tag object `0f174cfe9838766d8a9371e78001488a116840b3` dereferencing identically to frozen baseline)
- **Release Audit Target**: Git commit `c34069b1a0d23d759e9f3f057550db96e464ac1c` (Wave 3 hierarchical GDSII CAD, Blender Cycles 3D assembly, Nature-grade publication figures, lab notebook & release verifier)
- **Pass 1 Verdict (Pre-Plotting Gates `V-0 .. V-4`)**: **`PASS` (`[pre-plotting-PASS]`)** — Cleared for Wave 3 GDSII CAD & publication visualization subject to mandatory `H2`, `H4`, and post-STA clock-coupling disclosures codified in `artifacts/verif/verified_facts_for_viz.json`.
- **Pass 2 Verdict (Gate `V-5` Clean-Room Repro & CAD/Pixel Audit)**: **`PASS` (`[release-PASS]`)** — Verified across frozen baseline immutability (`0`-byte diff), Wave 3 AST zero-hardcoding, independent `gdstk` + `klayout.db` GDSII DRC & Blender 3D mesh QA, 9-PNG full visual pixel audit, `pdffonts` typography, 22-panel 14-field provenance manifest, `lab_notebook.md` cross-check, and `/tmp/clean_verify_v0_1_0/` clean-room `git archive HEAD` replay.

---

## 1. Executive Summary & `V-0 .. V-5` Gate Matrix

| Gate | Scope | Status | Hostile Verification Summary |
| :--- | :--- | :---: | :--- |
| **`V-0`** | Provenance & Zero-Hardcoding | **`PASS`** | `HEAD == v0.1.0-frozen^{commit}` (`e5d0d68`); clean tracked working tree; append-only archives (`attempt01..03` EDA, `attempt01` physics) intact; AST audit across all 17 Python scripts (8,874 LOC) found **0** hardcoded PPA/loss/benchmark outputs; 15 primary ledgers SHA-256 sealed. |
| **`V-1`** | Physical Conservation & PDK Parity | **`PASS`** | `asap7sc7p5t_28` (`1ps/1ff/1pW`) strictly isolated from `fakeram7_256x256` (`1ns/1pf/1uW`); `212/212` `1x` GDS/LEF cells match at `0.0%` error (`0.270 μm` row height); `0` `dont_use` cells across all 5 merged libs and all 9 synthesized gate netlists; `0.0%` EDA area diff; `100.0%` gate-level VCD pin coverage; `tile_top` SPEF delay shift `+23.345 ps` (`+2.839%`); `0.0 mm²` & `0.0 W` system conservation errors; 3D thermal fixed-point converged (`|ΔT| <= 6.60e-4 °C`, energy balance `<= 3.85e-14`), all corners below `95 / 105 / 85 °C`. |
| **`V-2`** | Bit-Exact RTL Parity & Gate LEC | **`PASS`** | Verilator `5.055` + `cocotb 2.1.0` passed **`122,400`** total vectors/cycles (`72,000` core + `48,000` fabric + `2,400` coupled `tile_top` cycles) with **`0`** bit-exact mismatches (`11/11 PASS`). `EQY v0.71` proved **`6/6 PASS`** formal RTL-to-ASAP7-gate equivalence across P1, P2, P4, and infra arithmetic blocks. |
| **`V-3`** | Formal Safety & Liveness | **`PASS`** | SymbiYosys `0.71` + `Bitwuzla 0.9.1` passed **`8/8 PASS`** (`4/4` core + `4/4` fabric, `0 FAIL`, `0 UNKNOWN`), including **unbounded k-induction (`mode: prove`)** on `shift2_bijection` (all $2^{18}$ defect masks) and `tt_noc_plane_b_safety` (credit conservation, `$onehot0` mutex, XY DOR deadlock-freedom, flit conservation). |
| **`V-4`** | Honest Corners, Ablations & `H1–H5` | **`PASS`** | Live `pytest` passed **`8/8`** (`tests/test_physics.py`, `0` skips) and **`30/30`** (`tests/test_workloads.py`, `0` skips). Independent ledger recomputation confirms **`H1: PASS`**, **`H2: PARTIAL_PASS_WITH_CHARTER_PIVOT`**, **`H3: PASS`** (zero double-counting on `FWHT-MXFP4`: `95.41%` bypass, `0.9900×` CR), **`H4: PASS_WITH_CORNER_DENOMINATOR_NOTE`**, and **`H5: PASS`**. |
| **`V-5`** | Clean-Room Repro & CAD/Pixel Audit | **`PASS`** | `0`-byte diff on frozen dirs (`v0.1.0-frozen..c34069b`); AST audit across `src/viz/*.py` (`3,984` LOC) confirmed 100% ledger-driven plotting & `0` `"诚实"` tokens; independent `gdstk 1.0.2` + `klayout 0.30.14` verified `4/4` GDSII layouts (`0.0 μm²` overlap, `2.6500 mm` Base-HBM / `3.1904 mm` Logic-HBM keepout `>= 2.500 mm`); Blender `4.5.16 LTS` Cycles verified `42` meshes (`0` inverted normals, `0` z-fighting); `9/9` PNG pixel audit + `5/5` `pdffonts` (`TimesNewRoman` + `FandolSong` only) + `22/22` 14-field manifest + `/tmp/clean_verify_v0_1_0` clean-room replay (`exit 0`). |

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

## 6. Gate `V-5`: Pass 2 Final Release Audit (Clean-Room Repro, GDSII/3D CAD & Visual Pixel Audit)

### 6.1 Frozen Baseline Immutability (`v0.1.0-frozen` $\to$ `c34069b`)
- `git rev-parse HEAD` = `c34069b1a0d23d759e9f3f057550db96e464ac1c`.
- `git diff v0.1.0-frozen HEAD -- rtl eda src/physics src/workloads config verif tests` returned **`0` bytes**.
- `git diff v0.1.0-frozen -- rtl eda src/physics src/workloads config verif tests` (working tree) returned **`0` bytes**, and `git status -uno --short` / `git status --short` were completely empty prior to updating the two Pass 2 verification deliverables (`artifacts/verif/gate_summary.json` and `reports/verification_v0_1_0.md`).
- All **15** Pass 1 primary ledgers in `artifacts/verif/verified_facts_for_viz.json` (`SHA-256 = 405cabe746b2b05949cad9b9ccff6cf758dd883ce8d3b7d93dd2608f3cf486f0`) matched their sealed Pass 1 digests 100%.

### 6.2 Wave 3 (`src/viz/*.py`) AST Zero-Hardcoding & Public Phrasing Audit
An automated `ast.parse` literal scan + full source inspection across `src/viz/gen_chiplet_gds.py` (`1,513` LOC), `src/viz/gen_pub_figures.py` (`1,722` LOC), and `src/viz/render_3d_package_blender.py` (`748` LOC) confirmed:
1. **100% dynamic consumption of sealed ledgers**: Every plotted curve, bar height, heatmap matrix, scatter point, callout metric, GDSII cell/die footprint, and 3D package tier dimension is read dynamically from `artifacts/verif/verified_facts_for_viz.json`, `config/{arch_spec,process_params}.json`, `artifacts/eda/{tile_ppa_asap7,pdk_manifest}.json`, `artifacts/physics/{yield_sweep.tsv,benchmark_comparison.tsv,thermal_ablation.json,thermal_map.npz}`, `artifacts/workloads/llm_convergence_metrics.json`, and `artifacts/layout/{gds_drc_report,blender_3d_qa}.json`.
2. **Audit of AST literal hits**: Across 36 tested campaign headline constants, `gen_chiplet_gds.py` contained only the explicit design floor `hbm_gap_mm = max(keepout_min_mm + 0.150, 2.650)` (`L815`), `render_3d_package_blender.py` had `0` data literals (only RGB light color `0.99` on `L535`), and `gen_pub_figures.py` had `0` hardcoded plot coordinates or labels (`make_fig05` lines `1402–1442` plot all 11 codec bars and annotations dynamically from `llm_metrics["codec_benchmarks"]`; lines `1554–1558` list `1.3842`, `1.4088`, `0.99`, and `95.41` solely inside the static `reported_values` provenance summary dict returned for `fig05c`, matching `llm_convergence_metrics.json` exactly).
3. **Neutral public phrasing**: Automated scan across `src/viz/*.py`, `reports/v0_1_0/README.md`, and `reports/v0_1_0/lab_notebook.md` confirmed **`0`** occurrences of self-praising `"诚实"` wording.

### 6.3 Independent Hierarchical GDSII (`gdstk` + `klayout.db`) & Blender 3D Mesh QA

All 4 binary `.gds` files under `artifacts/layout/` were independently loaded and audited from disk via `gdstk 1.0.2` and `klayout.db` (`0.30.14`):

| GDSII Layout File | Top Cell & Hierarchy | DBU (`μm`) | Measured BBox (`gdstk` / `klayout`) | Area vs. Spec Diff | `(201,0)` DRC Blocks & Overlap | Special Rule Verification |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `artifacts/layout/tile_top.gds` | `tile_top` (`25` cells; `107,964` ASAP7 7.5T stdcells @ `0.270 μm` row + `2×` `fakeram7_256x256`) | `0.00025` | `187.7890 × 187.7890 μm` | `35,264.71` vs. `35,264.74 μm²` (`0.000053%` W/H diff) | `8` blocks, **`0.000000 μm²`** overlap | `6` sub-blocks + `2` SRAM macros strictly disjoint inside die boundary |
| `artifacts/layout/compute_chiplet_245mm2.gds` | `compute_chiplet_245mm2` (`7` cells; `36` MX-Core tiles in `2×(18→16)` Shift-2 checkerboard) | `0.00100` | `15,652.4760 × 15,652.4760 μm` | `245.0000 mm²` (`0.000001%` W/H diff) | `37` blocks, **`0.000000 μm²`** overlap | `32` active + `4` Shift-2 spare cores + UCIe/NoC periphery (`0.0 μm²` outside die) |
| `artifacts/layout/base_die_14nm_280mm2.gds` | `base_die_14nm_280mm2` (`2` cells; `64` MB 6T SRAM banks + `TT-NoC`/`BPD-GR`/PHY) | `0.00100` | `16,733.2010 × 16,733.2010 μm` | `280.0000 mm²` (`0.000003%` W/H diff) | `75` blocks, **`0.000000 μm²`** overlap | `64` SRAM banks + `11` controller/PHY blocks (`0.0 μm²` overlap) |
| `artifacts/layout/chongming1_package_3p5d.gds` | `chongming1_package_3p5d` (`3` cells; `3.8×` XDFOI-B RDL, `4×` `[1-on-1]` stacks, `4×` 8-Hi HBM3, `4×` Si-bridges) | `0.00100` | `68,000.0000 × 47,947.0590 μm` | `3,260.4000 mm²` (`0.000000%` W/H diff) | `8` blocks, **`0.000000 μm²`** overlap | KLayout `separation_check(2,500 μm)` = **`0` violations**; Base-to-HBM = **`2.6500 mm >= 2.500 mm`**; Logic-to-HBM = **`3.1904 mm >= 2.500 mm`** |

- **Blender `4.5.16 LTS` 3D Assembly & Mesh QA (`artifacts/layout/blender_3d_qa.json`)**: Rendered headlessly via Apple Silicon `METAL_GPU` Cycles (`72` adaptive samples + OpenImageDenoise, `1920×1080`, `9.95 s` wall time) at `10.0 mm / Blender unit` matching the GDSII coordinates (`68.0 × 47.947 mm` RDL, `15.6525 mm` 7nm Logic-TOP, `16.7332 mm` 14nm Base-BOTTOM, `11.0 × 11.0 mm` 8-Hi HBM3 stacks, `2.65 mm` lateral HBM3 keepout, `26` DLC copper microfins). Mesh QA verified **`42` mesh objects** (`23,428` polygons) with **`0` inverted-normal objects** (positive signed volume on all 42 closed solids), **`0` non-manifold edges**, and **`0` coplanar/AABB z-fighting overlaps** (`mesh_qa_pass == true`).

### 6.4 Full Visual Pixel Audit (9 Rendered PNGs), `pdffonts` Typography & 22-Panel Provenance Manifest
1. **Direct Visual Pixel Inspection (`read_file` across all 9 PNGs in `reports/figures/`)**:
   - `fig00_chongming1_3p5d_exploded_3d.png` & `fig00_chongming1_3p5d_ortho_cutaway.png`: Crisp `1920×1080` studio AgX rendering; all 7 vertical tiers (BGA solder balls, ABF substrate + MLCCs, XDFOI-B RDL + gold Si-bridges + red keepout rails, 4 lateral 8-Hi HBM3 stacks, 4 teal 14nm Base-SRAM dies, 6 μm CoW Cu-Cu + dummy Cu thermal pillars, 4 navy/blue/crimson Shift-2 checkerboard 7nm Logic-TOP chiplets, cutaway copper-microfin DLC cold plate with blue/red ports) are clearly separated with zero clipping or z-fighting artifacts.
   - `fig01_architecture_and_gds.png` (`a–d`), `gds_package_floorplan_plate.png`, & `gds_tile_top_plate.png`: Exact numeric parity (`SS 1.15× @ 1.0282 GHz | MXFP4 2,156 / MXFP8 1,078 / BF16 539 TF | 639.8 W`, `68.0 × 47.9 mm`, `2.65 mm >= 2.50` thermal keepout, `107,964` placed cells across 6 sub-blocks + `2×` `2,752 μm²` FakeRAM7 macros, and `100%` `V-0..V-5` scorecard across `212/212` cells, `122,400` vectors, `8/8` SBY, `6/6` EQY, `38/38` pytest, `4` GDS layouts).
   - `fig02_duv_yield_cost_pareto.png` (`a–d`): Shaded `N=1` reticle-illegal zone (`>858 mm²`), locked `N=4` `$1,629` star vs. 7nm-Base ablation, dual Ascend 910C wafer baselines (`43.65 / 49.21 / 52.62` vs. `20.25 / 27.68 / 34.53` same-corner and `27.68` nominal dashed line) with explicit red callout disclosing conservative XDFOI-B `3.5×` reticle cap on P0's `3.8×` RDL, 6-component BOM stacks (`$1,628.97` P0 nom, `$2,237.45` P1 nom), and Shift-2 `+22.3 pp` (`70.8% -> 93.1%`) yield recovery curve.
   - `fig03_asap7_7nm_ppa_and_closure.png` (`a–d`): `attempt01 -> 02 -> 03` OpenSTA closure (`0.2277 -> 0.7680 -> 1.0282 GHz`, `4.52×`, with `SPEF 1.18 / 1.25× 0.95 / TT 1.62 GHz` sensitivity markers and `1.50 GHz` pre-RTL dashed line explicitly marked unused), 5-point `500–1000 ps` Pareto curves, `H1` side-by-side dual-sublane (`5.31×` density, `0.17×` energy) and single-block RTL (`2.66×` density, `0.34×` energy) bars with `1.71% / 0.31%` `FWHT-32` area callout, and `TT-NoC` vs. 4-VC baseline (`-72.1%` area, `-78.9%` cells, `2.41×` $f_{\max}$, `-14.4%` SS power).
   - `fig04_thermal_3d_checkerboard.png` (`a–d`): Unified-colorbar `24×24` spatial heatmaps (`71.4 °C` legal checkerboard vs. `87.8 °C` hot-on-hot vs. `108.9 °C` illegal Logic-on-Logic), post-EDA sealed P0/P1 junction temperatures across all corners below `95 / 105 / 85 °C`, `SC-OPF` transient MoE plot (`ΔT = −12.43 °C` from `87.29 °C` to `74.86 °C`, `0.70%` throughput stall `<= 3%`, `118` migrations) explicitly tagged as an external sensitivity study excluded from P0 RTL, and 3D-SeDRAM thermal cliff (`0.941 W/mm²` cold-plate DLC `85 °C` ceiling vs. `3.904 W/mm²` silicon microchannel ceiling, with `0.531 W/mm²` Chongming-1 nominal heat flux marker).
   - `fig05_llm_convergence_and_codec.png` (`a–d`): 6-regime MPS WikiText-2 PPL delta bars (`+0.55%` `MXFP8` pass, `+3.81%` `MXFP4`, `+4.15%` hybrid, `+6.07%` naive, `-0.59%` Hopper 14b) with explicit `H2` route-boundary disclosure (`MXFP8` `1,078 TF` locked as default pre-training at `1,626 / 3,178 tok/s/pkg`; `MXFP4` `37.2%` error reduction locked to inference/QAT), `K=32..16,384` `36b-CSA` vs. Hopper 14b log-log scaling (`0.0` bit-exact at `K=32`, `1,798×–30,783×` suppression), all 11 `BPD-GR` real-tensor benchmarks with crimson `FWHT-MXFP4` `0.99× | 旁路 95.4% (反重复计权)` bar at bottom, and 8-accelerator matched-budget scatter (`21.90 tok/s/HBM = 5.01×` vs. 910C, with Groq/Cerebras `HBM=0` box).
   - *Non-blocking minor cosmetic observations*: Vertical reference guide lines pass lightly behind legend text in `fig04d` and behind bar text labels in `fig05c`, and brown HBM temperature numbers (`55.5`, `52.1`) slightly touch adjacent green bar borders in `fig04b`; all digits and Chinese/Latin characters remain 100% legible with zero missing glyphs, zero tofu boxes, and zero data occlusion.
2. **`pdffonts` Vector Typography Audit (`5/5 PASS`)**:
   - Running `.eda_tools/mamba_eda/bin/pdffonts` across `reports/figures/fig0{1..5}_*.pdf` confirmed that every PDF embeds **only** `TimesNewRomanPSMT`, `TimesNewRomanPS-BoldMT`, `FandolSong-Regular`, and `FandolSong-Bold` (`CID TrueType` / `CID Type 0C`, `Identity-H`, `emb=yes`, `sub=yes`, `uni=yes`; **`0`** `DejaVuSans`, `Helvetica`, `Arial`, or `STIX` fallback fonts).
3. **14-Field Provenance Manifest (`22/22 PASS`)**:
   - All **22** panel records in `reports/figures/panel_provenance_manifest.json` (`2` `fig00` 3D renders + `20` `fig01a..fig05d` 2D panels) populate all **14** required schema fields (`figure_id`, `panel_id`, `script_relpath`, `script_sha256`, `git_commit`, `input_relpaths`, `input_sha256s`, `run_id_or_engine_version`, `structure_chain_pose_or_frame_ids`, `evidence_tier`, `denominator_and_exclusions`, `aggregation_method`, `reported_values`, `units`) plus `mandatory_caveat`, with 100% verified SHA-256 parity on every script and input ledger.

### 6.5 Lab Notebook (`reports/v0_1_0/lab_notebook.md`) Cross-Check & Open-Source Attribution
- Cross-checked every numerical table and prose claim in `reports/v0_1_0/lab_notebook.md` (`23,735` bytes) and `reports/v0_1_0/README.md` (`2,290` bytes) against `artifacts/verif/verified_facts_for_viz.json`: 100% exact numeric agreement across P0/P1 corners, 9-module ASAP7 LVT PPA, `attempt01..03` timing closure, `H1..H5` verdicts and caveats (`H2` `MXFP8` default pre-training pivot with `1,626.06 / 3,178.42 tok/s/pkg` vs. `1,951.27 / 3,814.10` experimental hybrid upper bound; `H3` `0.9900×` / `95.41%` anti-double-counting bypass; `H4` dual 910C wafer denominators + conservative `3.5×` XDFOI-B cap; `SC-OPF` external sensitivity tag), and 8-accelerator comparison.
- Verified complete open-source attribution in Section 3 covering all **10** upstream projects/assets (`YosysHQ OSS CAD Suite`, `OpenSTA 3.2.0 + CUDD 3.0.0`, `OpenROAD-flow-scripts / ASAP7 & Sky130HD`, `Verilator 5.055 + cocotb 2.1.0`, `Chiplet-Actuary`, `ZigZag`, `Vortex / Ventus RISC-V GPGPU`, `gdstk 1.0.2 + KLayout 0.30.14`, `PyTorch 2.14.1 (Apple Silicon MPS)`, and `Blender 4.5.16 LTS + Fandol Fonts`), alongside explicit cross-domain transfer attributions (IEEE 802.1Qbv TSN, FWHT-32, Shift-2 monotonic array repair, and bit-plane/Golomb-Rice `BPD-GR`).

### 6.6 Clean-Room `git archive HEAD` Reproducibility Replay (`/tmp/clean_verify_v0_1_0/`)
- Extracted `git archive HEAD` into an isolated clean-room directory `/tmp/clean_verify_v0_1_0/` (no `.git` history, no untracked caches), symlinked `.eda_tools`, and executed `.eda_tools/mamba_eda/bin/python reports/v0_1_0/release/verify_release.py --run-gates` (which executes all 5 release audit gates followed by `bash scripts/run_all_gates.sh --verify`):
  1. `verify_release.py` static checks: **`5/5 PASS`** (`ledger_sha256` `15/15` match, `gds_and_3d_qa` `4/4` GDS + Blender QA `PASS`, `pdffonts_and_manifest` `5/5` PDFs + `22` manifest panels `PASS`, `public_phrasing` `0` forbidden tokens `PASS`).
  2. `bash scripts/run_all_gates.sh --verify`: **`PASS` (`exit 0`)** — rebuilt 5 merged ASAP7 NLDM Liberty libraries + behavioral Verilog (`212/212` GDS/LEF `0.0%` err, `5/5` Yosys+OpenSTA self-tests `PASS`), passed `8/8` physics `pytest` (`0.85 s`, `0` skips) and `30/30` PyTorch MPS workload `pytest` (`1.09 s`, `0` skips), re-executed `ppa_aggregator --mode post_eda_sealed` (`2,156.29 TF`, `639.83 W`, `$1,628.97`) and `system_workload_cosim`, regenerated all 4 GDSII layouts (`all_drc_pass=True`, `ov=0`, `min_keepout=2.650 mm`), and regenerated all 5 PDF+PNG figures + 22-panel manifest (`19 s` total wall time).
  3. **Timestamp Determinism & Release Packaging Note**: Running `bash scripts/run_all_gates.sh --verify` *before* `verify_release.py` refreshes the wall-clock `generated_utc` field written by frozen `eda/scripts/prep_asap7_lib.py` (`line 608`) inside `artifacts/eda/pdk_manifest.json` (as well as `generated_utc` in `gds_drc_report.json` and `panel_provenance_manifest.json`), whereas all 14 other primary ledgers—including freshly regenerated `chiplet_system_ppa.json`, `benchmark_comparison.tsv`, and `llm_convergence_metrics.json`—are 100% bit-for-bit deterministic, and JSON comparison confirmed `pdk_manifest.json` stripped of `generated_utc` is **100.0% identical** (all 5 merged `.lib` SHA-256s and all 9 payload keys identical). Release verification on an archive should therefore invoke `verify_release.py` or `verify_release.py --run-gates` (which verifies sealed SHA-256 digests first, then runs `run_all_gates.sh --verify`).
  4. Removed `/tmp/clean_verify_v0_1_0` completely after replay (`exit 0`).
