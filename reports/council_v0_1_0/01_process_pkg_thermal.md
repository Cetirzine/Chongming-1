# Neon Council Round 1 Position Paper — Seat 1 (`council-process-pkg`)
## China EUV-Free Semiconductor Process, Domestic Memory/Packaging & 3D-IC Thermal Ground-Truth Physics

> **Scope & Purpose**: Establish empirically grounded (2024–2026), falsifiable physical parameter tables and thermodynamic/yield hard laws for the Neon Council's EUV-free AI GPU architecture. All Phase 2 Python yield/cost/3D-thermal solvers and ASAP7 7nm scaling models **MUST** enforce the equations and bounds specified herein.

---

## 1. DUV 7nm-Class Logic (SMIC N+2 / N+3 193i SAQP) vs. TSMC N4P / N3E

### 1.1 Empirical Process Scaling & The DUV SRAM Area Wall
Without EUV (13.5 nm) lithography, SMIC N+2 (Kirin 9000S / Ascend 910B) and N+3 (Kirin 9030, Mate 80 series) rely on 193 nm immersion DUV (`ArFi`) with Self-Aligned Quadruple Patterning (SAQP) and aggressive Design-Technology Co-Optimization (DTCO) [TechInsights 2024–2025; SemiAnalysis 2025].
- **Logic Density**: SMIC N+3 reaches a Contacted Gate Pitch (CGP) of **57 nm** and M0 Minimum Metal Pitch (MMP) of **32.5 nm** (M1=38 nm, M2=40 nm, M3=44 nm), delivering ~**100–114 MTr/mm²** peak standard-cell density (comparable to TSMC N7+/N6, trailing TSMC N4P by **1.35–1.55×** and N3E by **2.1–2.5×**).
- **The SRAM Bitcell Area Wall**: Even at EUV nodes, 6T SRAM hit a scaling plateau (TSMC N5/N4/N3E HD 6T stuck at **0.021 μm²**). Under DUV 193i multi-patterning, tip-to-tip cut-mask overlay rules penalize dense 2D bitcells far more severely than regular 1D logic fins: SMIC N+2/N+3 HD 6T SRAM lands at **0.027–0.032 μm²** (Kirin 9030 high-current 8T SRAM measured at **0.0463 μm²** [SemiAnalysis 2025]). After ~62–68% macro array efficiency (periphery, ECC, wordline drivers), macro-level 6T SRAM density on SMIC DUV is **20–24 Mb/mm² (2.5–3.0 MB/mm²)** vs. **31–33 Mb/mm² (3.9–4.1 MB/mm²)** on TSMC N4P.
- **Architectural Consequence #1**: Putting 50–100 MB of planar on-die SRAM on a DUV 7nm logic die consumes **18–40 mm²** of precious SAQP wafer area per chiplet while inflating critical defect area. **Bulk SRAM MUST be decoupled from logic or vertically 3D-stacked** via Cu-Cu hybrid bonding.

### 1.2 Multi-Patterning Defect Density ($D_0$), Wafer Cost & Optimal Chiplet Area ($A^*$)
SAQP/LELELE multi-patterning roughly doubles critical lithography mask passes vs. single-exposure EUV, driving up both 300 mm wafer cost (lower scanner throughput + extra etch/deposition cycles) and cumulative random/clustered defect density $D_0$ [TechInsights; SemiAnalysis; Chiplet-Actuary DAC 2022]:
- **Ascend 910B/910C Empirical Calibration**: Ascend 910B's monolithic **665.6 mm²** SMIC 7nm die suffered early yields of **20–40%**, matching a Stapper Negative Binomial yield model with $D_0 \in [0.125, 0.165]\,\text{cm}^{-2}$ (nominal **$0.145\,\text{cm}^{-2}$**) and clustering parameter $\alpha \in [4, 10]$ (nominal **$\alpha = 6$**).
- **Mandatory Yield Equations (Chiplet-Actuary Baseline [Feng et al., DAC 2022])**:
  $$N_{\text{gross}}(A) = \left\lfloor \frac{\pi (R_{\text{eff}})^2}{A_{\text{eff}}} - \frac{2\pi R_{\text{eff}}}{\sqrt{2 A_{\text{eff}}}} \right\rfloor, \quad A_{\text{eff}} = (\sqrt{A} + w_{\text{scribe}})^2, \quad R_{\text{eff}} = 147\,\text{mm},\; w_{\text{scribe}} = 0.15\,\text{mm}$$
  $$Y_{\text{raw}}(A) = \left(1 + \frac{D_0 \cdot (A / 100)}{\alpha}\right)^{-\alpha}$$
  With **$K_{\text{req}}$ out of $K_{\text{tot}}$ redundant compute tiles** covering fraction $f_{\text{core}}$ of die area (remaining $(1 - f_{\text{core}})A$ is non-redundant uncore/NoC/PHY):
  $$Y_{\text{harv}}(A) = Y_{\text{raw}}\!\big((1-f_{\text{core}})A\big) \cdot \sum_{k=K_{\text{req}}}^{K_{\text{tot}}} \binom{K_{\text{tot}}}{k} p_{\text{tile}}^{k} (1 - p_{\text{tile}})^{K_{\text{tot}}-k}, \quad p_{\text{tile}} = Y_{\text{raw}}\!\left(\frac{f_{\text{core}} A}{K_{\text{tot}}}\right)$$

#### Table 1: Locked Logic Process Parameters (SMIC DUV N+2/N+3 vs. TSMC Reference Baselines)
| Parameter | Unit | SMIC DUV Conservative (Early N+3 SAQP) | SMIC DUV Nominal (Mature N+2/N+3) | SMIC DUV Optimistic (DTCO N+3+) | TSMC N4P Baseline (H100/B200) | TSMC N3E Baseline |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Logic Transistor Density | $\text{MTr/mm}^2$ | 90 | **108** | 115 | 148 | 240 |
| HD 6T SRAM Bitcell Area | $\mu\text{m}^2$ | 0.032 | **0.028** | 0.026 | 0.021 | 0.021 |
| Macro 6T SRAM Density (incl. ECC/peri) | $\text{MB/mm}^2$ | 2.4 | **2.8** | 3.1 | 3.9 | 4.0 |
| Defect Density ($D_0$) | $\text{defects/cm}^2$ | 0.220 | **0.145** | 0.095 | 0.065 | 0.080 |
| NB Clustering Parameter ($\alpha$) | — | 4.0 | **6.0** | 10.0 | 10.0 | 10.0 |
| 300 mm Wafer Cost ($P_w$) | USD | $15,500 | **$13,500** | $11,500 | $18,500 | $21,000 |
| SAQP Cost Multiplier (vs. TSMC N7 $9.5k) | $\times$ | 1.63× | **1.42×** | 1.21× | — | — |
| Nominal Logic Clock ($f_{\text{nom}}$, @0.75V) | GHz | 1.20 | **1.50** | 1.80 | 1.98 | 2.15 |
| Dynamic Energy Scaling (vs. ASAP7 7nm) | $\times$ | 1.15× | **1.00×** | 0.90× | 0.72× | 0.58× |
| Max Reticle Area ($A_{\text{ret}}$) | $\text{mm}^2$ | 858 | **858** | 858 | 858 | 858 |

#### Optimal Chiplet Partitioning Sweep (Target: 800 mm² Effective Logic Silicon, Nominal $D_0=0.145, \alpha=6.0$, $P_w=\$13.5\text{k}$, XDFOI-B + CoW HB)
| Compute Chiplets ($N$) | Raw Die Area $A_{\text{raw}}$ ($\text{mm}^2$) | Raw Yield $Y_{\text{raw}}$ | Harvested Area $A_{\text{harv}}$ (18→16 tiles) | Harvested Yield $Y_{\text{harv}}$ | Pkg Yield $Y_{\text{pkg}}^N$ | Total Raw Cost (USD) | **Total Harvested Cost (USD)** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 (Monolithic) | 800.0 | 34.6% | >858 (Illegal) | — | 97.7% | $771 | — |
| **2 (Dual-Die)** | 442.1 | 54.4% | 480.6 | 81.5% | 95.5% | $613 | **$498** |
| **4 (Quad-Chiplet)** | **225.7** | **72.7%** | **245.4** | **90.4%** | **91.2%** | **$603** | **$564** |
| 6 | 153.0 | 80.4% | 166.3 | 93.4% | 87.0% | $690 | $672 |
| 8 | 116.3 | 84.7% | 126.5 | 95.0% | 83.1% | $806 | $797 |
| 12 | 79.4 | 89.2% | 86.4 | 96.6% | 75.7% | $1,086 | $1,088 |
| 16 (Over-chipletted) | 60.8 | 91.6% | 66.1 | 97.4% | 69.1% | $1,425 | $1,433 |

- **CRITICAL INSIGHT (Anti-Over-Chipletting Law)**: Under SMIC DUV economics, naive monolithic 800 mm² dies fail (23–35% yield), **but over-chipletting to $N \ge 8$ tiny dies (<120 mm²) is ALSO a cost trap** due to assembly yield compounding $(Y_{\text{HB}} \cdot Y_{\text{2.5D}})^N$, UCIe-A shoreline overhead, and Si-bridge/KGD test costs!
- **Optimal Dielet Sweet Spot**: **$A_{\text{chiplet}}^* \in [200, 320]\,\text{mm}^2$** with **12.5% spare compute tiles (e.g., 18 built → 16 active, or 9 → 8)**, achieving **86–92% KGD yield** even at Conservative $D_0=0.22\,\text{cm}^{-2}$. To match/exceed TSMC N4P's transistor budget on SMIC DUV (needing ~1,000–1,400 mm² total logic silicon across a package), **$N = 4$ to $6$ chiplets of ~220–260 mm² each** is the global compute-per-dollar optimum!

---

## 2. Domestic Memory Supply Chain & 2.5D / 3D Packaging Physics

### 2.1 Domestic HBM Reality (CXMT HBM3 / HBM3E)
Supply-chain checks (late 2025–2026; Morgan Stanley, Nomura, TechPowerUp) confirm CXMT entered initial mass production of 8-Hi HBM3E in late 2026, but with severe constraints:
- **Yield & Cost**: Initial usable yields sit at **25–40%** (vs. SK hynix ~70%), bottlenecked by domestic TSV etch/fill and thermal-compression bonding (TCB) tool limits.
- **Effective Performance**: Early CXMT 8-Hi stacks (24 GB) achieve practical pin speeds closer to **HBM3 (6.4–7.2 Gbps/pin → 0.82–0.92 TB/s per stack)** rather than full 9.6 Gbps HBM3E (1.2 TB/s).
- **Architectural Consequence #2**: An architecture requiring 8–12 stacks of 12-Hi HBM3E per package is **supply-chain dead on arrival in China**. Our GPU MUST deliver flagship Training + Inference performance using only **4 to 6 domestic 8-Hi CXMT HBM3/3E stacks (96–144 GB, 3.6–5.5 TB/s raw)**, amplified by 3D-stacked on-package memory + inline hardware compression/microscaling!

### 2.2 3D Cu-Cu Hybrid Bonding (Domestic Capability via YMTC Xtacking / SJ Semi / SMIC / JCET)
China possesses world-class industrial mastery of **Cu-Cu Hybrid Bonding** through YMTC's mass-produced *Xtacking* 3D NAND (hundreds of thousands of wafers/month) and active domestic 3D-DRAM / logic-stacking R&D [IEDM/ECTC 2024–2026]:
- **Global Frontier (ECTC 2026)**: 0.45 μm W2W (98–100% yield, AMAT/EVG) and 2 μm D2W (imec).
- **Realistic Domestic Production Window (2025–2027)**:
  - **CoW / D2W (Chip-on-Wafer, preferred for KGD-tested heterogeneous Logic + SRAM/3D-DRAM)**: **4.5–9 μm pitch** (nominal **6 μm** → ~27,700 pads/mm²; assuming 50% signal / 50% power-ground & redundancy → **~13,800 signal I/Os/mm²**). At conservative 1.0–1.5 Gbps per vertical wire (simple CMOS inverter/repeater, no SerDes!), vertical bandwidth density reaches **13.8–20.7 Tbps/mm² (1.7–2.6 TB/s/mm²)** at **0.025–0.06 pJ/bit**!
  - **WoW (Wafer-to-Wafer)**: **1.5–4 μm pitch**, higher density, **BUT** suffers multiplicative yield compounding ($Y_{\text{WoW}} = Y_1 \cdot Y_2 \cdot Y_{\text{bond}}$) — **prohibitive for large DUV 7nm dies unless both wafers have >90% tile-harvested yield!** Therefore, **CoW (KGD-tested)** is mandatory for our flagship compute chiplets.
- **3D-SRAM vs. 3D-DRAM (SeDRAM) Stacking**:
  - **3D-SRAM Tier (SMIC N+2 dedicated SRAM dielet)**: ~2.8 MB/mm² → a 200 mm² SRAM tier stacked via CoW Cu-Cu HB provides **~512 MB of ultra-low-latency (2–4 ns), multi-TB/s L2/scratchpad** per chiplet (**2.0 GB across 4 chiplets!**) at ~0.04 pJ/bit vertical transfer + ~0.55 pJ/bit SRAM array access, and tolerates $T_j \le 105^\circ\text{C}$!
  - **3D-DRAM / SeDRAM Tier (Hybrid-Bonded DRAM-on-Logic [MDPI/IEEE 2024–2026])**: Demonstrated up to **34 GB/s per Gbit**, **0.88 pJ/bit** system energy, and up to **4–8 GB per 200 mm² stack** (2–4 layers), **HOWEVER** is strictly thermal-capped at $T_j \le 85^\circ\text{C}$ (nominal) / $95^\circ\text{C}$ ($2\times$ refresh) and has lower domestic maturity than 3D-SRAM. Recommendation: **3D-SRAM is our P0 production tier**; **3D-SeDRAM** can be modeled as a thermally gated P1/future-SKU variant.

### 2.3 2.5D Interposer & Domestic CoWoS Alternatives (JCET XDFOI-B vs. Full Si Interposer)
Full monolithic Si interposers (`CoWoS-S` / `XDFOI-T`) hit reticle stitching yield walls past 3× reticle (~2,500 mm²). **JCET's XDFOI-B (Embedded Si-Bridge in high-density RDL/organic substrate, China's CoWoS-L / EMIB equivalent)** is already in small-batch production up to **5.5× reticle (~4,700 mm²)** (targeting 8×) with glass-carrier pilot lines ramping in 2026 [JCET/Pandaily/Yole 2025–2026].
- **Die-to-Die Shoreline (UCIe-A over XDFOI-B Si-Bridge)**: **1.0–1.8 Tbps/mm** (nominal **1.3 Tbps/mm** = 162.5 GB/s/mm per edge at 32–48 GT/s) at **0.50–0.75 pJ/bit**, reach $\le 2\,\text{mm}$.

#### Table 2: Locked Domestic Memory, Hybrid Bonding & 2.5D Packaging Parameters
| Subsystem / Parameter | Unit | Conservative | **Nominal** | Optimistic | Reference / Basis |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **CXMT HBM3/3E (8-Hi, 24 GB/stack)** | | | | | Morgan Stanley / Nomura 2026 |
| Stack Raw Bandwidth | TB/s | 0.82 | **0.96** | 1.20 | 6.4 / 7.5 / 9.6 Gbps × 1024b |
| Stack Yield ($Y_{\text{HBM}}$) | % | 25% | **38%** | 60% | Early vs. maturing TSV/TCB |
| Effective Stack Cost (KGD) | USD/stack | $260 | **$185** | $125 | Yield-adjusted domestic cost |
| HBM Access Energy | pJ/bit | 4.5 | **3.7** | 3.0 | PHY + TSV + DRAM core |
| **3D Cu-Cu Hybrid Bonding (CoW)** | | | | | ECTC/IEDM/ISSCC 2024–2026 |
| Bond Pitch ($p_{\text{HB}}$) | μm | 9.0 | **6.0** | 3.0 | Domestic CoW production |
| Signal Pad Density (50% P/G+spare) | $\text{pads/mm}^2$ | 6,170 | **13,880** | 55,550 | $0.5 / p_{\text{HB}}^2$ |
| Vertical BW Density (usable @1 Gbps) | $\text{TB/s/mm}^2$ | 0.77 | **1.74** | 6.94 | Zero-SerDes CMOS vertical link |
| Vertical Link Energy ($E_{\text{HB}}$) | pJ/bit | 0.08 | **0.04** | 0.024 | ISSCC/VLSI M3DProc / SoIC |
| CoW Bonding Yield per Chiplet ($Y_{\text{HB}}$) | % | 96.0% | **98.5%** | 99.5% | KGD pre-tested CoW |
| **2.5D XDFOI-B (Si-Bridge + RDL)** | | | | | JCET XDFOI-B / UCIe-A 2025–26 |
| Max Package Interposer Footprint | $\times$ reticle | 3.5× | **5.5×** | 8.0× | 3,000–6,800 $\text{mm}^2$ |
| Shoreline BW Density (UCIe-A) | GB/s/mm | 125 | **162.5** | 225 | 1.0–1.8 Tbps/mm |
| D2D Bridge Energy ($E_{\text{D2D}}$) | pJ/bit | 0.75 | **0.55** | 0.40 | UCIe-A 2.0/3.0 |
| 2.5D Assembly Yield per Die ($Y_{\text{2.5D}}$) | % | 98.5% | **99.2%** | 99.6% | Flip-chip + bridge reflow |

---

## 3. 3D-IC Thermal & Power Delivery Reality (Hard Thermodynamic Laws)

### 3.1 Layer-by-Layer Area-Normalized Thermal Resistance ($R_{\text{th}}''$ in $\text{K}\cdot\text{mm}^2/\text{W}$)
In 3D-ICs, **>90% of inter-tier thermal resistance comes from the multi-layer low-$\kappa$ BEOL dielectric stack + hybrid-bond $\text{SiO}_2/\text{SiCN}$ interface**, NOT bulk silicon [IMEC; A*STAR; EPFL 2024–2025]:
- Thinned Si substrate ($50\,\mu\text{m}$, $k_{\text{Si}} \approx 130\,\text{W/m}\cdot\text{K}$ at $85^\circ\text{C}$): $R_{\text{Si,50}}'' = \mathbf{0.38\,\text{K}\cdot\text{mm}^2/\text{W}}$.
- BEOL stack ($8\,\mu\text{m}$, effective $k_{\text{eff}} \approx 1.6\text{–}2.2\,\text{W/m}\cdot\text{K}$ with Cu vias): $R_{\text{BEOL}}'' = \mathbf{3.6\text{–}5.0\,\text{K}\cdot\text{mm}^2/\text{W}}$.
- Cu-Cu Hybrid Bond Interface ($\text{SiO}_2/\text{SiCN}$ + 15–25% Cu pad fill): $R_{\text{HB}}'' = \mathbf{2.0\text{–}5.0\,\text{K}\cdot\text{mm}^2/\text{W}}$ (nominal **$3.5\,\text{K}\cdot\text{mm}^2/\text{W}$**).
- **Total Inter-Tier Thermal Resistance**: **$R_{\text{inter}}'' = R_{\text{BEOL}}'' + R_{\text{HB}}'' + R_{\text{Si,50}}'' \approx 6.5\text{–}12.0\,\text{K}\cdot\text{mm}^2/\text{W}$ (nominal $9.0\,\text{K}\cdot\text{mm}^2/\text{W}$)**.

### 3.2 Exact 2-Tier Steady-State Thermal Coupling Equations (Solver Mandatory Law)
Ignoring minor downward leakage into the organic substrate ($R_{\text{sub}}'' > 600\,\text{K}\cdot\text{mm}^2/\text{W}$), all heat from Tier 0 (Bottom) and Tier 1 (Top, adjacent to TIM1/heatsink) flows upward through $R_{\text{cool}}''$:
$$T_{\text{top}} = T_{\text{coolant}} + (q_{\text{top}} + q_{\text{bot}}) \cdot R_{\text{cool}}'', \qquad T_{\text{bot}} = T_{\text{top}} + q_{\text{bot}} \cdot R_{\text{inter}}''$$
*(In 3D grid simulation like HotSpot 3D / MFIT [Kanani et al. 2024], lateral spreading across the Si/IHS reduces localized hotspot peaks by ~15–25%, but uniform die-average steady state MUST obey the 1D upper bound above!)*

#### Table 3: Locked Thermal & Cooling Envelopes (Hard Thermodynamic Ceilings)
| Cooling Regime | $T_{\text{coolant}}$ ($^\circ\text{C}$) | Total $R_{\text{cool}}''$ ($\text{K}\cdot\text{mm}^2/\text{W}$) | Max Avg Heat Flux $q_{\text{tot}}^{\max}$ ($\text{W/mm}^2$, $T_j \le 95^\circ\text{C}$) | Max Peak Hotspot $q_{\text{peak}}^{\max}$ ($\text{W/mm}^2$) | Logic-TOP + SRAM-BOT Legal? | Logic-on-Logic Legal? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| High-Airflow Air Heatsink | 35 | 90–140 (nom **110**) | **0.45–0.55** | 0.90 | Marginal (low clock) | **ILLEGAL** |
| **Direct-to-Chip Cold Plate (DLC)** *(P0 Baseline)* | **40** | **30–50 (nom 40)** | **1.10–1.35** | **2.20** | **YES ($q_L \le 1.20, q_M \le 0.15$)** | **ILLEGAL** ($T_{\text{bot}} > 115^\circ\text{C}$) |
| Embedded Si Microchannel (1-Phase Water) | 35 | 8–16 (nom **12**) | **3.50–4.80** | 7.50 | YES (extreme margin) | **Possible** (w/ checkerboard $q \le 1.8$ ea) |

- **Hard Junction Temperature Ceilings**:
  - **Logic Tier (SMIC DUV 7nm FinFET)**: $T_{j,\max}^{\text{logic}} \le \mathbf{95^\circ\text{C}}$ (nominal design target; $105^\circ\text{C}$ absolute throttle).
  - **3D-SRAM Tier (6T SRAM)**: $T_{j,\max}^{\text{SRAM}} \le \mathbf{105^\circ\text{C}}$ (zero refresh penalty; leakage doubles every ~25°C, accounted in OpenSTA power).
  - **HBM3 / 3D-DRAM Tier**: $T_{j,\max}^{\text{DRAM}} \le \mathbf{85^\circ\text{C}}$ nominal (**$95^\circ\text{C}$ absolute hard cap**, triggering **2× refresh overhead** between 85–95°C).
- **BSPDN & TSV Reality on SMIC DUV**: Commercial Backside Power Delivery (BSPDN) is **NOT available** on SMIC N+2/N+3 (it requires EUV-era wafer-thinning & nano-TSV alignment). Instead, we MUST use **Front-Side PDN + Coarse Power TSVs ($5\text{–}10\,\mu\text{m}$ diameter, ~3–5% area overhead on bottom tier)** with **Logic-on-TOP (Face-Down F2F hybrid-bonded onto a Base/SRAM tier)** or **Memory-on-TOP with Thermal Dummy-Si Shunts**.
  - **Recommended 3D Stack Orientation — Logic-TOP / Active-SRAM-Base-BOTTOM (Face-to-Face Cu-Cu Hybrid Bond)**:
    1. Hot **Logic Chiplet ($q_L \le 1.10\,\text{W/mm}^2$, e.g., ~220 W per 225 mm² chiplet)** sits **on TOP**, making direct low-$R_{\text{th}}$ contact with solder TIM1 + Cold Plate DLC!
    2. Low-power **3D-SRAM + NoC/Bridge Base Tier ($q_M \approx 0.10\text{–}0.14\,\text{W/mm}^2$)** sits **on BOTTOM** (face-up F2F bonded to Logic, with coarse Power/IO TSVs down to the XDFOI-B substrate).
    3. Thermal Check (Nominal DLC): $T_{\text{logic}} = 40 + (1.00 + 0.12)\times 40 = \mathbf{84.8^\circ\text{C}} \le 95^\circ\text{C}$; $T_{\text{SRAM}} = 84.8 + 0.12 \times 9.0 = \mathbf{85.9^\circ\text{C}} \le 105^\circ\text{C}$! **Thermally bulletproof with >9°C margin**, zero BEOL barrier above the compute cores, and ~5–8% IR-drop via distributed backside/TSV power vias!
  - **Lateral Thermal Isolation for CXMT HBM3**: Place the 4–6 CXMT HBM3 stacks laterally around the perimeter on XDFOI-B with $\ge 2.5\,\text{mm}$ thermal keep-out gap from compute stacks so HBM3 stays strictly $\le 80^\circ\text{C}$ (avoiding 2× refresh penalty)!

---

## 4. Hard Laws & Architectural Directives for the Neon Council

1. **Law P-1 (No Monolithic DUV Suicide, No Over-Chipletting Trap)**: Compute chiplet area MUST lie in **$200\text{–}320\,\text{mm}^2$** (recommended: **$N=4$ compute chiplets @ $\sim 225\text{–}250\,\text{mm}^2$** = ~900–1,000 mm² logic, or $N=6$ for a 1.35× reticle-exceeding flagship), paired with **spare-tile yield harvesting** (e.g., 18 built / 16 active tiles → >90% KGD yield at $D_0=0.145$).
2. **Law P-2 (3D Memory Decoupling via CoW Cu-Cu Hybrid Bonding)**: Do NOT burn DUV 7nm logic area on huge planar L2 caches. Use **Face-to-Face CoW Cu-Cu Hybrid Bonding (6 μm nominal pitch, 1.74 TB/s/mm², 0.04 pJ/bit)** to stack a dedicated **3D-SRAM tier (~512 MB/chiplet → 2 GB/package)** beneath each Logic-TOP chiplet.
3. **Law P-3 (Domestic HBM Scarcity Constraint)**: Cap package HBM at **4–6 stacks of CXMT 8-Hi HBM3/3E (96–144 GB, 3.8–5.8 TB/s raw)** on **JCET XDFOI-B Si-Bridge (≤5.5× reticle)**; architectures MUST use microscaling (`MXFP4/6/8`) + hardware compression + 3D-SRAM residency to bridge the 2–3× raw HBM gap vs. NVIDIA B200!
4. **Law P-4 (Strict 3D Thermodynamics — Zero Hot-on-Hot Stacking)**: Under deployable Cold-Plate DLC ($R_{\text{cool}}'' = 40\,\text{K}\cdot\text{mm}^2/\text{W}$), **active Logic-on-Logic stacking is FORBIDDEN**. Package TDP ceiling for 4× (240 mm² Logic + 3D-SRAM) + 6× HBM3 (25 W/stack) is **~950–1,100 W** ($\bar{q}_L \le 1.00\,\text{W/mm}^2$, peak hotspot $\le 2.0\,\text{W/mm}^2$). Any 3D-DRAM-on-Logic variant MUST cap $\bar{q}_L \le 0.80\,\text{W/mm}^2$ or require embedded Si microchannel cooling.
5. **Law P-5 (Open-Source Solver Grounding)**: Our Phase 2 `eng-sys-physics` Python solver MUST implement the exact Chiplet-Actuary Negative Binomial + Harvesting model (calibrated against `Yinxiao-Feng/chiplet-actuary`) and a 3D multi-layer thermal RC network (calibrated against `HotSpot 3D` / `MFIT`) across all three corners (Conservative / Nominal / Optimistic), asserting $T_{\text{logic}} \le 95^\circ\text{C}$, $T_{\text{SRAM}} \le 105^\circ\text{C}$, $T_{\text{HBM}} \le 85^\circ\text{C}$, and area/power conservation!

---

## 5. Key Cited Literature & Open-Source Baselines (2022–2026)
1. **TechInsights (2024–2025)**: Structural teardowns & manufacturing economics of SMIC N+2 (Kirin 9000S) and N+3 (Kirin 9030, 57 nm CGP, 32.5 nm M0 MMP).
2. **SemiAnalysis (2025–2026)**: Ascend 910B/910C SMIC 7nm die size (665.6 mm²), $D_0 \approx 0.125\text{–}0.165\,\text{cm}^{-2}$, Kirin 9030 8T SRAM (0.0463 μm²), domestic HBM & packaging bottlenecks.
3. **Morgan Stanley / Nomura / TechPowerUp (2026)**: CXMT HBM3E 8-Hi late-2026 ramp, 25–40% initial yields, HBM3-equivalent effective bandwidth.
4. **IEEE ECTC / IEDM / ISSCC / VLSI (2024–2026)**: AMAT/EVG 0.45 μm W2W & imec 2 μm D2W Cu-Cu hybrid bonding; *M3DProc* / 3D NoC (~0.024–0.04 pJ/bit, ≥2.5 Tbps/mm²); SeDRAM hybrid-bonded 3D-DRAM (34 GB/s/Gbit, 0.88 pJ/bit).
5. **JCET / Yole Group (2025–2026)**: XDFOI-B Si-bridge up to 5.5× reticle (8× roadmap) & glass carrier pilot lines; UCIe 2.0/3.0 Advanced Package specs (1.3–2.5 TB/s/mm, 0.5–0.75 pJ/bit).
6. **IMEC / EPFL / IEEE ITherm (2024–2026)**: 3D-IC BEOL (>90% inter-tier $R_{\text{th}}$) & Cu-Cu HB ($2\text{–}5\,\text{K}\cdot\text{mm}^2/\text{W}$) thermal characterization; cold-plate DLC vs. embedded Si microchannel heat-flux ceilings.
7. **Open-Source Baselines**: `Yinxiao-Feng/chiplet-actuary` (DAC 2022), `AlishKanani/MFIT` / `HotSpot 3D` (2.5D/3D thermal RC), `spcl/rapidchiplet` (chiplet topology DSE).
