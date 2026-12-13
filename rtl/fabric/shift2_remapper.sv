// ============================================================================
// Chongming-1 (CM1-DUV) — Pillar P1: Shift-2 Monotonic Spare-Plane Remapper
// Charter v0.1.0 | Wave 2C timing-closed: static eFuse config is REGISTERED so the
// prefix-count / popcount never sits on the active data path.
//
// Maps N=16 logical tiles <-> N+S=18 physical tiles (S=2 spares) with a localized
// one-hot AO222 3:1 shift-MUX and a uniform single-cycle output register
// (0 latency skew across every healthy tile and every legal defect pattern).
//
// Timing contract:
//   * defect_mask is a quasi-static post-BIST eFuse vector. It is captured into the
//     config registers on every clock edge:  cfg_q(e) = f(defect_mask(e)).
//   * Status outputs (repair_ok / shift_sel / map_phys_idx) are the registered
//     config, i.e. 1 cycle after defect_mask.
//   * The data path of edge e uses cfg_q(e-1) (= f(defect_mask(e-1))), so data
//     latency stays exactly 1 cycle and defect_mask need only be stable for 1 cycle
//     BEFORE the data it protects.
//   * Reset parks the config in the SAFE state (repair_ok=0, every port disabled):
//     no data is ever forwarded onto a physical tile before its defect status was
//     captured.
// ============================================================================
module shift2_remapper
  import pkg_cm1_types::*;
#(
  parameter int W = 64  // Canonical 64-bit interface (scales cleanly to 256-bit)
) (
  input  logic                                    clk,
  input  logic                                    rst_n,

  // Post-BIST eFuse defect bitmap: 1 = defective physical tile, 0 = healthy
  input  logic [SHIFT_N_PHYS-1:0]                 defect_mask,

  // Registered status & diagnostic mapping outputs (1 cycle after defect_mask)
  output logic                                    repair_ok,
  output logic [SHIFT_N_LOGICAL-1:0][1:0]         shift_sel,
  output logic [SHIFT_N_LOGICAL-1:0][4:0]         map_phys_idx,

  // Ingress datapath: Logical (16) -> Physical (18), 1-cycle uniform latency
  input  logic [SHIFT_N_LOGICAL-1:0]              log_in_valid,
  input  logic [SHIFT_N_LOGICAL-1:0][W-1:0]       log_in_data,
  output logic [SHIFT_N_PHYS-1:0]                 phys_out_valid,
  output logic [SHIFT_N_PHYS-1:0][W-1:0]          phys_out_data,

  // Egress datapath: Physical (18) -> Logical (16), 1-cycle uniform latency
  input  logic [SHIFT_N_PHYS-1:0]                 phys_in_valid,
  input  logic [SHIFT_N_PHYS-1:0][W-1:0]          phys_in_data,
  output logic [SHIFT_N_LOGICAL-1:0]              log_out_valid,
  output logic [SHIFT_N_LOGICAL-1:0][W-1:0]       log_out_data
);

  // --------------------------------------------------------------------------
  // 1. Log-depth saturating prefix defect count (Kogge-Stone over (ge1, ge2))
  //      pref(j) = min(2, sum_{u<=j} d_u)  encoded as {ge2, ge1}
  //    Associative combine of segments a (low) and b (high):
  //      ge1 = a1 | b1 ;  ge2 = a2 | b2 | (a1 & b1)
  // --------------------------------------------------------------------------
  localparam int NP = SHIFT_N_PHYS;

  logic [NP-1:0] pf_ge1 [0:5];
  logic [NP-1:0] pf_ge2 [0:5];
  logic [NP-1:0] c_ge1, c_ge2;

  always_comb begin
    pf_ge1[0] = defect_mask;
    pf_ge2[0] = '0;
    for (int s = 0; s < 5; s++) begin
      for (int j = 0; j < NP; j++) begin
        if (j >= (1 << s)) begin
          pf_ge1[s+1][j] = pf_ge1[s][j] | pf_ge1[s][j - (1 << s)];
          pf_ge2[s+1][j] = pf_ge2[s][j] | pf_ge2[s][j - (1 << s)] |
                           (pf_ge1[s][j] & pf_ge1[s][j - (1 << s)]);
        end else begin
          pf_ge1[s+1][j] = pf_ge1[s][j];
          pf_ge2[s+1][j] = pf_ge2[s][j];
        end
      end
    end
    c_ge1 = pf_ge1[5];
    c_ge2 = pf_ge2[5];
  end

  // Total defect count >= 3  <=>  ge2 of prefix(NP-2) combined with defects above...
  // Use a log-depth (g1,g2,g3) tree over the 18 defect bits.
  logic [NP-1:0] t1 [0:5];
  logic [NP-1:0] t2 [0:5];
  logic [NP-1:0] t3 [0:5];
  logic          total_ge3;

  always_comb begin
    t1[0] = defect_mask;
    t2[0] = '0;
    t3[0] = '0;
    for (int s = 0; s < 5; s++) begin
      for (int j = 0; j < NP; j++) begin
        if (j >= (1 << s)) begin
          t1[s+1][j] = t1[s][j] | t1[s][j - (1 << s)];
          t2[s+1][j] = t2[s][j] | t2[s][j - (1 << s)] | (t1[s][j] & t1[s][j - (1 << s)]);
          t3[s+1][j] = t3[s][j] | t3[s][j - (1 << s)] |
                       (t2[s][j] & t1[s][j - (1 << s)]) | (t1[s][j] & t2[s][j - (1 << s)]);
        end else begin
          t1[s+1][j] = t1[s][j];
          t2[s+1][j] = t2[s][j];
          t3[s+1][j] = t3[s][j];
        end
      end
    end
    total_ge3 = t3[5][NP-1];
  end

  // --------------------------------------------------------------------------
  // 2. Config next-state (combinational from defect_mask) -> registered config
  // --------------------------------------------------------------------------
  logic                           n_rok;
  logic [SHIFT_N_LOGICAL-1:0][1:0] n_shift_sel;
  logic [NP-1:0][2:0]             n_ing_en;   // one-hot {sel2, sel1, sel0} per physical port
  logic [SHIFT_N_LOGICAL-1:0][2:0] n_egr_en;  // one-hot {sel2, sel1, sel0} per logical port

  always_comb begin
    logic [1:0] pref_j  [0:NP-1];
    for (int j = 0; j < NP; j++) begin
      pref_j[j] = {c_ge2[j], c_ge1[j] & ~c_ge2[j]};  // saturated count in {0,1,2}
    end

    n_rok = !total_ge3;

    for (int i = 0; i < SHIFT_N_LOGICAL; i++) begin
      if (pref_j[i] == 2'd0)       n_shift_sel[i] = 2'd0;
      else if (pref_j[i+1] == 2'd1) n_shift_sel[i] = 2'd1;
      else                          n_shift_sel[i] = 2'd2;
      n_egr_en[i][0] = n_rok && (n_shift_sel[i] == 2'd0);
      n_egr_en[i][1] = n_rok && (n_shift_sel[i] == 2'd1);
      n_egr_en[i][2] = n_rok && (n_shift_sel[i] == 2'd2);
    end

    // Healthy physical port j receives logical port j - pref(j)
    for (int j = 0; j < NP; j++) begin
      n_ing_en[j][0] = n_rok && !defect_mask[j] && (pref_j[j] == 2'd0) && (j < SHIFT_N_LOGICAL);
      n_ing_en[j][1] = n_rok && !defect_mask[j] && (pref_j[j] == 2'd1) &&
                       (j >= 1) && ((j - 1) < SHIFT_N_LOGICAL);
      n_ing_en[j][2] = n_rok && !defect_mask[j] && (pref_j[j] == 2'd2) &&
                       (j >= 2) && ((j - 2) < SHIFT_N_LOGICAL);
    end
  end

  logic                            rok_q;
  logic [SHIFT_N_LOGICAL-1:0][1:0] shift_sel_q;
  logic [NP-1:0][2:0]              ing_en_q;
  logic [SHIFT_N_LOGICAL-1:0][2:0] egr_en_q;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      rok_q       <= 1'b0;   // SAFE state: nothing forwarded until config captured
      shift_sel_q <= '0;
      ing_en_q    <= '0;
      egr_en_q    <= '0;
    end else begin
      rok_q       <= n_rok;
      shift_sel_q <= n_shift_sel;
      ing_en_q    <= n_ing_en;
      egr_en_q    <= n_egr_en;
    end
  end

  assign repair_ok = rok_q;
  assign shift_sel = shift_sel_q;
  always_comb begin
    for (int i = 0; i < SHIFT_N_LOGICAL; i++) begin
      map_phys_idx[i] = 5'(i) + {3'd0, shift_sel_q[i]};
    end
  end

  // --------------------------------------------------------------------------
  // 3. Ingress / Egress one-hot AND-OR 3:1 shift-MUX + uniform output register
  // --------------------------------------------------------------------------
  logic [NP-1:0]                  phys_next_valid;
  logic [NP-1:0][W-1:0]           phys_next_data;
  logic [SHIFT_N_LOGICAL-1:0]        log_next_valid;
  logic [SHIFT_N_LOGICAL-1:0][W-1:0] log_next_data;

  always_comb begin
    for (int j = 0; j < NP; j++) begin
      logic [W-1:0] d0, d1, d2;
      logic         v0, v1, v2;
      d0 = '0; d1 = '0; d2 = '0;
      v0 = 1'b0; v1 = 1'b0; v2 = 1'b0;
      if (j < SHIFT_N_LOGICAL) begin
        d0 = log_in_data[j];
        v0 = log_in_valid[j];
      end
      if ((j >= 1) && ((j - 1) < SHIFT_N_LOGICAL)) begin
        d1 = log_in_data[j - 1];
        v1 = log_in_valid[j - 1];
      end
      if ((j >= 2) && ((j - 2) < SHIFT_N_LOGICAL)) begin
        d2 = log_in_data[j - 2];
        v2 = log_in_valid[j - 2];
      end
      phys_next_data[j]  = ({W{ing_en_q[j][0]}} & d0) | ({W{ing_en_q[j][1]}} & d1) |
                           ({W{ing_en_q[j][2]}} & d2);
      phys_next_valid[j] = (ing_en_q[j][0] & v0) | (ing_en_q[j][1] & v1) | (ing_en_q[j][2] & v2);
    end

    for (int i = 0; i < SHIFT_N_LOGICAL; i++) begin
      log_next_data[i]  = ({W{egr_en_q[i][0]}} & phys_in_data[i]) |
                          ({W{egr_en_q[i][1]}} & phys_in_data[i + 1]) |
                          ({W{egr_en_q[i][2]}} & phys_in_data[i + 2]);
      log_next_valid[i] = (egr_en_q[i][0] & phys_in_valid[i]) |
                          (egr_en_q[i][1] & phys_in_valid[i + 1]) |
                          (egr_en_q[i][2] & phys_in_valid[i + 2]);
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      phys_out_valid <= '0;
      phys_out_data  <= '0;
      log_out_valid  <= '0;
      log_out_data   <= '0;
    end else begin
      phys_out_valid <= phys_next_valid;
      phys_out_data  <= phys_next_data;
      log_out_valid  <= log_next_valid;
      log_out_data   <= log_next_data;
    end
  end

endmodule : shift2_remapper
