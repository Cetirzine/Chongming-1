// ============================================================================
// Chongming-1 (CM1-DUV) — Pillar P1: Shift-2 Monotonic Spare-Plane Remapper
// Charter v0.1.0 | 1.5 GHz (667 ps) ASAP7 7nm pipelined
// Maps N=16 logical tiles <-> N+S=18 physical tiles (S=2 spares) with
// localized 3:1 shift-MUX and uniform 1-cycle output retiming (0 latency skew).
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

  // Status & diagnostic mapping outputs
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
  // 1. Exact defect popcount & saturated prefix defect counts c(j) in {0,1,2}
  //    For sum(d) <= 2:
  //      pi(i) = min { j | sum_{u=0..j} (1 - d_u) == i + 1 }
  //      shift(i) = pi(i) - i = (c(i)==0) ? 0 : (c(i+1)==1) ? 1 : 2
  // --------------------------------------------------------------------------
  logic [4:0] defect_count;
  logic [SHIFT_N_PHYS-1:0][1:0] pref_def_sat;

  always_comb begin
    logic [4:0] acc;
    acc = 5'd0;
    for (int j = 0; j < SHIFT_N_PHYS; j++) begin
      acc = acc + {4'd0, defect_mask[j]};
      if (acc >= 5'd2) begin
        pref_def_sat[j] = 2'd2;
      end else begin
        pref_def_sat[j] = acc[1:0];
      end
    end
    defect_count = acc;
    repair_ok    = (defect_count <= 5'(SHIFT_S_SPARE));
  end

  // Forward shift selection sigma(i) in {0, 1, 2} and physical index pi(i)
  always_comb begin
    for (int i = 0; i < SHIFT_N_LOGICAL; i++) begin
      if (pref_def_sat[i] == 2'd0) begin
        shift_sel[i] = 2'd0;
      end else if (pref_def_sat[i + 1] == 2'd1) begin
        shift_sel[i] = 2'd1;
      end else begin
        shift_sel[i] = 2'd2;
      end
      map_phys_idx[i] = 5'(i) + {3'd0, shift_sel[i]};
    end
  end

  // --------------------------------------------------------------------------
  // 2. Ingress (Logical -> Physical): localized 3:1 shift-MUX per physical port
  //    Healthy physical port j receives logical port i = j - c(j) if 0 <= i < N.
  // --------------------------------------------------------------------------
  logic [SHIFT_N_PHYS-1:0]        phys_next_valid;
  logic [SHIFT_N_PHYS-1:0][W-1:0] phys_next_data;

  always_comb begin
    for (int j = 0; j < SHIFT_N_PHYS; j++) begin
      phys_next_valid[j] = 1'b0;
      phys_next_data[j]  = '0;

      if (repair_ok && !defect_mask[j]) begin
        unique case (pref_def_sat[j])
          2'd0: begin
            if (j < SHIFT_N_LOGICAL) begin
              phys_next_valid[j] = log_in_valid[j];
              phys_next_data[j]  = log_in_data[j];
            end
          end
          2'd1: begin
            if ((j >= 1) && ((j - 1) < SHIFT_N_LOGICAL)) begin
              phys_next_valid[j] = log_in_valid[j - 1];
              phys_next_data[j]  = log_in_data[j - 1];
            end
          end
          default: begin  // 2'd2
            if ((j >= 2) && ((j - 2) < SHIFT_N_LOGICAL)) begin
              phys_next_valid[j] = log_in_valid[j - 2];
              phys_next_data[j]  = log_in_data[j - 2];
            end
          end
        endcase
      end
    end
  end

  // --------------------------------------------------------------------------
  // 3. Egress (Physical -> Logical): localized 3:1 shift-MUX per logical port
  //    Logical port i selects from {phys[i], phys[i+1], phys[i+2]} via shift_sel[i].
  // --------------------------------------------------------------------------
  logic [SHIFT_N_LOGICAL-1:0]        log_next_valid;
  logic [SHIFT_N_LOGICAL-1:0][W-1:0] log_next_data;

  always_comb begin
    for (int i = 0; i < SHIFT_N_LOGICAL; i++) begin
      if (!repair_ok) begin
        log_next_valid[i] = 1'b0;
        log_next_data[i]  = '0;
      end else begin
        unique case (shift_sel[i])
          2'd0: begin
            log_next_valid[i] = phys_in_valid[i];
            log_next_data[i]  = phys_in_data[i];
          end
          2'd1: begin
            log_next_valid[i] = phys_in_valid[i + 1];
            log_next_data[i]  = phys_in_data[i + 1];
          end
          default: begin  // 2'd2
            log_next_valid[i] = phys_in_valid[i + 2];
            log_next_data[i]  = phys_in_data[i + 2];
          end
        endcase
      end
    end
  end

  // --------------------------------------------------------------------------
  // 4. Uniform single-cycle output pipeline register (strictly 0 latency skew)
  // --------------------------------------------------------------------------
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
