// ============================================================================
// Formal Verification Harness: shift2_bijection_fv.sv
// Proves for ALL 2^18 defect masks and ALL 64-bit payloads:
//   1. repair_ok == ($countones(defect_mask) <= 2)
//   2. Every logical port maps to a distinct healthy physical port (<18, !d[pi])
//   3. pi(i) is strictly increasing: pi(0) < pi(1) < ... < pi(15)
//   4. Bounded shift: shift_sel[i] <= 2 and pi(i) == i + shift_sel[i]
//   5. Defective physical ports never emit valid on ingress
//   6. Exact bijection: egress(ingress(x)) == x with uniform 1+1 cycle latency
// ============================================================================
module shift2_bijection_fv
  import pkg_cm1_types::*;
(
  input  logic                                    clk,
  input  logic                                    rst_n,
  input  logic [SHIFT_N_PHYS-1:0]                 defect_mask,
  input  logic [SHIFT_N_LOGICAL-1:0]              log_in_valid,
  input  logic [SHIFT_N_LOGICAL-1:0][63:0]        log_in_data
);

  logic                                    ing_repair_ok;
  logic [SHIFT_N_LOGICAL-1:0][1:0]         ing_shift_sel;
  logic [SHIFT_N_LOGICAL-1:0][4:0]         ing_map_phys;
  logic [SHIFT_N_PHYS-1:0]                 mid_phys_valid;
  logic [SHIFT_N_PHYS-1:0][63:0]           mid_phys_data;

  logic                                    egr_repair_ok;
  logic [SHIFT_N_LOGICAL-1:0][1:0]         egr_shift_sel;
  logic [SHIFT_N_LOGICAL-1:0][4:0]         egr_map_phys;
  logic [SHIFT_N_LOGICAL-1:0]              rt_log_valid;
  logic [SHIFT_N_LOGICAL-1:0][63:0]        rt_log_data;

  // Stage 1: Ingress (Logical -> Physical)
  shift2_remapper #(.W(64)) u_ingress (
    .clk            (clk),
    .rst_n          (rst_n),
    .defect_mask    (defect_mask),
    .repair_ok      (ing_repair_ok),
    .shift_sel      (ing_shift_sel),
    .map_phys_idx   (ing_map_phys),
    .log_in_valid   (log_in_valid),
    .log_in_data    (log_in_data),
    .phys_out_valid (mid_phys_valid),
    .phys_out_data  (mid_phys_data),
    .phys_in_valid  ('0),
    .phys_in_data   ('0),
    .log_out_valid  (),
    .log_out_data   ()
  );

  // Stage 2: Egress (Physical -> Logical), fed directly from Stage 1
  shift2_remapper #(.W(64)) u_egress (
    .clk            (clk),
    .rst_n          (rst_n),
    .defect_mask    (defect_mask),
    .repair_ok      (egr_repair_ok),
    .shift_sel      (egr_shift_sel),
    .map_phys_idx   (egr_map_phys),
    .log_in_valid   ('0),
    .log_in_data    ('0),
    .phys_out_valid (),
    .phys_out_data  (),
    .phys_in_valid  (mid_phys_valid),
    .phys_in_data   (mid_phys_data),
    .log_out_valid  (rt_log_valid),
    .log_out_data   (rt_log_data)
  );

  // Reference delay pipeline (2 cycles) & static eFuse defect_mask assumption
  logic [1:0]                       past_ok;
  logic [SHIFT_N_PHYS-1:0]          dmask_d1, dmask_d2;
  logic                             rok_d1, rok_d2;
  logic [SHIFT_N_LOGICAL-1:0]       lv_d1, lv_d2;
  logic [SHIFT_N_LOGICAL-1:0][63:0] ld_d1, ld_d2;

  logic f_init = 1'b1;
  always_ff @(posedge clk) f_init <= 1'b0;
  always_comb if (f_init) assume (!rst_n);

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      past_ok  <= 2'd0;
      dmask_d1 <= '0;
      dmask_d2 <= '0;
      rok_d1   <= 1'b0;
      rok_d2   <= 1'b0;
      lv_d1    <= '0;
      lv_d2    <= '0;
      ld_d1    <= '0;
      ld_d2    <= '0;
    end else begin
      past_ok  <= {past_ok[0], 1'b1};
      dmask_d1 <= defect_mask;
      dmask_d2 <= dmask_d1;
      rok_d1   <= ing_repair_ok;
      rok_d2   <= rok_d1;
      lv_d1    <= log_in_valid;
      lv_d2    <= lv_d1;
      ld_d1    <= log_in_data;
      ld_d2    <= ld_d1;
    end
  end

  // Combinational & sequential formal assertions
  always_comb begin
    // P1: Exact repair_ok predicate across all 2^18 defect masks
    assert (ing_repair_ok == ($countones(defect_mask) <= SHIFT_S_SPARE));
    assert (egr_repair_ok == ing_repair_ok);

    if (ing_repair_ok) begin
      for (int i = 0; i < SHIFT_N_LOGICAL; i++) begin
        // P2: Bounded shift in {0, 1, 2} and exact index arithmetic
        assert (ing_shift_sel[i] <= 2'd2);
        assert (ing_map_phys[i] == (5'(i) + {3'd0, ing_shift_sel[i]}));
        // P3: Maps strictly into valid range & onto healthy physical port
        assert (ing_map_phys[i] < 5'(SHIFT_N_PHYS));
        assert (defect_mask[ing_map_phys[i]] == 1'b0);
      end
      // P4: Strictly monotonically increasing => injective (all 16 targets distinct!)
      for (int i = 0; i < SHIFT_N_LOGICAL - 1; i++) begin
        assert (ing_map_phys[i] < ing_map_phys[i + 1]);
      end
    end
  end

  always_ff @(posedge clk) begin
    if (rst_n) begin
      // P5: Ingress NEVER drives valid onto any defective physical port
      if (past_ok[0]) begin
        for (int j = 0; j < SHIFT_N_PHYS; j++) begin
          if (dmask_d1[j]) begin
            assert (mid_phys_valid[j] == 1'b0);
          end
        end
      end

      // P6: Exact bijection egress(ingress(x)) == x when defect_mask stable & repair_ok
      if (past_ok[1] && rok_d2 && (dmask_d1 == dmask_d2) && (defect_mask == dmask_d2)) begin
        assert (rt_log_valid == lv_d2);
        for (int i = 0; i < SHIFT_N_LOGICAL; i++) begin
          if (lv_d2[i]) begin
            assert (rt_log_data[i] == ld_d2[i]);
          end
        end
      end
    end
  end

endmodule : shift2_bijection_fv
