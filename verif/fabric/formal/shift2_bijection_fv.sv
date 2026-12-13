// ============================================================================
// Formal Verification Harness: shift2_bijection_fv.sv  (Wave 2C registered-config RTL)
// Proves for ALL 2^18 defect masks and ALL 64-bit payloads:
//   1. repair_ok == ($countones(defect_mask) <= 2)   (registered, 1 cycle after mask)
//   2. Every logical port maps to a distinct healthy physical port (<18, !d[pi])
//   3. pi(i) is strictly increasing: pi(0) < pi(1) < ... < pi(15)
//   4. Bounded shift: shift_sel[i] <= 2 and pi(i) == i + shift_sel[i]
//   5. Defective physical ports never emit valid on ingress (safe-by-default reset too)
//   6. Exact bijection: egress(ingress(x)) == x with uniform 1+1 cycle latency
// Timing contract: status = f(mask one edge ago); datapath of an edge uses the
// config captured at the PREVIOUS edge.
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

  // History: value captured at each of the last 3 edges (d1 = most recent edge)
  logic [2:0]                       past_ok = 3'd0;   // [k]: last k+1 edges were all non-reset
  logic [SHIFT_N_PHYS-1:0]          dmask_d1, dmask_d2, dmask_d3;
  logic [SHIFT_N_LOGICAL-1:0]       lv_d1, lv_d2;
  logic [SHIFT_N_LOGICAL-1:0][63:0] ld_d1, ld_d2;

  logic f_init = 1'b1;
  always_ff @(posedge clk) f_init <= 1'b0;
  always_comb if (f_init) assume (!rst_n);

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      past_ok  <= 3'd0;
      dmask_d1 <= '0;
      dmask_d2 <= '0;
      dmask_d3 <= '0;
      lv_d1    <= '0;
      lv_d2    <= '0;
      ld_d1    <= '0;
      ld_d2    <= '0;
    end else begin
      past_ok  <= {past_ok[1:0], 1'b1};
      dmask_d1 <= defect_mask;
      dmask_d2 <= dmask_d1;
      dmask_d3 <= dmask_d2;
      lv_d1    <= log_in_valid;
      lv_d2    <= lv_d1;
      ld_d1    <= log_in_data;
      ld_d2    <= ld_d1;
    end
  end

  // Registered status = f(mask captured at the most recent non-reset edge)
  always_comb begin
    if (past_ok[0]) begin
      // P1: Exact repair_ok predicate across all 2^18 masks
      assert (ing_repair_ok == ($countones(dmask_d1) <= SHIFT_S_SPARE));
      assert (egr_repair_ok == ing_repair_ok);
      assert (ing_shift_sel == egr_shift_sel);
      assert (ing_map_phys  == egr_map_phys);

      if (ing_repair_ok) begin
        for (int i = 0; i < SHIFT_N_LOGICAL; i++) begin
          // P2: Bounded shift in {0, 1, 2} and exact index arithmetic
          assert (ing_shift_sel[i] <= 2'd2);
          assert (ing_map_phys[i] == (5'(i) + {3'd0, ing_shift_sel[i]}));
          // P3: Maps strictly into valid range & onto a healthy physical port
          assert (ing_map_phys[i] < 5'(SHIFT_N_PHYS));
          assert (dmask_d1[ing_map_phys[i]] == 1'b0);
        end
        // P4: Strictly monotonically increasing => injective (all 16 targets distinct!)
        for (int i = 0; i < SHIFT_N_LOGICAL - 1; i++) begin
          assert (ing_map_phys[i] < ing_map_phys[i + 1]);
        end
      end
    end
  end

  always_ff @(posedge clk) begin
    if (rst_n) begin
      // P5: Ingress NEVER drives valid onto any defective physical port, and drives
      //     nothing at all when the mask is unrepairable (uses the config of the
      //     PREVIOUS edge => defect_mask of two edges ago when viewed post-edge).
      if (past_ok[1]) begin
        for (int j = 0; j < SHIFT_N_PHYS; j++) begin
          if (dmask_d2[j]) begin
            assert (mid_phys_valid[j] == 1'b0);
          end
        end
        if ($countones(dmask_d2) > SHIFT_S_SPARE) begin
          assert (mid_phys_valid == '0);
        end
      end

      // P6: Exact bijection egress(ingress(x)) == x when the mask is stable & repairable
      if (past_ok[2] && ($countones(dmask_d2) <= SHIFT_S_SPARE) && (dmask_d2 == dmask_d3)) begin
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
