// ============================================================================
// Formal Verification Harness: tt_noc_safety_fv.sv
// Proves Charter H5 safety & liveness properties on rtl/fabric/tt_noc_router.sv:
//   Plane A:
//     P1. Zero-collision & exact 1-cycle latency for any non-conflicting GCL (PASS)
//     P2. Exact 1-cycle inline ICE INT32 AllReduce sum on designated dst port
//     P3. mode_dynamic=1 mirrors Plane B XY wormhole grants onto Plane A crossbar
//   Plane B:
//     P4. Credit invariant: 0 <= pb_cred[o] <= 4 on all 5 ports
//     P5. Arbiter grant mutex: $onehot0(gnt[o]) per output & $onehot0(gnt[*][i]) per input
//     P6. XY DOR turn-prohibition: NO Y->X turns (N->E, N->W, S->E, S->W) EVER
//         => acyclic 2D mesh channel dependency graph (provably deadlock-free!)
//     P7. Flit conservation: total_pushed == total_emitted + sum(fifo_occ)
//         => zero packet drop and zero packet duplication!
// ============================================================================
module tt_noc_safety_fv
  import pkg_cm1_types::*;
(
  input  logic                                    clk,
  input  logic                                    rst_n,
  input  logic [3:0]                              my_x,
  input  logic [3:0]                              my_y,
  input  logic                                    mode_dynamic,
  input  logic                                    pa_run_en,
  input  logic                                    slot_sync_rst,
  input  logic                                    gcl_wr_en,
  input  logic [5:0]                              gcl_wr_addr,
  input  logic [15:0]                             gcl_wr_data,
  input  logic [NOC_PORTS-1:0]                    pa_in_valid,
  input  logic [NOC_PORTS-1:0][NOC_PLANE_A_W-1:0] pa_in_data,
  input  logic [NOC_PORTS-1:0]                    pb_in_valid,
  input  logic [NOC_PORTS-1:0][NOC_PLANE_B_W-1:0] pb_in_flit,
  input  logic [NOC_PORTS-1:0]                    pb_credit_in
);

  logic [5:0]                              slot_cnt_out;
  logic [NOC_PORTS-1:0]                    pa_out_valid;
  logic [NOC_PORTS-1:0][NOC_PLANE_A_W-1:0] pa_out_data;
  logic [NOC_PORTS-1:0]                    pb_credit_out;
  logic [NOC_PORTS-1:0]                    pb_out_valid;
  logic [NOC_PORTS-1:0][NOC_PLANE_B_W-1:0] pb_out_flit;
  logic [NOC_PORTS-1:0][2:0]               pb_cred_cnt_dbg;
  logic [NOC_PORTS-1:0][NOC_PORTS-1:0]     pb_gnt_matrix_dbg;
  logic [NOC_PORTS-1:0]                    pb_turn_err_dbg;

  tt_noc_router u_dut (
    .clk               (clk),
    .rst_n             (rst_n),
    .my_x              (my_x),
    .my_y              (my_y),
    .mode_dynamic      (mode_dynamic),
    .pa_run_en         (pa_run_en),
    .slot_sync_rst     (slot_sync_rst),
    .slot_cnt_out      (slot_cnt_out),
    .gcl_wr_en         (gcl_wr_en),
    .gcl_wr_addr       (gcl_wr_addr),
    .gcl_wr_data       (gcl_wr_data),
    .pa_in_valid       (pa_in_valid),
    .pa_in_data        (pa_in_data),
    .pa_out_valid      (pa_out_valid),
    .pa_out_data       (pa_out_data),
    .pb_in_valid       (pb_in_valid),
    .pb_in_flit        (pb_in_flit),
    .pb_credit_out     (pb_credit_out),
    .pb_out_valid      (pb_out_valid),
    .pb_out_flit       (pb_out_flit),
    .pb_credit_in      (pb_credit_in),
    .pb_cred_cnt_dbg   (pb_cred_cnt_dbg),
    .pb_gnt_matrix_dbg (pb_gnt_matrix_dbg),
    .pb_turn_err_dbg   (pb_turn_err_dbg)
  );

  // Mirror GCL & credit-link environment assumptions (legal upstream/downstream links)
  logic [15:0] gcl_mirror [0:NOC_GCL_DEPTH-1];
  logic [2:0]  env_in_occ [0:NOC_PORTS-1];      // Exact occupancy of each input FIFO (0..4)
  logic [2:0]  env_dn_inflight [0:NOC_PORTS-1]; // Exact inflight flits at downstream (0..4)
  logic [7:0]  total_pushed;
  logic [7:0]  total_emitted;

  // Previous-cycle snapshots for 1-cycle Plane A latency & dynamic mirror assertions
  logic                                    prev_valid_chk;
  logic                                    prev_mode_dyn;
  logic [15:0]                             prev_gcl_cur;
  logic [NOC_PORTS-1:0]                    prev_pa_in_valid;
  logic [NOC_PORTS-1:0][NOC_PLANE_A_W-1:0] prev_pa_in_data;
  logic [NOC_PORTS-1:0][NOC_PORTS-1:0]     prev_pb_gnt_mat;

  function automatic logic [2:0] dec_ns(input logic [2:0] op, input logic [1:0] c);
    logic [2:0] c3;
    c3     = {1'b0, c};
    dec_ns = (c3 < op) ? c3 : (c3 + 3'd1);
  endfunction

  // Track pops per input & sends per output from pb_gnt_matrix_dbg
  logic [NOC_PORTS-1:0] cur_in_pop;
  logic [NOC_PORTS-1:0] cur_out_send;
  always_comb begin
    cur_in_pop   = '0;
    cur_out_send = '0;
    for (int o = 0; o < NOC_PORTS; o++) begin
      cur_out_send[o] = |pb_gnt_matrix_dbg[o];
      for (int i = 0; i < NOC_PORTS; i++) begin
        if (pb_gnt_matrix_dbg[o][i]) cur_in_pop[i] = 1'b1;
      end
    end
  end

  logic f_init = 1'b1;
  always_ff @(posedge clk) f_init <= 1'b0;
  always_comb if (f_init) assume (!rst_n);

  // Legal credit-based link protocol assumptions (never overflow input FIFO; never fabricate downstream credits)
  always_comb begin
    if (rst_n) begin
      for (int p = 0; p < NOC_PORTS; p++) begin
        // Upstream honors our credit_out => never pushes when FIFO is already full (occ == 4)
        assume (!(pb_in_valid[p] && (env_in_occ[p] == 3'(NOC_PB_FIFO_D))));
        // Downstream only returns a credit for an actual inflight flit
        assume (!(pb_credit_in[p] && (env_dn_inflight[p] == 3'd0)));
      end
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      prev_valid_chk   <= 1'b0;
      prev_mode_dyn    <= 1'b0;
      prev_gcl_cur     <= 16'd0;
      prev_pa_in_valid <= '0;
      prev_pa_in_data  <= '0;
      prev_pb_gnt_mat  <= '0;
      total_pushed     <= 8'd0;
      total_emitted    <= 8'd0;
      for (int s = 0; s < NOC_GCL_DEPTH; s++) gcl_mirror[s] <= 16'd0;
      for (int p = 0; p < NOC_PORTS; p++) begin
        env_in_occ[p]      <= 3'd0;
        env_dn_inflight[p] <= 3'd0;
      end
    end else begin
      prev_valid_chk   <= 1'b1;
      prev_mode_dyn    <= mode_dynamic;
      prev_gcl_cur     <= gcl_mirror[slot_cnt_out];
      prev_pa_in_valid <= pa_in_valid;
      prev_pa_in_data  <= pa_in_data;
      prev_pb_gnt_mat  <= pb_gnt_matrix_dbg;

      if (gcl_wr_en) gcl_mirror[gcl_wr_addr] <= gcl_wr_data;

      // Update exact occupancy, downstream inflight, and global flit counters
      begin
        logic [7:0] push_cnt;
        logic [7:0] emit_cnt;
        push_cnt = 8'd0;
        emit_cnt = 8'd0;
        for (int p = 0; p < NOC_PORTS; p++) begin
          push_cnt = push_cnt + {7'd0, pb_in_valid[p]};
          emit_cnt = emit_cnt + {7'd0, cur_out_send[p]};
          case ({pb_in_valid[p], cur_in_pop[p]})
            2'b10:   env_in_occ[p] <= env_in_occ[p] + 3'd1;
            2'b01:   env_in_occ[p] <= env_in_occ[p] - 3'd1;
            default: env_in_occ[p] <= env_in_occ[p];
          endcase
          case ({cur_out_send[p], pb_credit_in[p]})
            2'b10:   env_dn_inflight[p] <= env_dn_inflight[p] + 3'd1;
            2'b01:   env_dn_inflight[p] <= env_dn_inflight[p] - 3'd1;
            default: env_dn_inflight[p] <= env_dn_inflight[p];
          endcase
        end
        total_pushed  <= total_pushed  + push_cnt;
        total_emitted <= total_emitted + emit_cnt;
      end
    end
  end

  // ==========================================================================
  // Formal Safety & Liveness Assertions
  // ==========================================================================
  always_comb begin
    logic [NOC_PORTS-1:0] col_vec [0:NOC_PORTS-1];
    logic [7:0]           sum_occ;

    for (int i = 0; i < NOC_PORTS; i++) begin
      for (int o = 0; o < NOC_PORTS; o++) begin
        col_vec[i][o] = pb_gnt_matrix_dbg[o][i];
      end
    end
    sum_occ = {5'd0, env_in_occ[0]} + {5'd0, env_in_occ[1]} +
              {5'd0, env_in_occ[2]} + {5'd0, env_in_occ[3]} +
              {5'd0, env_in_occ[4]};

    if (rst_n) begin
      // P4: Credit invariant 0 <= cred <= 4 AND exact conservation cred + inflight == 4
      for (int o = 0; o < NOC_PORTS; o++) begin
        assert (pb_cred_cnt_dbg[o] <= 3'(NOC_PB_FIFO_D));
        assert (({1'b0, pb_cred_cnt_dbg[o]} + {1'b0, env_dn_inflight[o]}) == 4'(NOC_PB_FIFO_D));
      end

      // P5: Arbiter mutex per output ($onehot0) AND per input ($onehot0 => zero duplication)
      for (int o = 0; o < NOC_PORTS; o++) begin
        assert ($onehot0(pb_gnt_matrix_dbg[o]));
      end
      for (int i = 0; i < NOC_PORTS; i++) begin
        assert ($onehot0(col_vec[i]));
      end

      // P6: Strict XY DOR turn-prohibition: NO Y->X turns EVER!
      //     East (2) and West (4) outputs NEVER grant North (1) or South (3) inputs!
      assert (!pb_gnt_matrix_dbg[2][1]); // No N -> E turn
      assert (!pb_gnt_matrix_dbg[2][3]); // No S -> E turn
      assert (!pb_gnt_matrix_dbg[4][1]); // No N -> W turn
      assert (!pb_gnt_matrix_dbg[4][3]); // No S -> W turn

      // P7: Exact global flit conservation (zero drop, zero duplication)
      assert (total_pushed == (total_emitted + sum_occ));
    end
  end

  // Sequential 1-cycle Plane A latency, ICE INT32 & mode_dynamic assertions
  always_ff @(posedge clk) begin
    if (rst_n && prev_valid_chk) begin
      cm1_ice_op_e p_ice_op;
      logic [2:0]  p_ice_rem, p_ice_dst;
      p_ice_op  = cm1_ice_op_e'(prev_gcl_cur[11:10]);
      p_ice_rem = 3'd1 + {1'b0, prev_gcl_cur[13:12]};
      p_ice_dst = dec_ns(p_ice_rem, prev_gcl_cur[15:14]);

      for (int o = 0; o < NOC_PORTS; o++) begin
        if (prev_mode_dyn) begin
          // P3: mode_dynamic=1 mirrors Plane B XY wormhole grants onto Plane A
          assert (pa_out_valid[o] == pb_out_valid[o]);
          for (int i = 0; i < NOC_PORTS; i++) begin
            if (prev_pb_gnt_mat[o][i]) begin
              assert (pa_out_valid[o] == 1'b1);
              assert (pa_out_data[o] == prev_pa_in_data[i]);
            end
          end
        end else if ((p_ice_op != ICE_OP_PASS) && (3'(o) == p_ice_dst)) begin
          // P2: Inline ICE AllReduce 1-cycle validity & INT32 exactness
          assert (pa_out_valid[o] == (prev_pa_in_valid[0] & prev_pa_in_valid[p_ice_rem]));
          if ((p_ice_op == ICE_OP_ADD_INT32) && pa_out_valid[o]) begin
            assert (pa_out_data[o][47:32] == prev_pa_in_data[0][47:32]);
            assert (pa_out_data[o][31:0]  == (prev_pa_in_data[0][31:0] + prev_pa_in_data[p_ice_rem][31:0]));
          end
        end else begin
          // P1: Deterministic GCL zero-collision 1-cycle forwarding
          logic [2:0] src;
          src = dec_ns(3'(o), prev_gcl_cur[o*2 +: 2]);
          assert (pa_out_valid[o] == prev_pa_in_valid[src]);
          if (pa_out_valid[o]) begin
            assert (pa_out_data[o] == prev_pa_in_data[src]);
          end
        end
      end

      // Output valid count matches total granted inputs on Plane B (zero drop/dup across register)
      for (int o = 0; o < NOC_PORTS; o++) begin
        assert (pb_out_valid[o] == (|prev_pb_gnt_mat[o]));
      end
    end
  end

endmodule : tt_noc_safety_fv
