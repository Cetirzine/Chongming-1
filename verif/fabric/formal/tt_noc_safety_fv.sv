// ============================================================================
// Formal Verification Harness: tt_noc_safety_fv.sv  (Wave 2C timing-closed router)
// Proves Charter H5 safety properties on rtl/fabric/tt_noc_router.sv for ALL inputs
// (free GCL contents, free data, free flits, free mode_dynamic/credits within the legal
// credit-link protocol):
//   Plane A
//     A1. ICE_OP_PASS crossbar: zero-collision, exact 1-cycle latency, data gated by valid
//     A2. Inline ICE: fixed ICE_LAT=6 latency, valid/dst structure for ALL ops, and EXACT
//         INT32 sum + metadata pass-through (BF16/FP32 arithmetic is proven bit-exact to the
//         combinational reference separately: formal/cm1_fp_add_pipe_equiv.sby)
//     A3. mode_dynamic=1: Plane A mirrors the (registered) Plane B XY grants
//   Plane B
//     B1. Credit invariant 0 <= cred_p <= 4 and cred + in-flight == 4
//     B2. Arbiter grant mutex: $onehot0 per output AND per input
//     B3. XY DOR turn prohibition: no Y->X turn (N/S inputs never granted to E/W outputs)
//     B4. FIFO flit conservation + ORDER/DATA integrity (scoreboard): occupancy equals
//         pushes - grants, and every flit leaving on pb_out_flit equals the oldest
//         unsent flit pushed on the granted input  => zero drop, zero duplication
// All checks are evaluated against one-cycle-lagged mirrors updated from the registered
// grant matrix (pb_gnt_matrix_dbg), so the harness has no combinational dependence on the
// DUT's late arbitration signals.
// ============================================================================
module tt_noc_safety_fv
  import pkg_cm1_types::*;
#(
  parameter bit MODE_PLANE_A_ONLY = 1'b0,
  parameter bit MODE_PLANE_B_ONLY = 1'b0
) (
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
  input  logic [NOC_PORTS-1:0]                    pb_credit_in,
  input  logic [2:0]                              f_track_port
);

  localparam int ICE_LAT_FV = 6;

  logic [5:0]                              slot_cnt_out;
  logic [NOC_PORTS-1:0]                    pa_out_valid;
  logic [NOC_PORTS-1:0][NOC_PLANE_A_W-1:0] pa_out_data;
  logic [NOC_PORTS-1:0]                    pb_credit_out;
  logic [NOC_PORTS-1:0]                    pb_out_valid;
  logic [NOC_PORTS-1:0][NOC_PLANE_B_W-1:0] pb_out_flit;
  logic [NOC_PORTS-1:0][2:0]               pb_cred_cnt_dbg;
  logic [NOC_PORTS-1:0][2:0]               pb_occ_dbg;
  logic [NOC_PORTS-1:0][NOC_PORTS-1:0]     pb_gnt_matrix_dbg;   // registered grants [o][i]
  logic [NOC_PORTS-1:0]                    pb_turn_err_dbg;

  // Orthogonal plane port tying (zero approximation: Plane B never reads Plane A/mode_dynamic;
  // Plane A static/ICE never reads Plane B when mode_dynamic=0; compile-time tying lets Yosys
  // opt prune the orthogonal plane cleanly out of the SMT2 cone of influence).
  logic                                    dut_mode_dynamic;
  logic                                    dut_pa_run_en;
  logic                                    dut_gcl_wr_en;
  logic [NOC_PORTS-1:0]                    dut_pb_in_valid;
  logic [NOC_PORTS-1:0]                    dut_pb_credit_in;
  assign dut_mode_dynamic = MODE_PLANE_B_ONLY ? 1'b1 : (MODE_PLANE_A_ONLY ? 1'b0 : mode_dynamic);
  assign dut_pa_run_en    = MODE_PLANE_B_ONLY ? 1'b0 : pa_run_en;
  assign dut_gcl_wr_en    = MODE_PLANE_B_ONLY ? 1'b0 : gcl_wr_en;
  assign dut_pb_in_valid  = MODE_PLANE_A_ONLY ? '0   : pb_in_valid;
  assign dut_pb_credit_in = MODE_PLANE_A_ONLY ? '0   : pb_credit_in;

  tt_noc_router u_dut (
    .clk               (clk),
    .rst_n             (rst_n),
    .my_x              (my_x),
    .my_y              (my_y),
    .mode_dynamic      (dut_mode_dynamic),
    .pa_run_en         (dut_pa_run_en),
    .slot_sync_rst     (slot_sync_rst),
    .slot_cnt_out      (slot_cnt_out),
    .gcl_wr_en         (dut_gcl_wr_en),
    .gcl_wr_addr       (gcl_wr_addr),
    .gcl_wr_data       (gcl_wr_data),
    .pa_in_valid       (pa_in_valid),
    .pa_in_data        (pa_in_data),
    .pa_out_valid      (pa_out_valid),
    .pa_out_data       (pa_out_data),
    .pb_in_valid       (dut_pb_in_valid),
    .pb_in_flit        (pb_in_flit),
    .pb_credit_out     (pb_credit_out),
    .pb_out_valid      (pb_out_valid),
    .pb_out_flit       (pb_out_flit),
    .pb_credit_in      (dut_pb_credit_in),
    .pb_cred_cnt_dbg   (pb_cred_cnt_dbg),
    .pb_occ_dbg        (pb_occ_dbg),
    .pb_gnt_matrix_dbg (pb_gnt_matrix_dbg),
    .pb_turn_err_dbg   (pb_turn_err_dbg)
  );

  function automatic logic [2:0] dec_ns(input logic [2:0] op, input logic [1:0] c);
    logic [2:0] c3;
    c3     = {1'b0, c};
    dec_ns = (c3 < op) ? c3 : (c3 + 3'd1);
  endfunction

  // --------------------------------------------------------------------------
  // Reset bookkeeping
  // --------------------------------------------------------------------------
  logic f_init   = 1'b1;
  logic seen_rst = 1'b0;
  always_ff @(posedge clk) begin
    f_init <= 1'b0;
    if (!rst_n) seen_rst <= 1'b1;
  end
  always_comb if (f_init) assume (!rst_n);

  // Orthogonal plane isolation (zero approximation: Plane B never reads Plane A/mode_dynamic;
  // Plane A static/ICE never reads Plane B when mode_dynamic=0).
  always_comb begin
    if (MODE_PLANE_B_ONLY) begin
      assume (mode_dynamic == 1'b1);
      assume (!gcl_wr_en);
      assume (!pa_run_en);
    end
    if (MODE_PLANE_A_ONLY) begin
      assume (mode_dynamic == 1'b0);
      assume (pb_in_valid == '0);
      assume (pb_credit_in == '0);
    end
  end

  // --------------------------------------------------------------------------
  // Mirrors: GCL contents, captured pre-edge inputs, lagged queues / credits
  // --------------------------------------------------------------------------
  logic [15:0] gcl_mirror [0:NOC_GCL_DEPTH-1];

  // pre-edge captures (valid after the edge: the cycle that produced the current outputs)
  logic [15:0]                             cap_gcl_w;
  logic                                    cap_mode_dyn;
  logic [NOC_PORTS-1:0]                    cap_pa_v;
  logic [NOC_PORTS-1:0][NOC_PLANE_A_W-1:0] cap_pa_d;
  logic [NOC_PORTS-1:0][NOC_PORTS-1:0]     cap_gnt_prev;   // registered grants BEFORE this edge

  // ICE launch chain S0..S(ICE_LAT-1): value captured at the launch edge, shifts each edge
  logic [ICE_LAT_FV-1:0]        ice_l;
  logic [ICE_LAT_FV-1:0]        ice_vv;
  logic [1:0]                   ice_op   [0:ICE_LAT_FV-1];
  logic [NOC_PORTS-1:0]         ice_dst  [0:ICE_LAT_FV-1];
  logic [31:0]                  ice_a    [0:ICE_LAT_FV-1];
  logic [31:0]                  ice_b    [0:ICE_LAT_FV-1];
  logic [15:0]                  ice_meta [0:ICE_LAT_FV-1];
  // last stage as seen BEFORE the current edge (the entry merged into the current outputs)
  logic                         ice_l_last;
  logic                         ice_v_last;
  logic [1:0]                   ice_op_last;
  logic [NOC_PORTS-1:0]         ice_dst_last;
  logic [31:0]                  ice_a_last, ice_b_last;
  logic [15:0]                  ice_meta_last;

  // Plane B scoreboard: exact occupancy & inflight on ALL 5 ports + exact FIFO payload
  // order/data scoreboard on universally quantified constant port f_track_port (0..4)
  logic [2:0]                   f_track_port_q;
  always_ff @(posedge clk) begin
    if (f_init) f_track_port_q <= f_track_port;
  end
  always_comb begin
    assume (f_track_port < 3'(NOC_PORTS));
    if (!f_init) assume (f_track_port == f_track_port_q);
  end

  logic [NOC_PORTS-1:0]         sb_push_q;
  logic [NOC_PLANE_B_W-1:0]     sb_tp_pflit_q;
  logic [NOC_PLANE_B_W-1:0]     sb_tp_mq_lag [0:NOC_PB_FIFO_D-1];
  logic [2:0]                   sb_occ_lag  [0:NOC_PORTS-1];
  logic [2:0]                   sb_infl_lag [0:NOC_PORTS-1];
  logic [NOC_PORTS-1:0]         sb_cin_q;
  logic [7:0]                   sb_total_pushed;
  logic [7:0]                   sb_total_emitted;

  // current (after-edge) mirror state = lag + this edge's push / pop(grant) / credit
  logic [NOC_PLANE_B_W-1:0]     sb_tp_mq_now [0:NOC_PB_FIFO_D-1];
  logic [2:0]                   sb_occ_now  [0:NOC_PORTS-1];
  logic [2:0]                   sb_infl_now [0:NOC_PORTS-1];
  logic [NOC_PORTS-1:0]         pop_now, send_now;
  logic [7:0]                   sb_sum_occ_now;
  logic [7:0]                   sb_pushed_now;
  logic [7:0]                   sb_emitted_now;

  always_comb begin
    pop_now  = '0;
    send_now = '0;
    for (int o = 0; o < NOC_PORTS; o++) begin
      send_now[o] = |pb_gnt_matrix_dbg[o];
      for (int i = 0; i < NOC_PORTS; i++) begin
        if (pb_gnt_matrix_dbg[o][i]) pop_now[i] = 1'b1;
      end
    end
    sb_sum_occ_now = 8'd0;
    sb_pushed_now  = sb_total_pushed;
    sb_emitted_now = sb_total_emitted;
    for (int i = 0; i < NOC_PORTS; i++) begin
      logic [2:0] occ_t;
      occ_t = sb_occ_lag[i];
      if (pop_now[i])   occ_t = occ_t - 3'd1;
      if (sb_push_q[i]) occ_t = occ_t + 3'd1;
      sb_occ_now[i]  = occ_t;
      sb_sum_occ_now = sb_sum_occ_now + {5'd0, occ_t};
      sb_pushed_now  = sb_pushed_now  + {7'd0, sb_push_q[i]};
      sb_emitted_now = sb_emitted_now + {7'd0, send_now[i]};

      // in-flight flits at the downstream of output i: + sends - credits returned
      case ({send_now[i], sb_cin_q[i]})
        2'b10:   sb_infl_now[i] = sb_infl_lag[i] + 3'd1;
        2'b01:   sb_infl_now[i] = sb_infl_lag[i] - 3'd1;
        default: sb_infl_now[i] = sb_infl_lag[i];
      endcase
    end
    // Tracked-port ($anyconst 0..4) exact shift-register FIFO payload mirror
    begin
      logic [2:0] tp_occ;
      for (int k = 0; k < NOC_PB_FIFO_D; k++) sb_tp_mq_now[k] = sb_tp_mq_lag[k];
      tp_occ = sb_occ_lag[f_track_port];
      if (pop_now[f_track_port]) begin
        for (int k = 0; k < NOC_PB_FIFO_D - 1; k++) sb_tp_mq_now[k] = sb_tp_mq_lag[k + 1];
        tp_occ = tp_occ - 3'd1;
      end
      if (sb_push_q[f_track_port]) begin
        for (int k = 0; k < NOC_PB_FIFO_D; k++) begin
          if (tp_occ == 3'(k)) sb_tp_mq_now[k] = sb_tp_pflit_q;
        end
      end
    end
  end

  // Legal credit-link protocol assumptions (never overflow input FIFO; never fabricate credits)
  always_comb begin
    if (seen_rst && !MODE_PLANE_A_ONLY) begin
      for (int p = 0; p < NOC_PORTS; p++) begin
        assume (!(dut_pb_in_valid[p] && (sb_occ_now[p] == 3'(NOC_PB_FIFO_D))));
        assume (!(dut_pb_credit_in[p] && (sb_infl_now[p] == 3'd0)));
      end
    end
  end

  // GCL entry of the current slot as seen pre-edge (slot_cnt_out is the pre-edge value here)
  logic [15:0] gcl_pre;
  assign gcl_pre = gcl_mirror[slot_cnt_out];

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      for (int s = 0; s < NOC_GCL_DEPTH; s++) gcl_mirror[s] <= 16'd0;
      cap_gcl_w     <= 16'd0;
      cap_mode_dyn  <= 1'b0;
      cap_pa_v      <= '0;
      cap_pa_d      <= '0;
      cap_gnt_prev  <= '0;
      ice_l         <= '0;
      ice_vv        <= '0;
      ice_l_last    <= 1'b0;
      ice_v_last    <= 1'b0;
      ice_op_last   <= 2'd0;
      ice_dst_last  <= '0;
      ice_a_last    <= 32'd0;
      ice_b_last    <= 32'd0;
      ice_meta_last <= 16'd0;
      for (int k = 0; k < ICE_LAT_FV; k++) begin
        ice_op[k]   <= 2'd0;
        ice_dst[k]  <= '0;
        ice_a[k]    <= 32'd0;
        ice_b[k]    <= 32'd0;
        ice_meta[k] <= 16'd0;
      end
      sb_push_q        <= '0;
      sb_tp_pflit_q    <= '0;
      sb_cin_q         <= '0;
      sb_total_pushed  <= 8'd0;
      sb_total_emitted <= 8'd0;
      for (int k = 0; k < NOC_PB_FIFO_D; k++) sb_tp_mq_lag[k] <= '0;
      for (int i = 0; i < NOC_PORTS; i++) begin
        sb_occ_lag[i]  <= 3'd0;
        sb_infl_lag[i] <= 3'd0;
      end
    end else begin
      if (dut_gcl_wr_en) gcl_mirror[gcl_wr_addr] <= gcl_wr_data;

      cap_gcl_w    <= gcl_pre;
      cap_mode_dyn <= dut_mode_dynamic;
      cap_pa_v     <= pa_in_valid;
      cap_pa_d     <= pa_in_data;
      cap_gnt_prev <= pb_gnt_matrix_dbg;     // grants of the previous edge (pre-edge value)

      // ICE launch entry of THIS edge (slot entry + inputs, pre-edge)
      begin
        logic [1:0] op_n;
        logic [2:0] rem_n;
        logic [2:0] dst_n;
        op_n  = gcl_pre[11:10];
        rem_n = 3'd1 + {1'b0, gcl_pre[13:12]};
        dst_n = dec_ns(rem_n, gcl_pre[15:14]);
        ice_l[0]    <= (op_n != 2'(ICE_OP_PASS)) && !dut_mode_dynamic;
        ice_vv[0]   <= pa_in_valid[0] & pa_in_valid[rem_n];
        ice_op[0]   <= op_n;
        ice_dst[0]  <= (5'd1 << dst_n);
        ice_a[0]    <= pa_in_data[0][31:0];
        ice_b[0]    <= pa_in_data[rem_n][31:0];
        ice_meta[0] <= pa_in_data[0][47:32];
      end
      for (int k = 1; k < ICE_LAT_FV; k++) begin
        ice_l[k]    <= ice_l[k - 1];
        ice_vv[k]   <= ice_vv[k - 1];
        ice_op[k]   <= ice_op[k - 1];
        ice_dst[k]  <= ice_dst[k - 1];
        ice_a[k]    <= ice_a[k - 1];
        ice_b[k]    <= ice_b[k - 1];
        ice_meta[k] <= ice_meta[k - 1];
      end
      // entry that the DUT merged at THIS edge = last stage BEFORE the edge
      ice_l_last    <= ice_l[ICE_LAT_FV - 1];
      ice_v_last    <= ice_vv[ICE_LAT_FV - 1];
      ice_op_last   <= ice_op[ICE_LAT_FV - 1];
      ice_dst_last  <= ice_dst[ICE_LAT_FV - 1];
      ice_a_last    <= ice_a[ICE_LAT_FV - 1];
      ice_b_last    <= ice_b[ICE_LAT_FV - 1];
      ice_meta_last <= ice_meta[ICE_LAT_FV - 1];

      // scoreboard: this edge's accepted push / credit; lag <= now
      sb_tp_pflit_q    <= pb_in_flit[f_track_port];
      sb_total_pushed  <= sb_pushed_now;
      sb_total_emitted <= sb_emitted_now;
      for (int k = 0; k < NOC_PB_FIFO_D; k++) sb_tp_mq_lag[k] <= sb_tp_mq_now[k];
      for (int i = 0; i < NOC_PORTS; i++) begin
        sb_push_q[i]   <= dut_pb_in_valid[i];     // legality assumption => never dropped
        sb_cin_q[i]    <= dut_pb_credit_in[i];
        sb_occ_lag[i]  <= sb_occ_now[i];
        sb_infl_lag[i] <= sb_infl_now[i];
      end
    end
  end

  // ==========================================================================
  // Plane B assertions (registered grants after edge e) — gated off in Plane A only mode
  // ==========================================================================
  logic [NOC_PORTS-1:0] col_vec [0:NOC_PORTS-1];
  always_comb begin
    for (int i = 0; i < NOC_PORTS; i++) begin
      for (int o = 0; o < NOC_PORTS; o++) col_vec[i][o] = pb_gnt_matrix_dbg[o][i];
    end
  end

  generate
    if (!MODE_PLANE_A_ONLY) begin : gen_pb_asserts
      always_comb begin
        // After step 0 (f_init=1, rst_n=0), seen_rst is permanently 1
        assert (f_init || seen_rst);
        if (seen_rst) begin
          // Inductive strengthening assertions (purely asserted, zero DUT assumptions;
          // proven from reset and preserved inductively for unbounded time t -> infinity)
          for (int i = 0; i < NOC_PORTS; i++) begin
            assert ($onehot0(u_dut.pb_rq_q[i]));
            assert ($onehot0(u_dut.pb_in_route_oh[i]));
            assert (!u_dut.pb_in_active[i] || $onehot(u_dut.pb_in_route_oh[i]));
            assert (u_dut.pb_ne_q[i] == (u_dut.pb_occ[i] != 3'd0));
            assert ((u_dut.pb_occ[i] != 3'd0) == (|u_dut.pb_rq_q[i]));
            assert (sb_occ_lag[i] <= 3'(NOC_PB_FIFO_D));
            assert (sb_infl_lag[i] <= 3'(NOC_PB_FIFO_D));
            for (int k = 0; k < NOC_PB_FIFO_D; k++) begin
              if (3'(k) < u_dut.pb_occ[i]) begin
                assert ($onehot(u_dut.pb_rt_mem[i][k]));
              end
            end
          end
          // Structural XY DOR invariant on N(1)/S(3) internal state (forbids E(2)/W(4))
          assert (!u_dut.pb_rq_q[1][2] && !u_dut.pb_rq_q[1][4]);
          assert (!u_dut.pb_rq_q[3][2] && !u_dut.pb_rq_q[3][4]);
          assert (!u_dut.pb_in_route_oh[1][2] && !u_dut.pb_in_route_oh[1][4]);
          assert (!u_dut.pb_in_route_oh[3][2] && !u_dut.pb_in_route_oh[3][4]);
          for (int k = 0; k < NOC_PB_FIFO_D; k++) begin
            if (3'(k) < u_dut.pb_occ[1]) assert (!u_dut.pb_rt_mem[1][k][2] && !u_dut.pb_rt_mem[1][k][4]);
            if (3'(k) < u_dut.pb_occ[3]) assert (!u_dut.pb_rt_mem[3][k][2] && !u_dut.pb_rt_mem[3][k][4]);
          end
          for (int o = 0; o < NOC_PORTS; o++) begin
            assert (u_dut.pb_ok_q[o] == ({NOC_PORTS{u_dut.pb_cred[o] != 3'd0}} & u_dut.pb_allow_q[o]));
            // B1: credit counter bounds + exact conservation with the in-flight mirror
            assert (pb_cred_cnt_dbg[o] <= 3'(NOC_PB_FIFO_D));
            assert (({1'b0, pb_cred_cnt_dbg[o]} + {1'b0, sb_infl_now[o]}) == 4'(NOC_PB_FIFO_D));
            // B2: grant mutex per output
            assert ($onehot0(pb_gnt_matrix_dbg[o]));
            // registered outputs reflect exactly the grants
            assert (pb_out_valid[o] == (|pb_gnt_matrix_dbg[o]));
            // B4: exact FIFO order/data integrity on universally quantified port f_track_port
            if (pb_gnt_matrix_dbg[o][f_track_port]) begin
              assert (pb_out_flit[o] == sb_tp_mq_lag[0]);
            end
            if (!pb_out_valid[o]) begin
              assert (pb_out_flit[o] == '0);
            end
          end
          for (int k = 0; k < NOC_PB_FIFO_D; k++) begin
            if (3'(k) < u_dut.pb_occ[f_track_port]) begin
              assert (u_dut.pb_fifo_mem[f_track_port][k] == sb_tp_mq_now[k]);
            end
          end
          for (int i = 0; i < NOC_PORTS; i++) begin
            assert ($onehot0(col_vec[i]));                       // B2: per input
            assert (pb_credit_out[i] == pop_now[i]);             // credit returned iff popped
            assert (pb_occ_dbg[i] == sb_occ_now[i]);             // B4: occupancy == pushes - pops
            assert (pb_occ_dbg[i] <= 3'(NOC_PB_FIFO_D));
          end
          // B4: global flit conservation (zero drop, zero duplication)
          assert (sb_pushed_now == (sb_emitted_now + sb_sum_occ_now));
          // B3: strict Y->X turn prohibition (E=2 / W=4 outputs never serve N=1 / S=3 inputs)
          assert (!pb_gnt_matrix_dbg[2][1]);
          assert (!pb_gnt_matrix_dbg[2][3]);
          assert (!pb_gnt_matrix_dbg[4][1]);
          assert (!pb_gnt_matrix_dbg[4][3]);
        end
      end
    end
  endgenerate

  // ==========================================================================
  // Plane A assertions (outputs after edge e, from inputs / config captured at edge e)
  // ==========================================================================
  logic [NOC_PORTS-1:0][2:0]               pa_src_arr;
  logic [NOC_PORTS-1:0][NOC_PLANE_A_W-1:0] pa_dyn_exp_arr;
  always_comb begin
    for (int o = 0; o < NOC_PORTS; o++) begin
      pa_src_arr[o]     = dec_ns(3'(o), cap_gcl_w[o*2 +: 2]);
      pa_dyn_exp_arr[o] = '0;
      for (int i = 0; i < NOC_PORTS; i++) begin
        pa_dyn_exp_arr[o] = pa_dyn_exp_arr[o] | ({NOC_PLANE_A_W{cap_gnt_prev[o][i]}} & cap_pa_d[i]);
      end
    end
  end

  generate
    if (MODE_PLANE_B_ONLY) begin : gen_pa_dyn_asserts
      always_comb begin
        if (seen_rst && rst_n && cap_mode_dyn) begin
          for (int o = 0; o < NOC_PORTS; o++) begin
            // A3: mirror of the previous cycle's Plane B grants (payload follows grant by 1 cycle)
            assert (pa_out_valid[o] == (|cap_gnt_prev[o]));
            assert (pa_out_data[o]  == pa_dyn_exp_arr[o]);
          end
        end
      end
    end else begin : gen_pa_full_asserts
      always_comb begin
        if (seen_rst && rst_n) begin
          for (int o = 0; o < NOC_PORTS; o++) begin
            if (!MODE_PLANE_A_ONLY && cap_mode_dyn) begin
              // A3: mirror of the previous cycle's Plane B grants
              assert (pa_out_valid[o] == (|cap_gnt_prev[o]));
              assert (pa_out_data[o]  == pa_dyn_exp_arr[o]);
            end else if (ice_l_last && ice_dst_last[o]) begin
              // A2: ICE result slot (fixed latency ICE_LAT): validity and exact INT32 payload
              assert (pa_out_valid[o] == ice_v_last);
              if (!ice_v_last) assert (pa_out_data[o] == '0);
              if (ice_v_last && (ice_op_last == 2'(ICE_OP_ADD_INT32))) begin
                assert (pa_out_data[o][31:0]  == (ice_a_last + ice_b_last));
                assert (pa_out_data[o][47:32] == ice_meta_last);
              end
            end else begin
              // A1: PASS crossbar, zero-collision 1-cycle forwarding
              assert (pa_out_valid[o] == cap_pa_v[pa_src_arr[o]]);
              if (cap_pa_v[pa_src_arr[o]]) assert (pa_out_data[o] == cap_pa_d[pa_src_arr[o]]);
              else                         assert (pa_out_data[o] == '0);
            end
          end
        end
      end
    end
  endgenerate

endmodule : tt_noc_safety_fv
