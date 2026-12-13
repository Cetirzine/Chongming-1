// ============================================================================
// Chongming-1 (CM1-DUV) — Pillar P4: TT-NoC / WaveColl Dual-Plane Router
// Charter v0.1.0 | Canonical 64-bit 5-port dual-plane router (~12k-18k cells)
//   - Plane A (48b, 75%): Cyclic 64x16b GCL -> 1-cycle registered crossbar
//                         + inline ICE AllReduce ALU (PASS/BF16/FP32/INT32), 0 VC FIFOs
//   - Plane B (16b, 25%): 4-deep shallow credit-based XY DOR wormhole router
//                         (strict Y->X turn prohibition, RR arbiter, credits 0..4)
//   - 1-bit mode_dynamic: Mirrors Plane B XY wormhole grants onto Plane A's
//                         48b crossbar during skewed MoE All-to-All bursts!
// ============================================================================

/* verilator lint_off DECLFILENAME */
// Helper: Synthesizable IEEE-754 FTZ + RTNE BF16 Adder (1-cycle combinational)
module cm1_bf16_add (
  input  logic [15:0] a,
  input  logic [15:0] b,
  output logic [15:0] sum
);
  always_comb begin
    logic        sa, sb;
    logic [7:0]  ea, eb;
    logic [6:0]  fa, fb;
    logic        a_zero, b_zero, a_inf, b_inf, a_nan, b_nan;
    logic        a_ge_b;
    logic        s_big, s_sml;
    logic [7:0]  e_big, e_sml, ediff;
    logic [7:0]  m_big, m_sml;
    logic [10:0] big_ext, sml_ext;
    logic [21:0] shifted_pair;
    logic        sticky;
    logic        eff_sub;
    logic [11:0] mag_res;
    logic [3:0]  lzc;
    logic [10:0] norm_sig;
    logic signed [9:0] exp_adj;
    logic [7:0]  mant_pre;
    logic        g_bit, r_bit, s_bit, round_up;
    logic [8:0]  mant_rnd;
    logic signed [9:0] exp_fin;

    sa = a[15]; ea = a[14:7]; fa = a[6:0];
    sb = b[15]; eb = b[14:7]; fb = b[6:0];

    a_zero = (ea == 8'h00);
    b_zero = (eb == 8'h00);
    a_inf  = (ea == 8'hFF) && (fa == 7'h00);
    b_inf  = (eb == 8'hFF) && (fb == 7'h00);
    a_nan  = (ea == 8'hFF) && (fa != 7'h00);
    b_nan  = (eb == 8'hFF) && (fb != 7'h00);

    a_ge_b       = (ea > eb) || ((ea == eb) && (fa >= fb));
    s_big        = a_ge_b ? sa : sb;
    e_big        = a_ge_b ? ea : eb;
    m_big        = a_ge_b ? {1'b1, fa} : {1'b1, fb};
    s_sml        = a_ge_b ? sb : sa;
    e_sml        = a_ge_b ? eb : ea;
    m_sml        = a_ge_b ? {1'b1, fb} : {1'b1, fa};

    ediff        = e_big - e_sml;
    big_ext      = {m_big, 3'b000};
    shifted_pair = {m_sml, 14'd0} >> ediff[3:0];
    if (ediff >= 8'd11) begin
      sml_ext = 11'd0;
      sticky  = 1'b1;
    end else begin
      sml_ext = shifted_pair[21:11];
      sticky  = |shifted_pair[10:0];
    end

    eff_sub = s_big ^ s_sml;
    if (eff_sub) begin
      mag_res = {1'b0, big_ext} - {1'b0, sml_ext} - {11'd0, sticky};
    end else begin
      mag_res = {1'b0, big_ext} + {1'b0, sml_ext};
    end

    lzc = 4'd11;
    for (int k = 0; k <= 10; k++) begin
      if (mag_res[k]) lzc = 4'(10 - k);
    end
    norm_sig = mag_res[10:0] << lzc;

    if (mag_res[11]) begin
      exp_adj  = {2'b00, e_big} + 10'sd1;
      mant_pre = mag_res[11:4];
      g_bit    = mag_res[3];
      r_bit    = mag_res[2];
      s_bit    = (|mag_res[1:0]) | sticky;
    end else begin
      exp_adj  = {2'b00, e_big} - {6'd0, lzc};
      mant_pre = norm_sig[10:3];
      g_bit    = norm_sig[2];
      r_bit    = norm_sig[1];
      s_bit    = norm_sig[0] | (eff_sub ? 1'b0 : sticky);
    end

    round_up = g_bit && (r_bit || s_bit || mant_pre[0]);
    mant_rnd = {1'b0, mant_pre} + {8'd0, round_up};
    exp_fin  = mant_rnd[8] ? (exp_adj + 10'sd1) : exp_adj;

    if (a_nan || b_nan || (a_inf && b_inf && (sa != sb))) begin
      sum = 16'h7FC0;
    end else if (a_inf) begin
      sum = {sa, 8'hFF, 7'h00};
    end else if (b_inf) begin
      sum = {sb, 8'hFF, 7'h00};
    end else if (a_zero && b_zero) begin
      sum = {(sa & sb), 15'd0};
    end else if (a_zero) begin
      sum = b;
    end else if (b_zero) begin
      sum = a;
    end else if (mag_res == 12'd0 && !sticky) begin
      sum = 16'h0000;
    end else if (exp_fin <= 10'sd0) begin
      sum = {s_big, 15'd0};
    end else if (exp_fin >= 10'sd255) begin
      sum = {s_big, 8'hFF, 7'h00};
    end else begin
      sum = {s_big, exp_fin[7:0], (mant_rnd[8] ? mant_rnd[7:1] : mant_rnd[6:0])};
    end
  end
endmodule : cm1_bf16_add


// Helper: Synthesizable IEEE-754 FTZ + RTNE FP32 Adder (1-cycle combinational)
module cm1_fp32_add (
  input  logic [31:0] a,
  input  logic [31:0] b,
  output logic [31:0] sum
);
  always_comb begin
    logic        sa, sb;
    logic [7:0]  ea, eb;
    logic [22:0] fa, fb;
    logic        a_zero, b_zero, a_inf, b_inf, a_nan, b_nan;
    logic        a_ge_b;
    logic        s_big, s_sml;
    logic [7:0]  e_big, e_sml, ediff;
    logic [23:0] m_big, m_sml;
    logic [26:0] big_ext, sml_ext;
    logic [53:0] shifted_pair;
    logic        sticky;
    logic        eff_sub;
    logic [27:0] mag_res;
    logic [4:0]  lzc;
    logic [26:0] norm_sig;
    logic signed [9:0] exp_adj;
    logic [23:0] mant_pre;
    logic        g_bit, r_bit, s_bit, round_up;
    logic [24:0] mant_rnd;
    logic signed [9:0] exp_fin;

    sa = a[31]; ea = a[30:23]; fa = a[22:0];
    sb = b[31]; eb = b[30:23]; fb = b[22:0];

    a_zero = (ea == 8'h00);
    b_zero = (eb == 8'h00);
    a_inf  = (ea == 8'hFF) && (fa == 23'h0);
    b_inf  = (eb == 8'hFF) && (fb == 23'h0);
    a_nan  = (ea == 8'hFF) && (fa != 23'h0);
    b_nan  = (eb == 8'hFF) && (fb != 23'h0);

    a_ge_b       = (ea > eb) || ((ea == eb) && (fa >= fb));
    s_big        = a_ge_b ? sa : sb;
    e_big        = a_ge_b ? ea : eb;
    m_big        = a_ge_b ? {1'b1, fa} : {1'b1, fb};
    s_sml        = a_ge_b ? sb : sa;
    e_sml        = a_ge_b ? eb : ea;
    m_sml        = a_ge_b ? {1'b1, fb} : {1'b1, fa};

    ediff        = e_big - e_sml;
    big_ext      = {m_big, 3'b000};
    shifted_pair = {m_sml, 30'd0} >> ediff[4:0];
    if (ediff >= 8'd27) begin
      sml_ext = 27'd0;
      sticky  = 1'b1;
    end else begin
      sml_ext = shifted_pair[53:27];
      sticky  = |shifted_pair[26:0];
    end

    eff_sub = s_big ^ s_sml;
    if (eff_sub) begin
      mag_res = {1'b0, big_ext} - {1'b0, sml_ext} - {27'd0, sticky};
    end else begin
      mag_res = {1'b0, big_ext} + {1'b0, sml_ext};
    end

    lzc = 5'd27;
    for (int k = 0; k <= 26; k++) begin
      if (mag_res[k]) lzc = 5'(26 - k);
    end
    norm_sig = mag_res[26:0] << lzc;

    if (mag_res[27]) begin
      exp_adj  = {2'b00, e_big} + 10'sd1;
      mant_pre = mag_res[27:4];
      g_bit    = mag_res[3];
      r_bit    = mag_res[2];
      s_bit    = (|mag_res[1:0]) | sticky;
    end else begin
      exp_adj  = {2'b00, e_big} - {5'd0, lzc};
      mant_pre = norm_sig[26:3];
      g_bit    = norm_sig[2];
      r_bit    = norm_sig[1];
      s_bit    = norm_sig[0] | (eff_sub ? 1'b0 : sticky);
    end

    round_up = g_bit && (r_bit || s_bit || mant_pre[0]);
    mant_rnd = {1'b0, mant_pre} + {24'd0, round_up};
    exp_fin  = mant_rnd[24] ? (exp_adj + 10'sd1) : exp_adj;

    if (a_nan || b_nan || (a_inf && b_inf && (sa != sb))) begin
      sum = 32'h7FC0_0000;
    end else if (a_inf) begin
      sum = {sa, 8'hFF, 23'd0};
    end else if (b_inf) begin
      sum = {sb, 8'hFF, 23'd0};
    end else if (a_zero && b_zero) begin
      sum = {(sa & sb), 31'd0};
    end else if (a_zero) begin
      sum = b;
    end else if (b_zero) begin
      sum = a;
    end else if (mag_res == 28'd0 && !sticky) begin
      sum = 32'h0000_0000;
    end else if (exp_fin <= 10'sd0) begin
      sum = {s_big, 31'd0};
    end else if (exp_fin >= 10'sd255) begin
      sum = {s_big, 8'hFF, 23'd0};
    end else begin
      sum = {s_big, exp_fin[7:0], (mant_rnd[24] ? mant_rnd[23:1] : mant_rnd[22:0])};
    end
  end
endmodule : cm1_fp32_add
/* verilator lint_on DECLFILENAME */


module tt_noc_router
  import pkg_cm1_types::*;
(
  input  logic                                    clk,
  input  logic                                    rst_n,

  // Mesh router coordinates (for Plane B XY DOR)
  input  logic [3:0]                              my_x,
  input  logic [3:0]                              my_y,

  // Operating mode control
  input  logic                                    mode_dynamic,  // 1: Plane A mirrors Plane B XY grants
  input  logic                                    pa_run_en,     // 1: advance cyclic GCL slot_cnt
  input  logic                                    slot_sync_rst, // Synchronous phase-lock reset
  output logic [5:0]                              slot_cnt_out,

  // Cyclic 64 x 16b GCL SRAM/Register configuration interface
  // GCL[15:0] encoding:
  //   [1:0]   out0(L) src among {N,E,S,W}
  //   [3:2]   out1(N) src among {L,E,S,W}
  //   [5:4]   out2(E) src among {L,N,S,W}
  //   [7:6]   out3(S) src among {L,N,E,W}
  //   [9:8]   out4(W) src among {L,N,E,S}
  //   [11:10] ice_op (cm1_ice_op_e: PASS/ADD_BF16/ADD_FP32/ADD_INT32)
  //   [13:12] ice_remote_port - 1 (0->N, 1->E, 2->S, 3->W; combines Local OP Remote)
  //   [15:14] ice_dst_code (maps to the 4 output ports != ice_remote_port)
  input  logic                                    gcl_wr_en,
  input  logic [5:0]                              gcl_wr_addr,
  input  logic [15:0]                             gcl_wr_data,

  // Plane A (48b, deterministic wavefront + inline ICE; zero input FIFOs)
  input  logic [NOC_PORTS-1:0]                    pa_in_valid,
  input  logic [NOC_PORTS-1:0][NOC_PLANE_A_W-1:0] pa_in_data,
  output logic [NOC_PORTS-1:0]                    pa_out_valid,
  output logic [NOC_PORTS-1:0][NOC_PLANE_A_W-1:0] pa_out_data,

  // Plane B (16b, credit-based XY DOR wormhole, 4-deep shallow FIFOs)
  // Flit[15]=head, Flit[14]=tail; if head: [13:10]=dst_x, [9:6]=dst_y, [5:0]=meta
  input  logic [NOC_PORTS-1:0]                    pb_in_valid,
  input  logic [NOC_PORTS-1:0][NOC_PLANE_B_W-1:0] pb_in_flit,
  output logic [NOC_PORTS-1:0]                    pb_credit_out,

  output logic [NOC_PORTS-1:0]                    pb_out_valid,
  output logic [NOC_PORTS-1:0][NOC_PLANE_B_W-1:0] pb_out_flit,
  input  logic [NOC_PORTS-1:0]                    pb_credit_in,

  // Observability ports for formal verification & telemetry
  output logic [NOC_PORTS-1:0][2:0]               pb_cred_cnt_dbg,
  output logic [NOC_PORTS-1:0][NOC_PORTS-1:0]     pb_gnt_matrix_dbg,
  output logic [NOC_PORTS-1:0]                    pb_turn_err_dbg
);

  localparam logic [2:0] P_LOCAL = 3'd0;
  localparam logic [2:0] P_NORTH = 3'd1;
  localparam logic [2:0] P_EAST  = 3'd2;
  localparam logic [2:0] P_SOUTH = 3'd3;
  localparam logic [2:0] P_WEST  = 3'd4;

  // ==========================================================================
  // 1. Plane B: 4-Deep Shallow Input FIFOs + XY DOR + RR Arbiter + Credits
  // ==========================================================================
  logic [NOC_PLANE_B_W-1:0] pb_fifo_mem [0:NOC_PORTS-1][0:NOC_PB_FIFO_D-1];
  logic [1:0]               pb_wr_ptr   [0:NOC_PORTS-1];
  logic [1:0]               pb_rd_ptr   [0:NOC_PORTS-1];
  logic [2:0]               pb_occ      [0:NOC_PORTS-1];

  logic [NOC_PORTS-1:0]                    pb_fifo_nonempty;
  logic [NOC_PORTS-1:0][NOC_PLANE_B_W-1:0] pb_fifo_head;

  always_comb begin
    for (int i = 0; i < NOC_PORTS; i++) begin
      pb_fifo_nonempty[i] = (pb_occ[i] != 3'd0);
      pb_fifo_head[i]     = pb_fifo_mem[i][pb_rd_ptr[i]];
    end
  end

  // Downstream credit counters (0..4)
  logic [2:0] pb_cred [0:NOC_PORTS-1];
  always_comb begin
    for (int o = 0; o < NOC_PORTS; o++) begin
      pb_cred_cnt_dbg[o] = pb_cred[o];
    end
  end

  // Wormhole locking state per output port + cached route per input port
  logic [NOC_PORTS-1:0] pb_out_locked;
  logic [2:0]           pb_out_owner [0:NOC_PORTS-1];
  logic [2:0]           pb_in_route  [0:NOC_PORTS-1];
  logic [NOC_PORTS-1:0] pb_in_active; // 1 while body/tail of multi-flit packet in progress

  // XY Dimension-Order Routing with structural Y->X turn prohibition
  function automatic logic [2:0] xy_dor_route(
    input logic [2:0] in_p,
    input logic [3:0] dx,
    input logic [3:0] dy,
    input logic [3:0] mx,
    input logic [3:0] my
  );
    logic y_axis_in;
    y_axis_in = (in_p == P_NORTH) || (in_p == P_SOUTH);
    if (!y_axis_in) begin
      if (dx > mx)      xy_dor_route = P_EAST;
      else if (dx < mx) xy_dor_route = P_WEST;
      else if (dy > my) xy_dor_route = P_NORTH;
      else if (dy < my) xy_dor_route = P_SOUTH;
      else              xy_dor_route = P_LOCAL;
    end else begin
      // Strictly prohibit Y->X turns (N/S inputs can only exit N/S/Local)
      if (dy > my)      xy_dor_route = P_NORTH;
      else if (dy < my) xy_dor_route = P_SOUTH;
      else              xy_dor_route = P_LOCAL;
    end
  endfunction

  // Per-input target output port and request matrix req[o][i]
  logic [2:0]           pb_req_port [0:NOC_PORTS-1];
  logic [NOC_PORTS-1:0] pb_req_mat  [0:NOC_PORTS-1]; // pb_req_mat[o][i]

  always_comb begin
    for (int o = 0; o < NOC_PORTS; o++) begin
      pb_req_mat[o] = '0;
    end
    for (int i = 0; i < NOC_PORTS; i++) begin
      logic        is_head;
      logic [3:0]  dx, dy;
      logic [2:0]  tgt;
      is_head = pb_fifo_head[i][15];
      dx      = pb_fifo_head[i][13:10];
      dy      = pb_fifo_head[i][9:6];

      pb_turn_err_dbg[i] = pb_fifo_nonempty[i] && is_head &&
                           ((3'(i) == P_NORTH) || (3'(i) == P_SOUTH)) &&
                           (dx != my_x);

      if (pb_in_active[i]) begin
        tgt = pb_in_route[i];
      end else begin
        tgt = xy_dor_route(3'(i), dx, dy, my_x, my_y);
      end
      pb_req_port[i] = tgt;

      if (pb_fifo_nonempty[i]) begin
        // Only eligible if target output has credit AND (unlocked or owned by i)
        if ((pb_cred[tgt] > 3'd0) &&
            (!pb_out_locked[tgt] || (pb_out_owner[tgt] == 3'(i)))) begin
          pb_req_mat[tgt][i] = 1'b1;
        end
      end
    end
  end

  // Per-output 5-way round-robin arbiter
  logic [2:0]           pb_rr_ptr  [0:NOC_PORTS-1];
  logic [NOC_PORTS-1:0] pb_out_gnt_any;
  logic [2:0]           pb_out_gnt_src [0:NOC_PORTS-1];
  logic [NOC_PORTS-1:0] pb_in_pop;

  always_comb begin
    pb_in_pop = '0;
    for (int o = 0; o < NOC_PORTS; o++) begin
      logic        found;
      logic [2:0]  winner;
      logic [NOC_PORTS-1:0] gnt_vec;
      found   = 1'b0;
      winner  = 3'd0;
      gnt_vec = '0;

      for (int step = 0; step < NOC_PORTS; step++) begin
        logic [3:0] idx_sum;
        logic [2:0] cand;
        idx_sum = {1'b0, pb_rr_ptr[o]} + 4'(step);
        cand    = (idx_sum >= 4'd5) ? 3'(idx_sum - 4'd5) : idx_sum[2:0];
        if (!found && pb_req_mat[o][cand]) begin
          found        = 1'b1;
          winner       = cand;
          gnt_vec[cand] = 1'b1;
        end
      end

      pb_gnt_matrix_dbg[o] = gnt_vec;
      pb_out_gnt_any[o]    = found;
      pb_out_gnt_src[o]    = winner;
      if (found) begin
        pb_in_pop[winner] = 1'b1;
      end
    end
  end

  // Plane B Sequential Update (FIFOs, Credits, Wormhole Locks, Output Regs)
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      pb_out_valid  <= '0;
      pb_out_flit   <= '0;
      pb_credit_out <= '0;
      pb_out_locked <= '0;
      pb_in_active  <= '0;
      for (int p = 0; p < NOC_PORTS; p++) begin
        pb_wr_ptr[p]    <= 2'd0;
        pb_rd_ptr[p]    <= 2'd0;
        pb_occ[p]       <= 3'd0;
        pb_cred[p]      <= 3'(NOC_PB_FIFO_D);
        pb_out_owner[p] <= 3'd0;
        pb_in_route[p]  <= 3'd0;
        pb_rr_ptr[p]    <= 3'd0;
        for (int d = 0; d < NOC_PB_FIFO_D; d++) begin
          pb_fifo_mem[p][d] <= '0;
        end
      end
    end else begin
      // Input FIFO push/pop + credit return
      for (int i = 0; i < NOC_PORTS; i++) begin
        logic do_push, do_pop;
        do_push = pb_in_valid[i] && (pb_occ[i] < 3'(NOC_PB_FIFO_D));
        do_pop  = pb_in_pop[i];

        if (do_push) begin
          pb_fifo_mem[i][pb_wr_ptr[i]] <= pb_in_flit[i];
          pb_wr_ptr[i]                 <= pb_wr_ptr[i] + 2'd1;
        end
        if (do_pop) begin
          pb_rd_ptr[i] <= pb_rd_ptr[i] + 2'd1;
          // Track multi-flit wormhole state on input port
          if (pb_fifo_head[i][14]) begin
            pb_in_active[i] <= 1'b0;
          end else if (pb_fifo_head[i][15]) begin
            pb_in_active[i] <= 1'b1;
            pb_in_route[i]  <= pb_req_port[i];
          end
        end

        case ({do_push, do_pop})
          2'b10:   pb_occ[i] <= pb_occ[i] + 3'd1;
          2'b01:   pb_occ[i] <= pb_occ[i] - 3'd1;
          default: pb_occ[i] <= pb_occ[i];
        endcase

        pb_credit_out[i] <= do_pop;
      end

      // Output crossbar register, wormhole lock, RR pointer, and credits
      for (int o = 0; o < NOC_PORTS; o++) begin
        logic do_send;
        do_send = pb_out_gnt_any[o];
        pb_out_valid[o] <= do_send;

        if (do_send) begin
          logic [2:0]  src;
          logic [15:0] fl;
          src            = pb_out_gnt_src[o];
          fl             = pb_fifo_head[src];
          pb_out_flit[o] <= fl;

          // Advance RR pointer past winner
          pb_rr_ptr[o] <= (src == 3'd4) ? 3'd0 : (src + 3'd1);

          // Wormhole lock update
          if (fl[14]) begin
            pb_out_locked[o] <= 1'b0;
          end else if (fl[15]) begin
            pb_out_locked[o] <= 1'b1;
            pb_out_owner[o]  <= src;
          end
        end else begin
          pb_out_flit[o] <= 16'd0;
        end

        // Credit counter update (0..4)
        case ({pb_credit_in[o], do_send})
          2'b10:   if (pb_cred[o] < 3'(NOC_PB_FIFO_D)) pb_cred[o] <= pb_cred[o] + 3'd1;
          2'b01:   pb_cred[o] <= pb_cred[o] - 3'd1;
          default: pb_cred[o] <= pb_cred[o];
        endcase
      end
    end
  end

  // ==========================================================================
  // 2. Plane A: Cyclic 64x16b GCL + Inline ICE ALU + 1-Cycle Registered XBar
  //    With 1-bit mode_dynamic fallback mirroring Plane B's XY grants!
  // ==========================================================================
  logic [15:0] gcl_mem [0:NOC_GCL_DEPTH-1];
  logic [5:0]  slot_cnt_q;
  assign slot_cnt_out = slot_cnt_q;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      slot_cnt_q <= 6'd0;
      for (int s = 0; s < NOC_GCL_DEPTH; s++) begin
        gcl_mem[s] <= 16'd0;
      end
    end else begin
      if (gcl_wr_en) begin
        gcl_mem[gcl_wr_addr] <= gcl_wr_data;
      end
      if (slot_sync_rst) begin
        slot_cnt_q <= 6'd0;
      end else if (pa_run_en) begin
        slot_cnt_q <= slot_cnt_q + 6'd1;
      end
    end
  end

  logic [15:0] gcl_cur;
  assign gcl_cur = gcl_mem[slot_cnt_q];

  // Decode non-self source port for each output port o from 2-bit GCL field
  function automatic logic [2:0] decode_non_self(
    input logic [2:0] out_p,
    input logic [1:0] code
  );
    logic [2:0] c3;
    c3 = {1'b0, code};
    decode_non_self = (c3 < out_p) ? c3 : (c3 + 3'd1);
  endfunction

  cm1_ice_op_e ice_op;
  logic [2:0]  ice_remote_port;
  logic [2:0]  ice_dst_port;

  always_comb begin
    ice_op          = cm1_ice_op_e'(gcl_cur[11:10]);
    ice_remote_port = 3'd1 + {1'b0, gcl_cur[13:12]}; // 1..4 (N/E/S/W)
    ice_dst_port    = decode_non_self(ice_remote_port, gcl_cur[15:14]);
  end

  // Inline ICE AllReduce ALU: combines Local (port 0) OP Remote (port 1..4)
  logic [NOC_PLANE_A_W-1:0] ice_op_a;
  logic [31:0]              ice_op_b_lo;
  logic [15:0]              ice_bf16_lo, ice_bf16_hi;
  logic [31:0]              ice_fp32_sum;
  logic [31:0]              ice_int32_sum;
  logic [NOC_PLANE_A_W-1:0] ice_result;
  logic                     ice_valid;

  assign ice_op_a      = pa_in_data[0];
  assign ice_op_b_lo   = pa_in_data[ice_remote_port][31:0];
  assign ice_int32_sum = ice_op_a[31:0] + ice_op_b_lo;
  assign ice_valid     = pa_in_valid[0] & pa_in_valid[ice_remote_port];

  cm1_bf16_add u_ice_bf16_lo (
    .a   (ice_op_a[15:0]),
    .b   (ice_op_b_lo[15:0]),
    .sum (ice_bf16_lo)
  );
  cm1_bf16_add u_ice_bf16_hi (
    .a   (ice_op_a[31:16]),
    .b   (ice_op_b_lo[31:16]),
    .sum (ice_bf16_hi)
  );
  cm1_fp32_add u_ice_fp32 (
    .a   (ice_op_a[31:0]),
    .b   (ice_op_b_lo),
    .sum (ice_fp32_sum)
  );

  always_comb begin
    unique case (ice_op)
      ICE_OP_ADD_BF16:  ice_result = {ice_op_a[47:32], ice_bf16_hi, ice_bf16_lo};
      ICE_OP_ADD_FP32:  ice_result = {ice_op_a[47:32], ice_fp32_sum};
      ICE_OP_ADD_INT32: ice_result = {ice_op_a[47:32], ice_int32_sum};
      default:          ice_result = ice_op_a;
    endcase
  end

  // Plane A 1-cycle registered crossbar (with mode_dynamic fallback)
  logic [NOC_PORTS-1:0]                    pa_next_valid;
  logic [NOC_PORTS-1:0][NOC_PLANE_A_W-1:0] pa_next_data;

  always_comb begin
    for (int o = 0; o < NOC_PORTS; o++) begin
      logic [2:0] gcl_src;
      gcl_src = decode_non_self(3'(o), gcl_cur[o*2 +: 2]);
      if (mode_dynamic) begin
        // Dynamic MoE All-to-All fallback: mirror Plane B's XY wormhole grant!
        pa_next_valid[o] = pb_out_gnt_any[o];
        pa_next_data[o]  = pb_out_gnt_any[o] ? pa_in_data[pb_out_gnt_src[o]] : '0;
      end else if ((ice_op != ICE_OP_PASS) && (3'(o) == ice_dst_port)) begin
        // Inline ICE AllReduce output on designated destination port
        pa_next_valid[o] = ice_valid;
        pa_next_data[o]  = ice_valid ? ice_result : '0;
      end else begin
        pa_next_valid[o] = pa_in_valid[gcl_src];
        pa_next_data[o]  = pa_in_valid[gcl_src] ? pa_in_data[gcl_src] : '0;
      end
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      pa_out_valid <= '0;
      pa_out_data  <= '0;
    end else begin
      pa_out_valid <= pa_next_valid;
      pa_out_data  <= pa_next_data;
    end
  end

endmodule : tt_noc_router
