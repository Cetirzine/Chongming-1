// ============================================================================
// Chongming-1 (CM1-DUV) — Matched k=16 BF16 Baseline Lane (H1 control)
// Charter v0.1.0 | IEEE 1800-2017 | Wave 2C timing-closure pipeline (II=1)
//
// Apples-to-apples baseline for H1, pipelined to the SAME clock target as
// mx_bdpu_lane with the SAME explicit log-depth arithmetic (pkg_cm1_arith), the
// SAME 6-stage FP32 adder cell (cm1_fp32_add_pipe) and the SAME interleaved
// master-accumulator contract (ACC_SLOTS = 6):
//   B0 decode / special / exponent base | B1 8x8 partial-product CSA
//   B2 product CPA + LZC                | B3 normalise shift + exponent
//   B4 subnormal align + g/rs           | B5 RTNE round + pack -> 16 x FP32 products
//   T1..T4 : 4-level balanced binary FP32 adder tree (15 adders, 6 cycles/level)
//   A1..A6 : FP32 master accumulator adder (6 slots)
// Latency valid_in -> valid_out: BF16_LANE_LATENCY = 36 cycles.
// Bit-exact to verif/golden/bit_exact_ops.py::bf16_baseline_lane_dot_bits.
// ============================================================================
module bf16_baseline_lane
  import pkg_cm1_types::*;
  import pkg_cm1_arith::*;
(
  input  logic         clk,
  input  logic         rst_n,
  input  logic         valid_in,
  input  logic [255:0] a_data,     // 16 x 16-bit BF16
  input  logic [255:0] b_data,     // 16 x 16-bit BF16
  input  logic         acc_clear,
  input  logic         acc_en,
  input  logic [2:0]   acc_slot,
  output logic         valid_out,
  output logic [31:0]  dot_out,
  output logic [31:0]  acc_out,
  output logic [2:0]   acc_slot_out
);
  // verilator lint_off UNUSEDSIGNAL
  // (KW=40-bit padded arithmetic: upper bits are intentionally unused and pruned by synthesis)

  localparam logic [31:0] FP32_QNAN     = 32'h7FC0_0000;
  localparam logic [31:0] FP32_POS_ZERO = 32'h0000_0000;
  localparam int ACC_SLOTS = 6;
  localparam int TREE_CYCLES = 24;

  typedef struct packed {
    logic       valid;
    logic       clr;
    logic       en;
    logic [2:0] slot;
  } ctl_t;

  // ==========================================================================
  // B0: decode, special flags, exponent base  (base15 = exp_a + exp_b + 128)
  // ==========================================================================
  logic [15:0] c0_ps, c0_nan, c0_inf, c0_zero;
  logic [7:0]  c0_siga [0:15];
  logic [7:0]  c0_sigb [0:15];
  logic signed [9:0] c0_base15 [0:15];

  always_comb begin
    logic [15:0] a, b;
    logic        a_nan, b_nan, a_inf, b_inf, a_zero, b_zero, r_nan, r_inf;
    logic signed [9:0] exp_a, exp_b;
    logic [KW-1:0] t;
    for (int i = 0; i < 16; i = i + 1) begin
      a = a_data[16*i +: 16];
      b = b_data[16*i +: 16];
      a_nan  = (a[14:7] == 8'hFF) && (a[6:0] != 7'd0);
      b_nan  = (b[14:7] == 8'hFF) && (b[6:0] != 7'd0);
      a_inf  = (a[14:7] == 8'hFF) && (a[6:0] == 7'd0);
      b_inf  = (b[14:7] == 8'hFF) && (b[6:0] == 7'd0);
      a_zero = (a[14:7] == 8'd0)  && (a[6:0] == 7'd0);
      b_zero = (b[14:7] == 8'd0)  && (b[6:0] == 7'd0);
      r_nan  = a_nan | b_nan | (a_inf & b_zero) | (b_inf & a_zero);
      r_inf  = (a_inf | b_inf) & ~r_nan;

      exp_a = (a[14:7] == 8'd0) ? -10'sd126 : ($signed({2'b00, a[14:7]}) - 10'sd127);
      exp_b = (b[14:7] == 8'd0) ? -10'sd126 : ($signed({2'b00, b[14:7]}) - 10'sd127);

      c0_ps[i]   = a[15] ^ b[15];
      c0_nan[i]  = r_nan;
      c0_inf[i]  = r_inf;
      c0_zero[i] = (a_zero | b_zero) & ~r_nan & ~r_inf;
      c0_siga[i] = {(a[14:7] != 8'd0), a[6:0]};
      c0_sigb[i] = {(b[14:7] != 8'd0), b[6:0]};
      t          = ks_sum(KW'(exp_a), KW'(exp_b), 1'b0);
      t          = ks_sum(t, KW'(128), 1'b0);
      c0_base15[i] = $signed(t[9:0]);
    end
  end

  ctl_t        ctl_b0;
  logic [15:0] r0_ps, r0_nan, r0_inf, r0_zero;
  logic [7:0]  r0_siga [0:15];
  logic [7:0]  r0_sigb [0:15];
  logic signed [9:0] r0_base15 [0:15];

  always_ff @(posedge clk) begin
    if (!rst_n) ctl_b0 <= '0;
    else        ctl_b0 <= '{valid: valid_in, clr: acc_clear, en: acc_en, slot: acc_slot};
    r0_ps   <= c0_ps;
    r0_nan  <= c0_nan;
    r0_inf  <= c0_inf;
    r0_zero <= c0_zero;
    for (int i = 0; i < 16; i = i + 1) begin
      r0_siga[i]   <= c0_siga[i];
      r0_sigb[i]   <= c0_sigb[i];
      r0_base15[i] <= c0_base15[i];
    end
  end

  // ==========================================================================
  // B1: 8b x 8b partial-product CSA; nb15 = 1 - base15
  // ==========================================================================
  logic [15:0] c1_s [0:15];
  logic [15:0] c1_k [0:15];
  logic signed [9:0] c1_nb15 [0:15];

  always_comb begin
    logic [KW-1:0] t;
    for (int i = 0; i < 16; i = i + 1) begin
      mul8_csa(r0_siga[i], r0_sigb[i], c1_s[i], c1_k[i]);
      t = ks_sub(KW'(10'sd1), KW'(r0_base15[i]));
      c1_nb15[i] = $signed(t[9:0]);
    end
  end

  ctl_t        ctl_b1;
  logic [15:0] r1_ps, r1_nan, r1_inf, r1_zero;
  logic [15:0] r1_s [0:15];
  logic [15:0] r1_k [0:15];
  logic signed [9:0] r1_base15 [0:15];
  logic signed [9:0] r1_nb15 [0:15];

  always_ff @(posedge clk) begin
    if (!rst_n) ctl_b1 <= '0;
    else        ctl_b1 <= ctl_b0;
    r1_ps   <= r0_ps;
    r1_nan  <= r0_nan;
    r1_inf  <= r0_inf;
    r1_zero <= r0_zero;
    for (int i = 0; i < 16; i = i + 1) begin
      r1_s[i]      <= c1_s[i];
      r1_k[i]      <= c1_k[i];
      r1_base15[i] <= r0_base15[i];
      r1_nb15[i]   <= c1_nb15[i];
    end
  end

  // ==========================================================================
  // B2: product CPA + leading-zero count
  // ==========================================================================
  logic [15:0] c2_prod [0:15];
  logic [3:0]  c2_lz [0:15];

  always_comb begin
    logic [KW-1:0] t;
    logic [5:0]    lz6;
    logic          az;
    for (int i = 0; i < 16; i = i + 1) begin
      t          = ks_sum(KW'(r1_s[i]), KW'(r1_k[i]), 1'b0);
      c2_prod[i] = t[15:0];
      lz6        = lzc64({t[15:0], 48'hFFFF_FFFF_FFFF}, az);
      c2_lz[i]   = lz6[3:0];
    end
  end

  ctl_t        ctl_b2;
  logic [15:0] r2_ps, r2_nan, r2_inf, r2_zero;
  logic [15:0] r2_prod [0:15];
  logic [3:0]  r2_lz [0:15];
  logic signed [9:0] r2_base15 [0:15];
  logic signed [9:0] r2_nb15 [0:15];

  always_ff @(posedge clk) begin
    if (!rst_n) ctl_b2 <= '0;
    else        ctl_b2 <= ctl_b1;
    r2_ps   <= r1_ps;
    r2_nan  <= r1_nan;
    r2_inf  <= r1_inf;
    r2_zero <= r1_zero;
    for (int i = 0; i < 16; i = i + 1) begin
      r2_prod[i]   <= c2_prod[i];
      r2_lz[i]     <= c2_lz[i];
      r2_base15[i] <= r1_base15[i];
      r2_nb15[i]   <= r1_nb15[i];
    end
  end

  // ==========================================================================
  // B3: normalise shift to bit 23; exp_biased = base15 - lz; sub_raw = nb15 + lz
  // ==========================================================================
  logic [23:0] c3_sig24 [0:15];
  logic signed [9:0] c3_expb [0:15];
  logic signed [9:0] c3_subraw [0:15];

  always_comb begin
    logic [KW-1:0] t;
    for (int i = 0; i < 16; i = i + 1) begin
      c3_sig24[i] = {r2_prod[i], 8'd0} << r2_lz[i];
      t           = ks_sub(KW'(r2_base15[i]), KW'(r2_lz[i]));
      c3_expb[i]  = $signed(t[9:0]);
      t           = ks_sum(KW'(r2_nb15[i]), KW'(r2_lz[i]), 1'b0);
      c3_subraw[i] = $signed(t[9:0]);
    end
  end

  ctl_t        ctl_b3;
  logic [15:0] r3_ps, r3_nan, r3_inf, r3_zero;
  logic [23:0] r3_sig24 [0:15];
  logic signed [9:0] r3_expb [0:15];
  logic signed [9:0] r3_subraw [0:15];

  always_ff @(posedge clk) begin
    if (!rst_n) ctl_b3 <= '0;
    else        ctl_b3 <= ctl_b2;
    r3_ps   <= r2_ps;
    r3_nan  <= r2_nan;
    r3_inf  <= r2_inf;
    r3_zero <= r2_zero;
    for (int i = 0; i < 16; i = i + 1) begin
      r3_sig24[i]  <= c3_sig24[i];
      r3_expb[i]   <= c3_expb[i];
      r3_subraw[i] <= c3_subraw[i];
    end
  end

  // ==========================================================================
  // B4: regime select, subnormal align, g / rs
  //   cls: 00 normal, 01 subnormal (round), 10 Inf, 11 signed zero
  //   ovr: 0 none, 1 QNaN, 2 signed Inf, 3 signed zero
  // ==========================================================================
  logic [22:0] c4_mant [0:15];
  logic [15:0] c4_g, c4_rs;
  logic [1:0]  c4_cls [0:15];
  logic [1:0]  c4_ovr [0:15];

  always_comb begin
    logic [22:0] shifted;
    logic [24:0] mask_rs;
    logic [4:0]  sub5;
    logic        ge255, le0, sub_big;
    for (int i = 0; i < 16; i = i + 1) begin
      sub5       = r3_subraw[i][4:0];
      shifted    = 23'(r3_sig24[i] >> sub5);
      mask_rs    = (25'd1 << (sub5 - 5'd1)) - 25'd1;
      ge255      = ge_s10(r3_expb[i], 10'sd255);
      le0        = ge_s10(10'sd0, r3_expb[i]);
      sub_big    = ge_s10(r3_subraw[i], 10'sd26);
      c4_mant[i] = r3_sig24[i][22:0];
      c4_g[i]    = 1'b0;
      c4_rs[i]   = 1'b0;
      c4_cls[i]  = 2'b00;
      if (ge255) begin
        c4_cls[i] = 2'b10;
      end else if (le0) begin
        if (sub_big) begin
          c4_cls[i] = 2'b11;
        end else begin
          c4_cls[i]  = 2'b01;
          c4_mant[i] = shifted;
          c4_g[i]    = r3_sig24[i][sub5 - 5'd1];
          c4_rs[i]   = |(25'(r3_sig24[i]) & mask_rs);
        end
      end
      if (r3_nan[i])       c4_ovr[i] = 2'd1;
      else if (r3_inf[i])  c4_ovr[i] = 2'd2;
      else if (r3_zero[i]) c4_ovr[i] = 2'd3;
      else                 c4_ovr[i] = 2'd0;
    end
  end

  ctl_t        ctl_b4;
  logic [15:0] r4_ps, r4_g, r4_rs;
  logic [22:0] r4_mant [0:15];
  logic [1:0]  r4_cls [0:15];
  logic [1:0]  r4_ovr [0:15];
  logic [7:0]  r4_exp8 [0:15];

  always_ff @(posedge clk) begin
    if (!rst_n) ctl_b4 <= '0;
    else        ctl_b4 <= ctl_b3;
    r4_ps <= r3_ps;
    r4_g  <= c4_g;
    r4_rs <= c4_rs;
    for (int i = 0; i < 16; i = i + 1) begin
      r4_mant[i] <= c4_mant[i];
      r4_cls[i]  <= c4_cls[i];
      r4_ovr[i]  <= c4_ovr[i];
      r4_exp8[i] <= r3_expb[i][7:0];
    end
  end

  // ==========================================================================
  // B5: RTNE round (subnormal only) + pack + special override -> FP32 products
  // ==========================================================================
  logic [31:0] c5_p [0:15];

  always_comb begin
    logic        ru, cy;
    logic [22:0] mi;
    logic [KW-1:0] t;
    logic [31:0] res;
    for (int i = 0; i < 16; i = i + 1) begin
      ru = r4_g[i] & (r4_rs[i] | r4_mant[i][0]);
      cy = ru & (&r4_mant[i]);
      t  = ks_sum(KW'(r4_mant[i]), KW'(0), ru);
      mi = t[22:0];
      unique case (r4_cls[i])
        2'b00:   res = {r4_ps[i], r4_exp8[i], r4_mant[i]};
        2'b01:   res = cy ? {r4_ps[i], 8'd1, mi} : {r4_ps[i], 8'd0, mi};
        2'b10:   res = {r4_ps[i], 8'hFF, 23'd0};
        default: res = {r4_ps[i], 31'd0};
      endcase
      unique case (r4_ovr[i])
        2'd1:    c5_p[i] = FP32_QNAN;
        2'd2:    c5_p[i] = {r4_ps[i], 8'hFF, 23'd0};
        2'd3:    c5_p[i] = {r4_ps[i], 31'd0};
        default: c5_p[i] = res;
      endcase
    end
  end

  ctl_t        ctl_b5;
  logic [31:0] p5 [0:15];

  always_ff @(posedge clk) begin
    if (!rst_n) ctl_b5 <= '0;
    else        ctl_b5 <= ctl_b4;
    for (int i = 0; i < 16; i = i + 1) p5[i] <= c5_p[i];
  end

  // ==========================================================================
  // T1..T4: balanced binary FP32 adder tree; each level = 6 cycles
  // ==========================================================================
  logic [31:0] y1 [0:7];
  logic [31:0] y2 [0:3];
  logic [31:0] y3 [0:1];
  logic [31:0] y4;
  logic [31:0] t1 [0:7];
  logic [31:0] t2 [0:3];
  logic [31:0] t3 [0:1];
  logic [31:0] t4;

  for (genvar j = 0; j < 8; j++) begin : g_l1
    cm1_fp32_add_pipe u_add (.clk(clk), .a(p5[2*j]), .b(p5[2*j+1]), .y(y1[j]));
  end
  for (genvar j = 0; j < 4; j++) begin : g_l2
    cm1_fp32_add_pipe u_add (.clk(clk), .a(t1[2*j]), .b(t1[2*j+1]), .y(y2[j]));
  end
  for (genvar j = 0; j < 2; j++) begin : g_l3
    cm1_fp32_add_pipe u_add (.clk(clk), .a(t2[2*j]), .b(t2[2*j+1]), .y(y3[j]));
  end
  cm1_fp32_add_pipe u_l4 (.clk(clk), .a(t3[0]), .b(t3[1]), .y(y4));

  always_ff @(posedge clk) begin
    for (int j = 0; j < 8; j = j + 1) t1[j] <= y1[j];
    for (int j = 0; j < 4; j = j + 1) t2[j] <= y2[j];
    for (int j = 0; j < 2; j = j + 1) t3[j] <= y3[j];
    t4 <= y4;
  end

  // Level-aligned control: the tree takes 24 cycles from p5 to t4
  ctl_t ctl_tree [0:TREE_CYCLES-1];
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      for (int k = 0; k < TREE_CYCLES; k = k + 1) ctl_tree[k] <= '0;
    end else begin
      ctl_tree[0] <= ctl_b5;
      for (int k = 1; k < TREE_CYCLES; k = k + 1) ctl_tree[k] <= ctl_tree[k-1];
    end
  end

  // ==========================================================================
  // A1..A6: interleaved FP32 master accumulator (6 slots, 6-stage adder)
  // ==========================================================================
  ctl_t        ctl_d;
  logic [31:0] acc_slots [0:ACC_SLOTS-1];
  logic [31:0] acc_rd, add_a, add_b, add_y;

  assign ctl_d = ctl_tree[TREE_CYCLES-1];

  always_comb begin
    unique case (ctl_d.slot)
      3'd1:    acc_rd = acc_slots[1];
      3'd2:    acc_rd = acc_slots[2];
      3'd3:    acc_rd = acc_slots[3];
      3'd4:    acc_rd = acc_slots[4];
      3'd5:    acc_rd = acc_slots[5];
      default: acc_rd = acc_slots[0];
    endcase
    add_a = (ctl_d.clr && ctl_d.en) ? FP32_POS_ZERO : acc_rd;
    add_b = ctl_d.en ? t4 : FP32_POS_ZERO;
  end

  cm1_fp32_add_pipe u_acc_add (.clk(clk), .a(add_a), .b(add_b), .y(add_y));

  ctl_t        ctl_a1, ctl_a2, ctl_a3, ctl_a4, ctl_a5;
  logic [31:0] dd [0:5];

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      ctl_a1 <= '0;
      ctl_a2 <= '0;
      ctl_a3 <= '0;
      ctl_a4 <= '0;
      ctl_a5 <= '0;
    end else begin
      ctl_a1 <= ctl_d;
      ctl_a2 <= ctl_a1;
      ctl_a3 <= ctl_a2;
      ctl_a4 <= ctl_a3;
      ctl_a5 <= ctl_a4;
    end
    dd[0] <= t4;
    for (int k = 1; k < 6; k = k + 1) dd[k] <= dd[k-1];
  end

  logic        vld_out_r;
  logic [31:0] acc_out_r;
  logic [2:0]  slot_out_r;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      for (int s = 0; s < ACC_SLOTS; s = s + 1) acc_slots[s] <= FP32_POS_ZERO;
      vld_out_r  <= 1'b0;
    end else begin
      vld_out_r  <= ctl_a5.valid;
      if (ctl_a5.valid && ctl_a5.en) begin
        for (int s = 0; s < ACC_SLOTS; s = s + 1)
          if (ctl_a5.slot == 3'(s)) acc_slots[s] <= add_y;
      end
    end
    acc_out_r  <= add_y;
    slot_out_r <= ctl_a5.slot;
  end

  assign valid_out    = vld_out_r;
  assign dot_out      = dd[5];
  assign acc_out      = acc_out_r;
  assign acc_slot_out = slot_out_r;

endmodule : bf16_baseline_lane
