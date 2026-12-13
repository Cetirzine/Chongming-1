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

// ============================================================================
// Wave 2C arithmetic helpers: explicit log-depth structures (Kogge-Stone adder,
// tree comparator).  Plain `+` / `>=` are mapped to ripple-carry cells by the ASAP7
// flow; these functions keep the carry network log-depth so a 28-bit add/compare
// fits a 1.5 GHz stage.  Operands narrower than 32 bits are zero-extended.
// ============================================================================
package cm1_fab_arith_pkg;
  // a + b + cin (33-bit result, [32] = carry-out)
  function automatic logic [32:0] ks_add32(input logic [31:0] a, input logic [31:0] b,
                                           input logic cin);
    logic [31:0] g, p, gg, pp, gn, pn;
    logic [32:0] r;
    g  = a & b;
    p  = a ^ b;
    gg = g;
    pp = p;
    gg[0] = g[0] | (p[0] & cin);
    for (int d = 1; d < 32; d = d << 1) begin
      gn = gg;
      pn = pp;
      for (int i = d; i < 32; i++) begin
        gn[i] = gg[i] | (pp[i] & gg[i - d]);
        pn[i] = pp[i] & pp[i - d];
      end
      gg = gn;
      pp = pn;
    end
    r[0] = p[0] ^ cin;
    for (int i = 1; i < 32; i++) r[i] = p[i] ^ gg[i - 1];
    r[32] = gg[31];
    return r;
  endfunction

  // a >= b (unsigned) via a log-depth (gt, eq) reduction tree
  function automatic logic ge32(input logic [31:0] a, input logic [31:0] b);
    logic [31:0] gt, eq;
    gt = a & ~b;
    eq = ~(a ^ b);
    for (int s = 1; s < 32; s = s << 1) begin
      for (int i = 0; i < 32; i = i + 2 * s) begin
        gt[i] = gt[i + s] | (eq[i + s] & gt[i]);
        eq[i] = eq[i + s] & eq[i];
      end
    end
    return gt[0] | eq[0];
  endfunction
endpackage : cm1_fab_arith_pkg

// ============================================================================
// Wave 2C: 4-stage pipelined IEEE-754 FTZ + RTNE adder (bit-exact retiming of
// cm1_bf16_add / cm1_fp32_add above; those combinational modules remain the EQY /
// formal reference).  Instantiated with FRAC=7 (BF16) and FRAC=23 (FP32).
//
//   S1: unpack, exponent/magnitude compare, swap, ediff, special-value resolution
//   S2: alignment barrel shift + sticky
//   S3: effective add / subtract
//   S4: leading-zero count
//   S5: normalize shift, (g, r, s) extraction, exponent adjust
//   S6 (combinational, drives the consumer's output register): round + pack
//
// Latency: 5 clock edges from {a, b} to the S5 registers; `sum_c` is the
// combinational round/pack of the S5 registers (consumer registers it => 6 edges).
// `force_sp`/`force_val` inject an already-final result through the special channel
// (used for the exact INT32 sum riding the FP32 pipe at zero extra registers).
// ============================================================================
module cm1_fp_add_pipe
  import cm1_fab_arith_pkg::*;
#(
  parameter int FRAC = 23,
  parameter int TOT  = FRAC + 9
) (
  input  logic           clk,
  input  logic [TOT-1:0] a,
  input  logic [TOT-1:0] b,
  input  logic           force_sp,
  input  logic [TOT-1:0] force_val,
  output logic [TOT-1:0] sum_c
);
  localparam int MW  = FRAC + 1;
  localparam int EXT = FRAC + 4;
  localparam int MAG = EXT + 1;
  localparam int SHW = $clog2(EXT + 1);

  // ---------------- S1 combinational ----------------
  logic           c1_sp_v;
  logic [TOT-1:0] c1_sp_val;
  logic           c1_s_big, c1_eff_sub;
  logic [7:0]     c1_e_big, c1_ediff;
  logic [MW-1:0]  c1_m_big, c1_m_sml;

  always_comb begin
    logic        sa, sb, a_zero, b_zero, a_inf, b_inf, a_nan, b_nan, a_ge_b;
    logic [7:0]  ea, eb;
    logic [FRAC-1:0] fa, fb;
    sa = a[TOT-1]; ea = a[TOT-2:FRAC]; fa = a[FRAC-1:0];
    sb = b[TOT-1]; eb = b[TOT-2:FRAC]; fb = b[FRAC-1:0];
    a_zero = (ea == 8'h00);
    b_zero = (eb == 8'h00);
    a_inf  = (ea == 8'hFF) && (fa == '0);
    b_inf  = (eb == 8'hFF) && (fb == '0);
    a_nan  = (ea == 8'hFF) && (fa != '0);
    b_nan  = (eb == 8'hFF) && (fb != '0);
    a_ge_b = ge32(32'(a[TOT-2:0]), 32'(b[TOT-2:0]));

    c1_s_big   = a_ge_b ? sa : sb;
    c1_e_big   = a_ge_b ? ea : eb;
    c1_m_big   = a_ge_b ? {1'b1, fa} : {1'b1, fb};
    c1_m_sml   = a_ge_b ? {1'b1, fb} : {1'b1, fa};
    c1_eff_sub = sa ^ sb;
    c1_ediff   = a_ge_b ? (ea - eb) : (eb - ea);   // both differences in parallel with the compare

    c1_sp_v   = 1'b1;
    c1_sp_val = '0;
    if (a_nan || b_nan || (a_inf && b_inf && (sa != sb))) begin
      c1_sp_val = {1'b0, 8'hFF, 1'b1, {(FRAC-1){1'b0}}};
    end else if (a_inf) begin
      c1_sp_val = {sa, 8'hFF, {FRAC{1'b0}}};
    end else if (b_inf) begin
      c1_sp_val = {sb, 8'hFF, {FRAC{1'b0}}};
    end else if (a_zero && b_zero) begin
      c1_sp_val = {(sa & sb), {(TOT-1){1'b0}}};
    end else if (a_zero) begin
      c1_sp_val = b;
    end else if (b_zero) begin
      c1_sp_val = a;
    end else begin
      c1_sp_v = 1'b0;
    end
  end

  logic           r1_sp_v, r1_s_big, r1_eff_sub, r1_force;
  logic [TOT-1:0] r1_sp_val, r1_force_val;
  logic [7:0]     r1_e_big, r1_ediff;
  logic [MW-1:0]  r1_m_big, r1_m_sml;
  always_ff @(posedge clk) begin
    r1_sp_v    <= c1_sp_v;
    r1_sp_val  <= c1_sp_val;
    r1_force     <= force_sp;
    r1_force_val <= force_val;
    r1_s_big   <= c1_s_big;
    r1_e_big   <= c1_e_big;
    r1_eff_sub <= c1_eff_sub;
    r1_ediff   <= c1_ediff;
    r1_m_big   <= c1_m_big;
    r1_m_sml   <= c1_m_sml;
  end

  // ---------------- S2 combinational: align ----------------
  logic [EXT-1:0] c2_sml_ext;
  logic           c2_sticky;
  always_comb begin
    logic [2*EXT-1:0] shifted_pair;
    shifted_pair = {r1_m_sml, {(EXT+3){1'b0}}} >> r1_ediff[SHW-1:0];
    if (r1_ediff >= 8'(EXT)) begin
      c2_sml_ext = '0;
      c2_sticky  = 1'b1;
    end else begin
      c2_sml_ext = shifted_pair[2*EXT-1:EXT];
      c2_sticky  = |shifted_pair[EXT-1:0];
    end
  end

  logic           r2_sp_v, r2_s_big, r2_eff_sub, r2_sticky;
  logic [TOT-1:0] r2_sp_val;
  logic [7:0]     r2_e_big;
  logic [MW-1:0]  r2_m_big;
  logic [EXT-1:0] r2_sml_ext;
  always_ff @(posedge clk) begin
    r2_sp_v    <= r1_sp_v | r1_force;
    r2_sp_val  <= r1_force ? r1_force_val : r1_sp_val;
    r2_s_big   <= r1_s_big;
    r2_e_big   <= r1_e_big;
    r2_eff_sub <= r1_eff_sub;
    r2_m_big   <= r1_m_big;
    r2_sml_ext <= c2_sml_ext;
    r2_sticky  <= c2_sticky;
  end

  // ---------------- S3 combinational: add / subtract (log-depth carry network) ----------------
  // a - b - sticky = a + ~b + ~sticky  (all within MAG bits)
  logic [MAG-1:0] c3_mag;
  always_comb begin
    logic [31:0] xa, xb;
    logic [31:0] mask;
    mask = 32'((64'd1 << MAG) - 64'd1);
    xa   = 32'({1'b0, r2_m_big, 3'b000});
    xb   = r2_eff_sub ? (~32'({1'b0, r2_sml_ext}) & mask) : 32'({1'b0, r2_sml_ext});
    c3_mag = ks_add32(xa, xb, r2_eff_sub & ~r2_sticky) [MAG-1:0];
  end

  logic           r3_sp_v, r3_s_big, r3_eff_sub, r3_sticky;
  logic [TOT-1:0] r3_sp_val;
  logic [7:0]     r3_e_big;
  logic [MAG-1:0] r3_mag;
  always_ff @(posedge clk) begin
    r3_sp_v    <= r2_sp_v;
    r3_sp_val  <= r2_sp_val;
    r3_s_big   <= r2_s_big;
    r3_e_big   <= r2_e_big;
    r3_eff_sub <= r2_eff_sub;
    r3_sticky  <= r2_sticky;
    r3_mag     <= c3_mag;
  end

  // ---------------- S4 combinational: leading-zero count ----------------
  logic [SHW-1:0] c4_lzc;
  logic           c4_zero;
  always_comb begin
    c4_lzc = SHW'(EXT);
    for (int k = 0; k < EXT; k++) begin
      if (r3_mag[k]) c4_lzc = SHW'(EXT - 1 - k);
    end
    c4_zero = (r3_mag == '0) && !r3_sticky;
  end

  logic           r4_sp_v, r4_s_big, r4_eff_sub, r4_sticky, r4_zero;
  logic [TOT-1:0] r4_sp_val;
  logic [7:0]     r4_e_big;
  logic [MAG-1:0] r4_mag;
  logic [SHW-1:0] r4_lzc;
  always_ff @(posedge clk) begin
    r4_sp_v    <= r3_sp_v;
    r4_sp_val  <= r3_sp_val;
    r4_s_big   <= r3_s_big;
    r4_eff_sub <= r3_eff_sub;
    r4_sticky  <= r3_sticky;
    r4_e_big   <= r3_e_big;
    r4_mag     <= r3_mag;
    r4_lzc     <= c4_lzc;
    r4_zero    <= c4_zero;
  end

  // ---------------- S5 combinational: normalize shift + (g, r, s) extraction ----------------
  logic [MW-1:0]     c5_mant_pre;
  logic              c5_g, c5_r, c5_s;
  logic signed [9:0] c5_exp_adj;
  always_comb begin
    logic [EXT-1:0] norm_sig;
    norm_sig = r4_mag[EXT-1:0] << r4_lzc;
    if (r4_mag[EXT]) begin
      c5_exp_adj  = $signed({2'b00, r4_e_big}) + 10'sd1;
      c5_mant_pre = r4_mag[EXT:4];
      c5_g        = r4_mag[3];
      c5_r        = r4_mag[2];
      c5_s        = (|r4_mag[1:0]) | r4_sticky;
    end else begin
      c5_exp_adj  = $signed({2'b00, r4_e_big}) - $signed(10'(r4_lzc));
      c5_mant_pre = norm_sig[EXT-1:3];
      c5_g        = norm_sig[2];
      c5_r        = norm_sig[1];
      c5_s        = norm_sig[0] | (r4_eff_sub ? 1'b0 : r4_sticky);
    end
  end

  logic              r5_sp_v, r5_s_big, r5_g, r5_r, r5_s, r5_zero;
  logic [TOT-1:0]    r5_sp_val;
  logic [MW-1:0]     r5_mant_pre;
  logic signed [9:0] r5_exp_adj;
  always_ff @(posedge clk) begin
    r5_sp_v     <= r4_sp_v;
    r5_sp_val   <= r4_sp_val;
    r5_s_big    <= r4_s_big;
    r5_zero     <= r4_zero;
    r5_g        <= c5_g;
    r5_r        <= c5_r;
    r5_s        <= c5_s;
    r5_mant_pre <= c5_mant_pre;
    r5_exp_adj  <= c5_exp_adj;
  end

  // ---------------- S6 combinational: round + pack (consumer registers sum_c) ----------------
  // The mantissa incrementer (prefix AND), exponent +1 and under/overflow range checks are
  // evaluated in parallel and selected by the mantissa carry-out (carry => mantissa was
  // all-ones => rounded fraction is 0).
  always_comb begin
    logic              round_up, carry, under, over;
    logic [FRAC-1:0]   mant_rnd;
    logic [7:0]        exp_p1, exp_fin;
    round_up = r5_g && (r5_r || r5_s || r5_mant_pre[0]);
    for (int i = 0; i < FRAC; i++) begin
      logic ones_below;
      ones_below = 1'b1;
      for (int j = 0; j < i; j++) ones_below = ones_below & r5_mant_pre[j];
      mant_rnd[i] = r5_mant_pre[i] ^ (round_up & ones_below);
    end
    carry   = round_up && (&r5_mant_pre);
    exp_p1  = r5_exp_adj[7:0] + 8'd1;
    exp_fin = carry ? exp_p1 : r5_exp_adj[7:0];
    under   = carry ? (r5_exp_adj <= -10'sd1) : (r5_exp_adj <= 10'sd0);
    over    = carry ? (r5_exp_adj >= 10'sd254) : (r5_exp_adj >= 10'sd255);
    if (r5_sp_v) begin
      sum_c = r5_sp_val;
    end else if (r5_zero) begin
      sum_c = '0;
    end else if (under) begin
      sum_c = {r5_s_big, {(TOT-1){1'b0}}};
    end else if (over) begin
      sum_c = {r5_s_big, 8'hFF, {FRAC{1'b0}}};
    end else begin
      sum_c = {r5_s_big, exp_fin, (carry ? {FRAC{1'b0}} : mant_rnd)};
    end
  end
endmodule : cm1_fp_add_pipe
/* verilator lint_on DECLFILENAME */


// ============================================================================
// tt_noc_router — Wave 2C timing-closed micro-architecture
//
//  Plane A (48b, deterministic):
//    * GCL entry for the CURRENT slot is PREFETCHED into a decoded one-hot register
//      (gcl_q) one cycle ahead with a write-bypass: behaviour is identical to reading
//      gcl_mem[slot_cnt] combinationally, but the 64:1 read mux + decode are off the
//      crossbar path.
//    * ICE_OP_PASS path: one-hot AND-OR crossbar -> registered output: EXACT 1 cycle
//      per hop, zero arbitration, zero queues (unchanged contract).
//    * Inline ICE ALU is pipelined with a FIXED latency of ICE_LAT = 6 cycles for every
//      op (BF16 / FP32 / INT32): operands are sampled at slot t (S0 register), the result
//      appears on the GCL-selected destination port at slot t + ICE_LAT. A "non-conflicting
//      GCL" must therefore reserve the destination port at slot t + ICE_LAT (compile-time
//      schedule constraint, exactly like any other TSN gate-control entry). At that slot
//      the ICE result has priority over the PASS crossbar source of that port.
//    * mode_dynamic (MoE fallback): at launch time it suppresses new ICE launches; at the
//      output stage it has priority over everything (in-flight ICE results landing during
//      a dynamic window are dropped; assert mode_dynamic only after the ICE pipe drained).
//
//  Plane B (16b, credit wormhole XY DOR): cycle-exact to the Wave 2A behaviour, but
//    * the XY route is computed ONCE at FIFO push (stored one-hot beside each flit),
//    * the wormhole lock / owner / RR state is one-hot / thermometer coded,
//    * the arbiter is a masked fixed-priority pair (2 priority encoders) instead of a
//      rotating scan, and the debug grant matrix / turn-error flags are registered.
// ============================================================================
module tt_noc_router
  import pkg_cm1_types::*;
  import cm1_fab_arith_pkg::*;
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

  // Observability ports for formal verification & telemetry (all REGISTERED, i.e.
  // they show the grants / credit state that produced the pb_out_* of the same edge)
  output logic [NOC_PORTS-1:0][2:0]               pb_cred_cnt_dbg,
  output logic [NOC_PORTS-1:0][2:0]               pb_occ_dbg,          // FIFO occupancy (0..4)
  output logic [NOC_PORTS-1:0][NOC_PORTS-1:0]     pb_gnt_matrix_dbg,   // [o][i], registered
  output logic [NOC_PORTS-1:0]                    pb_turn_err_dbg      // registered
);

  localparam int ICE_LAT = 6;   // cycles from GCL slot to ICE result on the output port

  // Port indices (one-hot positions)
  localparam int P_LOCAL = 0;
  localparam int P_NORTH = 1;
  localparam int P_EAST  = 2;
  localparam int P_SOUTH = 3;
  localparam int P_WEST  = 4;

  // ==========================================================================
  // 1. Plane B: 4-deep shift-register input FIFOs + XY DOR + RR arbiter + credits
  //    (cycle-exact to the Wave 2A behaviour, restructured for 1.5 GHz)
  //      * head request one-hot (rq_q) and output "ok" bits (ok_q = credit & wormhole
  //        allow) are REGISTERED next-state functions -> request = AND2 of two flops
  //      * log-depth masked round-robin arbiter (parallel prefix, no serial chain)
  // ==========================================================================
  logic [NOC_PLANE_B_W-1:0]  pb_fifo_mem [0:NOC_PORTS-1][0:NOC_PB_FIFO_D-1];   // [i][0] = head
  logic [NOC_PORTS-1:0]      pb_rt_mem   [0:NOC_PORTS-1][0:NOC_PB_FIFO_D-1];   // one-hot XY route
  logic [2:0]                pb_occ      [0:NOC_PORTS-1];
  logic [NOC_PORTS-1:0]      pb_ne_q;                                           // occ != 0 (registered)
  logic [2:0]                pb_cred     [0:NOC_PORTS-1];

  logic [NOC_PORTS-1:0]      pb_rq_q        [0:NOC_PORTS-1];   // [i] head request one-hot (0 if empty)
  logic [NOC_PORTS-1:0]      pb_ok_q        [0:NOC_PORTS-1];   // [o][i] = cred_nz[o] & allow[o][i]
  logic [NOC_PORTS-1:0]      pb_allow_q     [0:NOC_PORTS-1];   // [o] all-ones unlocked / one-hot owner
  logic [NOC_PORTS-1:0]      pb_in_route_oh [0:NOC_PORTS-1];   // [i] one-hot cached route
  logic [NOC_PORTS-1:0]      pb_in_active;
  logic [NOC_PORTS-1:0]      pb_rr_mask     [0:NOC_PORTS-1];   // [o] thermometer: bit i = (i >= ptr)

  always_comb begin
    for (int o = 0; o < NOC_PORTS; o++) pb_cred_cnt_dbg[o] = pb_cred[o];
    for (int i = 0; i < NOC_PORTS; i++) pb_occ_dbg[i]      = pb_occ[i];
  end

  // XY Dimension-Order Routing with structural Y->X turn prohibition -> one-hot
  function automatic logic [NOC_PORTS-1:0] xy_route_oh(
    input int         in_p,
    input logic [3:0] dx,
    input logic [3:0] dy,
    input logic [3:0] mx,
    input logic [3:0] my
  );
    logic [NOC_PORTS-1:0] r;
    r = '0;
    if (in_p != P_NORTH && in_p != P_SOUTH) begin
      if (dx > mx)      r[P_EAST]  = 1'b1;
      else if (dx < mx) r[P_WEST]  = 1'b1;
      else if (dy > my) r[P_NORTH] = 1'b1;
      else if (dy < my) r[P_SOUTH] = 1'b1;
      else              r[P_LOCAL] = 1'b1;
    end else begin
      // Strictly prohibit Y->X turns (N/S inputs can only exit N/S/Local)
      if (dy > my)      r[P_NORTH] = 1'b1;
      else if (dy < my) r[P_SOUTH] = 1'b1;
      else              r[P_LOCAL] = 1'b1;
    end
    return r;
  endfunction

  logic [NOC_PORTS-1:0][NOC_PLANE_B_W-1:0] pb_fifo_head;
  logic [NOC_PORTS-1:0]                    pb_req    [0:NOC_PORTS-1];  // [o][i]
  logic [NOC_PORTS-1:0]                    pb_gnt    [0:NOC_PORTS-1];  // [o][i]
  logic [NOC_PORTS-1:0]                    pb_gnt_any;
  logic [NOC_PORTS-1:0][NOC_PORTS-1:0]     pb_gnt_q;     // registered grants [o][i]
  assign pb_gnt_matrix_dbg = pb_gnt_q;
  logic [NOC_PORTS-1:0]                    pb_in_pop;
  logic [NOC_PORTS-1:0][NOC_PLANE_B_W-1:0] pb_send_flit;                // [o]
  logic [NOC_PORTS-1:0]                    pb_head_is_head, pb_head_is_tail;

  always_comb begin
    for (int i = 0; i < NOC_PORTS; i++) begin
      pb_fifo_head[i]    = pb_fifo_mem[i][0];
      pb_head_is_head[i] = pb_fifo_mem[i][0][15];
      pb_head_is_tail[i] = pb_fifo_mem[i][0][14];
    end

    // Request matrix: registered head request AND registered (credit & allow)
    for (int o = 0; o < NOC_PORTS; o++) begin
      for (int i = 0; i < NOC_PORTS; i++) begin
        pb_req[o][i] = pb_rq_q[i][o] & pb_ok_q[o][i];
      end
    end

    // Masked round-robin arbiter per output: two parallel-prefix fixed-priority picks
    pb_in_pop = '0;
    for (int o = 0; o < NOC_PORTS; o++) begin
      logic [NOC_PORTS-1:0] masked, gm, gu;
      logic                 any_m, below_m, below_u;
      masked  = pb_req[o] & pb_rr_mask[o];
      any_m   = |masked;
      below_m = 1'b0;
      below_u = 1'b0;
      for (int i = 0; i < NOC_PORTS; i++) begin
        gm[i]   = masked[i]    & ~below_m;
        gu[i]   = pb_req[o][i] & ~below_u;
        below_m = below_m | masked[i];
        below_u = below_u | pb_req[o][i];
      end
      pb_gnt[o]     = any_m ? gm : gu;
      pb_gnt_any[o] = below_u;           // |req
      pb_in_pop     = pb_in_pop | pb_gnt[o];

      pb_send_flit[o] = '0;
      for (int i = 0; i < NOC_PORTS; i++) begin
        pb_send_flit[o] = pb_send_flit[o] | ({NOC_PLANE_B_W{pb_gnt[o][i]}} & pb_fifo_head[i]);
      end
    end
  end

  // Plane B sequential update
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      pb_out_valid      <= '0;
      pb_out_flit       <= '0;
      pb_credit_out     <= '0;
      pb_in_active      <= '0;
      pb_ne_q           <= '0;
      pb_gnt_q          <= '0;
      pb_turn_err_dbg   <= '0;
      for (int p = 0; p < NOC_PORTS; p++) begin
        pb_occ[p]          <= 3'd0;
        pb_cred[p]         <= 3'(NOC_PB_FIFO_D);
        pb_allow_q[p]      <= '1;
        pb_ok_q[p]         <= '1;
        pb_rq_q[p]         <= '0;
        pb_in_route_oh[p]  <= '0;
        pb_rr_mask[p]      <= '1;
      end
    end else begin
      // ---- input FIFO bookkeeping (shift register: head always at index 0) ----
      for (int i = 0; i < NOC_PORTS; i++) begin
        logic                 do_push, do_pop, ne_pop, ne_nopop;
        logic                 act_pop;
        logic [NOC_PORTS-1:0] route_in, route_pop, rt_pop, rt_nopop, tgt_pop, tgt_nopop;
        do_push  = pb_in_valid[i] && (pb_occ[i] < 3'(NOC_PB_FIFO_D));
        do_pop   = pb_in_pop[i];
        route_in = xy_route_oh(i, pb_in_flit[i][13:10], pb_in_flit[i][9:6], my_x, my_y);

        // wormhole route cache update on pop
        if (do_pop) begin
          if (pb_head_is_tail[i]) begin
            pb_in_active[i] <= 1'b0;
          end else if (pb_head_is_head[i]) begin
            pb_in_active[i]   <= 1'b1;
            pb_in_route_oh[i] <= pb_rq_q[i];
          end
        end

        case ({do_push, do_pop})
          2'b10:   pb_occ[i] <= pb_occ[i] + 3'd1;
          2'b01:   pb_occ[i] <= pb_occ[i] - 3'd1;
          default: pb_occ[i] <= pb_occ[i];
        endcase
        ne_nopop = (pb_occ[i] != 3'd0) | do_push;
        ne_pop   = (pb_occ[i] >= 3'd2) | ((pb_occ[i] == 3'd1) & do_push);
        pb_ne_q[i] <= do_pop ? ne_pop : ne_nopop;

        // next head request (both pop / no-pop alternatives precomputed, pop selects last)
        rt_nopop  = (pb_occ[i] != 3'd0) ? pb_rt_mem[i][0] : route_in;
        tgt_nopop = pb_in_active[i] ? pb_in_route_oh[i] : rt_nopop;
        act_pop   = pb_head_is_tail[i] ? 1'b0 : (pb_head_is_head[i] ? 1'b1 : pb_in_active[i]);
        route_pop = (pb_head_is_head[i] & ~pb_head_is_tail[i]) ? pb_rq_q[i] : pb_in_route_oh[i];
        rt_pop    = (pb_occ[i] >= 3'd2) ? pb_rt_mem[i][1] : route_in;
        tgt_pop   = act_pop ? route_pop : rt_pop;
        pb_rq_q[i] <= do_pop ? (ne_pop ? tgt_pop : '0) : (ne_nopop ? tgt_nopop : '0);

        pb_credit_out[i] <= do_pop;

        // Registered debug: Y-axis head flit whose dst_x != my_x (illegal XY turn request)
        pb_turn_err_dbg[i] <= pb_ne_q[i] && pb_head_is_head[i] &&
                              ((i == P_NORTH) || (i == P_SOUTH)) &&
                              (pb_fifo_head[i][13:10] != my_x);
      end

      // ---- output register, allow vector, RR pointer, and credits ----
      for (int o = 0; o < NOC_PORTS; o++) begin
        logic do_send, send_tail, send_head, cin, nz_next;
        logic [2:0]           cred_send, cred_nosend;
        logic [NOC_PORTS-1:0] allow_next;
        do_send   = pb_gnt_any[o];
        send_tail = |(pb_gnt[o] & pb_head_is_tail);
        send_head = |(pb_gnt[o] & pb_head_is_head);
        cin       = pb_credit_in[o];
        pb_out_valid[o]      <= do_send;
        pb_out_flit[o]       <= pb_send_flit[o];   // zero when no grant
        pb_gnt_q[o]          <= pb_gnt[o];

        if (do_send) begin
          // thermometer pointer: ptr = (winner + 1) % 5
          for (int i = 0; i < NOC_PORTS; i++) begin
            logic below;
            below = 1'b0;
            for (int j = 0; j < i; j++) below = below | pb_gnt[o][j];
            pb_rr_mask[o][i] <= below | pb_gnt[o][NOC_PORTS-1];
          end
        end

        // wormhole allow vector
        if (do_send && send_tail)      allow_next = '1;
        else if (do_send && send_head) allow_next = pb_gnt[o];
        else                           allow_next = pb_allow_q[o];
        pb_allow_q[o] <= allow_next;

        // credit counter (0..4) and its non-zero flag folded into ok_q
        cred_send   = cin ? pb_cred[o] : (pb_cred[o] - 3'd1);
        cred_nosend = (cin && (pb_cred[o] < 3'(NOC_PB_FIFO_D))) ? (pb_cred[o] + 3'd1) : pb_cred[o];
        pb_cred[o]  <= do_send ? cred_send : cred_nosend;
        nz_next      = do_send ? (cred_send != 3'd0) : (cred_nosend != 3'd0);
        pb_ok_q[o]  <= {NOC_PORTS{nz_next}} & allow_next;
      end
    end
  end

  // FIFO storage (no reset: entries are only observed while occupied)
  always_ff @(posedge clk) begin
    for (int i = 0; i < NOC_PORTS; i++) begin
      logic                 do_push, do_pop;
      logic [NOC_PORTS-1:0] route_in;
      do_push  = pb_in_valid[i] && (pb_occ[i] < 3'(NOC_PB_FIFO_D));
      do_pop   = pb_in_pop[i];
      route_in = xy_route_oh(i, pb_in_flit[i][13:10], pb_in_flit[i][9:6], my_x, my_y);
      for (int k = 0; k < NOC_PB_FIFO_D; k++) begin
        logic hit_nopop, hit_pop;
        hit_nopop = do_push && (pb_occ[i] == 3'(k));
        hit_pop   = do_push && (pb_occ[i] == 3'(k + 1));
        if (do_pop) begin
          if (hit_pop) begin
            pb_fifo_mem[i][k] <= pb_in_flit[i];
            pb_rt_mem[i][k]   <= route_in;
          end else if (k < NOC_PB_FIFO_D - 1) begin
            pb_fifo_mem[i][k] <= pb_fifo_mem[i][(k + 1) % NOC_PB_FIFO_D];
            pb_rt_mem[i][k]   <= pb_rt_mem[i][(k + 1) % NOC_PB_FIFO_D];
          end
        end else if (hit_nopop) begin
          pb_fifo_mem[i][k] <= pb_in_flit[i];
          pb_rt_mem[i][k]   <= route_in;
        end
      end
    end
  end

  // ==========================================================================
  // 2. Plane A: GCL prefetch + one-hot crossbar + pipelined inline ICE
  // ==========================================================================
  logic [15:0] gcl_mem [0:NOC_GCL_DEPTH-1];
  logic [5:0]  slot_cnt_q;
  assign slot_cnt_out = slot_cnt_q;

  // Decoded GCL entry (one-hot): which source feeds each output; ICE controls
  typedef struct packed {
    logic [NOC_PORTS-1:0][NOC_PORTS-1:0] sel;       // [o][s]
    logic [1:0]                          ice_op;
    logic [NOC_PORTS-1:0]                ice_rem;   // one-hot remote port (1..4)
    logic [NOC_PORTS-1:0]                ice_dst;   // one-hot destination port
  } gcl_dec_t;

  function automatic int non_self(input int out_p, input int code);
    return (code < out_p) ? code : (code + 1);
  endfunction

  function automatic gcl_dec_t gcl_decode(input logic [15:0] w);
    gcl_dec_t d;
    int       rem;
    d = '0;
    for (int o = 0; o < NOC_PORTS; o++) begin
      d.sel[o][non_self(o, int'(w[o*2 +: 2]))] = 1'b1;
    end
    d.ice_op = w[11:10];
    rem      = 1 + int'(w[13:12]);
    d.ice_rem[rem] = 1'b1;
    d.ice_dst[non_self(rem, int'(w[15:14]))] = 1'b1;
    return d;
  endfunction

  logic [5:0] slot_nxt;
  always_comb begin
    if (slot_sync_rst)    slot_nxt = 6'd0;
    else if (pa_run_en)   slot_nxt = slot_cnt_q + 6'd1;
    else                  slot_nxt = slot_cnt_q;
  end

  gcl_dec_t gcl_q;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      slot_cnt_q <= 6'd0;
      gcl_q      <= gcl_decode(16'd0);
      for (int s = 0; s < NOC_GCL_DEPTH; s++) begin
        gcl_mem[s] <= 16'd0;
      end
    end else begin
      if (gcl_wr_en) begin
        gcl_mem[gcl_wr_addr] <= gcl_wr_data;
      end
      slot_cnt_q <= slot_nxt;
      gcl_q      <= gcl_decode((gcl_wr_en && (gcl_wr_addr == slot_nxt)) ? gcl_wr_data
                                                                       : gcl_mem[slot_nxt]);
    end
  end

  // ---- PASS crossbar (one-hot AND-OR, data gated by source valid) ----
  logic [NOC_PORTS-1:0]                    xb_valid;
  logic [NOC_PORTS-1:0][NOC_PLANE_A_W-1:0] xb_data;
  always_comb begin
    for (int o = 0; o < NOC_PORTS; o++) begin
      xb_valid[o] = 1'b0;
      xb_data[o]  = '0;
      for (int s = 0; s < NOC_PORTS; s++) begin
        xb_valid[o] = xb_valid[o] | (gcl_q.sel[o][s] & pa_in_valid[s]);
        xb_data[o]  = xb_data[o]  | ({NOC_PLANE_A_W{gcl_q.sel[o][s] & pa_in_valid[s]}} & pa_in_data[s]);
      end
    end
  end

  // ---- ICE S0: operand select + capture ----
  logic        ice_launch_c, ice_v_c;
  logic [31:0] ice_b_c;
  always_comb begin
    ice_launch_c = (gcl_q.ice_op != 2'(ICE_OP_PASS)) && !mode_dynamic;
    ice_b_c      = '0;
    ice_v_c      = 1'b0;
    for (int s = 1; s < NOC_PORTS; s++) begin
      ice_b_c = ice_b_c | ({32{gcl_q.ice_rem[s]}} & pa_in_data[s][31:0]);
      ice_v_c = ice_v_c | (gcl_q.ice_rem[s] & pa_in_valid[s]);
    end
    ice_v_c = ice_v_c & pa_in_valid[0];
  end

  // Control chain ice_*_q[0..ICE_LAT-1] = S0..S5 ; data operands only at S0
  logic [ICE_LAT-1:0]        ice_launch_q, ice_v_q;
  logic [1:0]                ice_op_q   [0:ICE_LAT-1];
  logic [NOC_PORTS-1:0]      ice_dst_q  [0:ICE_LAT-1];
  logic [15:0]               ice_meta_q [0:ICE_LAT-1];
  logic [31:0]               ice_a_q, ice_b_q;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      ice_launch_q <= '0;
      ice_v_q      <= '0;
    end else begin
      ice_launch_q <= {ice_launch_q[ICE_LAT-2:0], ice_launch_c};
      ice_v_q      <= {ice_v_q[ICE_LAT-2:0], ice_v_c};
    end
    ice_op_q[0]   <= gcl_q.ice_op;
    ice_dst_q[0]  <= gcl_q.ice_dst;
    ice_meta_q[0] <= pa_in_data[0][47:32];
    ice_a_q       <= pa_in_data[0][31:0];
    ice_b_q       <= ice_b_c;
    for (int k = 1; k < ICE_LAT; k++) begin
      ice_op_q[k]   <= ice_op_q[k-1];
      ice_dst_q[k]  <= ice_dst_q[k-1];
      ice_meta_q[k] <= ice_meta_q[k-1];
    end
  end

  // ---- ICE S1..S4 + S5 (comb): three pipelined adders ----
  logic [15:0] ice_bf16_lo_c, ice_bf16_hi_c;
  logic [31:0] ice_fp32_c;

  cm1_fp_add_pipe #(.FRAC(7)) u_ice_bf16_lo (
    .clk (clk), .a (ice_a_q[15:0]), .b (ice_b_q[15:0]),
    .force_sp (1'b0), .force_val (16'd0), .sum_c (ice_bf16_lo_c)
  );
  cm1_fp_add_pipe #(.FRAC(7)) u_ice_bf16_hi (
    .clk (clk), .a (ice_a_q[31:16]), .b (ice_b_q[31:16]),
    .force_sp (1'b0), .force_val (16'd0), .sum_c (ice_bf16_hi_c)
  );
  // FP32 pipe also carries the exact INT32 sum through its special-value channel
  cm1_fp_add_pipe #(.FRAC(23)) u_ice_fp32 (
    .clk (clk), .a (ice_a_q), .b (ice_b_q),
    .force_sp (ice_op_q[0] == 2'(ICE_OP_ADD_INT32)),
    .force_val (ks_add32(ice_a_q, ice_b_q, 1'b0) [31:0]),
    .sum_c (ice_fp32_c)
  );

  logic [NOC_PLANE_A_W-1:0] ice_res_c;
  always_comb begin
    if (ice_op_q[ICE_LAT-1] == 2'(ICE_OP_ADD_BF16)) begin
      ice_res_c = {ice_meta_q[ICE_LAT-1], ice_bf16_hi_c, ice_bf16_lo_c};
    end else begin
      ice_res_c = {ice_meta_q[ICE_LAT-1], ice_fp32_c};
    end
  end

  // ---- Output merge: dynamic mirror > ICE result > PASS crossbar ----
  logic [NOC_PORTS-1:0]                    pa_next_valid;
  logic [NOC_PORTS-1:0][NOC_PLANE_A_W-1:0] pa_next_data;
  always_comb begin
    for (int o = 0; o < NOC_PORTS; o++) begin
      logic [NOC_PLANE_A_W-1:0] dyn_data;
      dyn_data = '0;
      for (int i = 0; i < NOC_PORTS; i++) begin
        dyn_data = dyn_data | ({NOC_PLANE_A_W{pb_gnt_q[o][i]}} & pa_in_data[i]);
      end
      if (mode_dynamic) begin
        // Dynamic MoE All-to-All fallback: mirror Plane B's XY wormhole grant!
        pa_next_valid[o] = |pb_gnt_q[o];
        pa_next_data[o]  = dyn_data;
      end else if (ice_launch_q[ICE_LAT-1] && ice_dst_q[ICE_LAT-1][o]) begin
        pa_next_valid[o] = ice_v_q[ICE_LAT-1];
        pa_next_data[o]  = ice_v_q[ICE_LAT-1] ? ice_res_c : '0;
      end else begin
        pa_next_valid[o] = xb_valid[o];
        pa_next_data[o]  = xb_data[o];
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
