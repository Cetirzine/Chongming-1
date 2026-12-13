// ============================================================================
// Chongming-1 (CM1-DUV) — cm1_fp32_add_pipe: 6-stage II=1 IEEE-754 FP32 adder
// Charter v0.1.0 | Wave 2C timing-closure rewrite | IEEE 1800-2017
//
// Bit-exact (RTNE, subnormals, Inf/NaN canonicalisation) to
// verif/golden/bit_exact_ops.py::fp32_add_bits.
//
// Pipeline (5 internal register stages + 1 combinational output stage that the
// CALLER registers => ADD_LATENCY = 6 cycles from operand-present to
// result-registered):
//   A1 (comb, from a,b)  : unpack, specials, KS magnitude compare/swap, exp diff
//   A2                   : align-right shifter + sticky
//   A3                   : 28-bit Kogge-Stone add/sub
//   A4                   : balanced LZC, clamped normalise shift, exponent pre-adjust
//   A5                   : normalise shift, g/rs, round-up / all-ones flags
//   A6 (comb, from s5)   : mantissa increment, exponent bump, pack, special override
// No resets on datapath registers (valid tracking lives in the caller).
// ============================================================================
// verilator lint_off UNUSEDSIGNAL
// (KW=40-bit padded arithmetic: upper bits are intentionally unused and pruned by synthesis)
module cm1_fp32_add_pipe
  import pkg_cm1_arith::*;
(
  input  logic        clk,
  input  logic [31:0] a,
  input  logic [31:0] b,
  output logic [31:0] y
);

  localparam logic [31:0] FP32_QNAN = 32'h7FC0_0000;

  // --------------------------------------------------------------------------
  // A1: unpack / compare / swap / exponent difference
  // --------------------------------------------------------------------------
  logic        c1_sbig, c1_eff_sub, c1_nan, c1_inf, c1_inf_sign, c1_zsign;
  logic [7:0]  c1_ebig, c1_diff;
  logic [23:0] c1_sigbig, c1_sigsml;

  always_comb begin
    logic        sa, sb, a_nan, b_nan, a_inf, b_inf, a_ge_b;
    logic [7:0]  ea, eb, exp_a, exp_b, d_ab, d_ba;
    logic [22:0] ma, mb;
    logic [23:0] sig_a, sig_b;
    logic [KW-1:0] t;

    sa = a[31]; ea = a[30:23]; ma = a[22:0];
    sb = b[31]; eb = b[30:23]; mb = b[22:0];

    a_nan = (ea == 8'hFF) && (ma != 23'd0);
    b_nan = (eb == 8'hFF) && (mb != 23'd0);
    a_inf = (ea == 8'hFF) && (ma == 23'd0);
    b_inf = (eb == 8'hFF) && (mb == 23'd0);

    exp_a = {ea[7:1], ea[0] | (ea == 8'd0)};
    sig_a = {(ea != 8'd0), ma};
    exp_b = {eb[7:1], eb[0] | (eb == 8'd0)};
    sig_b = {(eb != 8'd0), mb};

    a_ge_b = ge_u32({exp_a, sig_a}, {exp_b, sig_b});
    t      = ks_sub(KW'(exp_a), KW'(exp_b));
    d_ab   = t[7:0];
    t      = ks_sub(KW'(exp_b), KW'(exp_a));
    d_ba   = t[7:0];

    c1_nan      = a_nan | b_nan | (a_inf & b_inf & (sa ^ sb));
    c1_inf      = (a_inf | b_inf) & ~c1_nan;
    c1_inf_sign = a_inf ? sa : sb;
    c1_zsign    = (sa == sb) ? sa : 1'b0;
    c1_eff_sub  = sa ^ sb;

    c1_sbig   = a_ge_b ? sa : sb;
    c1_ebig   = a_ge_b ? exp_a : exp_b;
    c1_sigbig = a_ge_b ? sig_a : sig_b;
    c1_sigsml = a_ge_b ? sig_b : sig_a;
    c1_diff   = a_ge_b ? d_ab : d_ba;
  end

  logic        s1_sbig, s1_eff_sub, s1_nan, s1_inf, s1_inf_sign, s1_zsign;
  logic [7:0]  s1_ebig, s1_diff;
  logic [23:0] s1_sigbig, s1_sigsml;

  always_ff @(posedge clk) begin
    s1_sbig     <= c1_sbig;
    s1_eff_sub  <= c1_eff_sub;
    s1_nan      <= c1_nan;
    s1_inf      <= c1_inf;
    s1_inf_sign <= c1_inf_sign;
    s1_zsign    <= c1_zsign;
    s1_ebig     <= c1_ebig;
    s1_diff     <= c1_diff;
    s1_sigbig   <= c1_sigbig;
    s1_sigsml   <= c1_sigsml;
  end

  // --------------------------------------------------------------------------
  // A2: align-right shifter with sticky
  // --------------------------------------------------------------------------
  logic [26:0] c2_sml27;

  always_comb begin
    logic [26:0] sml_full, shifted, mask27;
    logic [4:0]  dsat;
    logic        sticky;

    sml_full = {s1_sigsml, 3'b000};
    dsat     = (s1_diff >= 8'd27) ? 5'd27 : s1_diff[4:0];
    shifted  = sml_full >> dsat;
    mask27   = (27'd1 << dsat) - 27'd1;   // dsat = 27 wraps to all-ones (intended)
    sticky   = |(sml_full & mask27);
    c2_sml27 = {shifted[26:1], shifted[0] | sticky};
  end

  logic        s2_sbig, s2_eff_sub, s2_nan, s2_inf, s2_inf_sign, s2_zsign;
  logic [7:0]  s2_ebig;
  logic [23:0] s2_sigbig;
  logic [26:0] s2_sml27;

  always_ff @(posedge clk) begin
    s2_sbig     <= s1_sbig;
    s2_eff_sub  <= s1_eff_sub;
    s2_nan      <= s1_nan;
    s2_inf      <= s1_inf;
    s2_inf_sign <= s1_inf_sign;
    s2_zsign    <= s1_zsign;
    s2_ebig     <= s1_ebig;
    s2_sigbig   <= s1_sigbig;
    s2_sml27    <= c2_sml27;
  end

  // --------------------------------------------------------------------------
  // A3: 28-bit Kogge-Stone add / subtract (|big| >= |small|)
  // --------------------------------------------------------------------------
  logic [27:0] c3_sum28;
  logic [4:0]  c3_em1;
  logic        c3_ebig_ge28;

  always_comb begin
    logic [KW-1:0] t;
    t        = ks_sum(KW'({1'b0, s2_sigbig, 3'b000}),
                      KW'({1'b0, s2_sml27} ^ {28{s2_eff_sub}}),
                      s2_eff_sub);
    c3_sum28 = t[27:0];
    c3_em1       = s2_ebig[4:0] - 5'd1;       // exponent budget for subnormal clamp
    c3_ebig_ge28 = (s2_ebig >= 8'd28);
  end

  logic        s3_sbig, s3_nan, s3_inf, s3_inf_sign, s3_zsign, s3_ebig_ge28;
  logic [7:0]  s3_ebig;
  logic [4:0]  s3_em1;
  logic [27:0] s3_sum28;

  always_ff @(posedge clk) begin
    s3_sbig      <= s2_sbig;
    s3_nan       <= s2_nan;
    s3_inf       <= s2_inf;
    s3_inf_sign  <= s2_inf_sign;
    s3_zsign     <= s2_zsign;
    s3_ebig      <= s2_ebig;
    s3_em1       <= c3_em1;
    s3_ebig_ge28 <= c3_ebig_ge28;
    s3_sum28     <= c3_sum28;
  end

  // --------------------------------------------------------------------------
  // A4: balanced LZC, clamped shift amount, pre-adjusted exponent
  // --------------------------------------------------------------------------
  logic [26:0] c4_x27;
  logic        c4_sx, c4_zero;
  logic [4:0]  c4_shamt;
  logic [8:0]  c4_nexp;

  always_comb begin
    logic        carry, az, lz_le_em1;
    logic [5:0]  lz6;
    logic [4:0]  lz;
    logic [8:0]  ebig9;
    logic [KW-1:0] t;

    carry   = s3_sum28[27];
    c4_zero = (s3_sum28 == 28'd0);

    lz6 = lzc64({s3_sum28[26:0], 37'h1F_FFFF_FFFF}, az);
    lz  = lz6[4:0];

    ebig9 = {1'b0, s3_ebig};
    // lz <= ebig-1  <=>  ebig > lz   (5-bit compare: lz <= em1)
    lz_le_em1 = ge_u9({4'd0, s3_em1}, {4'd0, lz});
    c4_x27 = carry ? s3_sum28[27:1] : s3_sum28[26:0];
    c4_sx  = carry & s3_sum28[0];

    t = ks_sub(KW'(ebig9), KW'({4'd0, lz}));
    if (carry) begin
      c4_shamt = 5'd0;
      t        = ks_sum(KW'(ebig9), KW'(0), 1'b1);
      c4_nexp  = t[8:0];
    end else if (s3_ebig_ge28 || lz_le_em1) begin
      c4_shamt = lz;
      c4_nexp  = t[8:0];
    end else begin
      c4_shamt = s3_em1;
      c4_nexp  = 9'd0;
    end
  end

  logic        s4_sbig, s4_nan, s4_inf, s4_inf_sign, s4_zsign, s4_zero, s4_sx;
  logic [26:0] s4_x27;
  logic [4:0]  s4_shamt;
  logic [8:0]  s4_nexp;

  always_ff @(posedge clk) begin
    s4_sbig     <= s3_sbig;
    s4_nan      <= s3_nan;
    s4_inf      <= s3_inf;
    s4_inf_sign <= s3_inf_sign;
    s4_zsign    <= s3_zsign;
    s4_zero     <= c4_zero;
    s4_sx       <= c4_sx;
    s4_x27      <= c4_x27;
    s4_shamt    <= c4_shamt;
    s4_nexp     <= c4_nexp;
  end

  // --------------------------------------------------------------------------
  // A5: normalise shift, g/rs, round-up and all-ones (mantissa carry) flags
  // --------------------------------------------------------------------------
  logic [22:0] c5_mant;
  logic        c5_ru, c5_carry;

  always_comb begin
    logic [26:0] shifted27;
    logic        g, rs;
    shifted27 = s4_x27 << s4_shamt;   // bit 26 is provably 0 here
    c5_mant   = shifted27[25:3];
    g         = shifted27[2];
    rs        = shifted27[1] | shifted27[0] | s4_sx;
    c5_ru     = g & (rs | c5_mant[0]);
    c5_carry  = c5_ru & (&c5_mant);
  end

  logic        s5_sbig, s5_nan, s5_inf, s5_inf_sign, s5_zsign, s5_zero, s5_ru, s5_carry;
  logic [22:0] s5_mant;
  logic [8:0]  s5_nexp;

  always_ff @(posedge clk) begin
    s5_sbig     <= s4_sbig;
    s5_nan      <= s4_nan;
    s5_inf      <= s4_inf;
    s5_inf_sign <= s4_inf_sign;
    s5_zsign    <= s4_zsign;
    s5_zero     <= s4_zero;
    s5_mant     <= c5_mant;
    s5_ru       <= c5_ru;
    s5_carry    <= c5_carry;
    s5_nexp     <= s4_nexp;
  end

  // --------------------------------------------------------------------------
  // A6 (combinational output): increment, exponent bump, pack, special override
  // --------------------------------------------------------------------------
  always_comb begin
    logic [22:0] mant_inc;
    logic [8:0]  exp_final;
    logic [KW-1:0] t;

    t         = ks_sum(KW'(s5_mant), KW'(0), s5_ru);
    mant_inc  = t[22:0];
    t         = ks_sum(KW'(s5_nexp), KW'(0), s5_carry);
    exp_final = t[8:0];

    if (s5_nan) begin
      y = FP32_QNAN;
    end else if (s5_inf) begin
      y = {s5_inf_sign, 8'hFF, 23'd0};
    end else if (s5_zero) begin
      y = {s5_zsign, 31'd0};
    end else if (exp_final >= 9'd255) begin
      y = {s5_sbig, 8'hFF, 23'd0};
    end else begin
      y = {s5_sbig, exp_final[7:0], mant_inc};
    end
  end

endmodule : cm1_fp32_add_pipe
