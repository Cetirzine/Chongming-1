// ============================================================================
// Chongming-1 (CM1-DUV) — Canonical k=32 Composable MX-BDPU Lane
// Charter v0.1.0 | IEEE 1800-2017 | Synthesizable for ASAP7 7nm @ 1.5 GHz
//
// Features:
//   - Composable sub-word multipliers (16x [4x 4bx4b] quads):
//       * FMT_BF16:       16 x 8bx8b composed products (0.5x MXFP8)
//       * FMT_MXFP8/6/4/W4A8: 32 x 4bx4b independent products (m01/m10 gated)
//   - 2:4 structured sparsity zero-skip gating (sp24_en & ~sp24_mask[i])
//   - 36-bit signed max-exponent-aligned CSA reduction tree:
//       1b sign + 6b carry/int guard + 29b aligned mantissa below e_max
//       (100% exact for MXFP4/MXFP6; +5 guard bits over FP32 for MXFP8/BF16;
//        provably overflow-free: |sum| < 2^34 < 2^35)
//   - Shared E8M0 scale combine (scale_a + scale_b - 254 + e_max)
//   - Pipelined 6-stage (II=1) datapath with IEEE-754 FP32 master accumulator
// ============================================================================
module mx_bdpu_lane
  import pkg_cm1_types::*;
(
  input  logic         clk,
  input  logic         rst_n,
  input  logic         valid_in,
  input  logic [255:0] a_data,
  input  logic [255:0] b_data,
  input  logic [7:0]   scale_a,
  input  logic [7:0]   scale_b,
  input  cm1_fmt_e     fmt,
  input  logic         sp24_en,
  input  logic [31:0]  sp24_mask,
  input  logic         acc_clear,
  input  logic         acc_en,
  output logic         valid_out,
  output logic [31:0]  dot_out,
  output logic [31:0]  acc_out
);

  localparam logic [31:0] FP32_QNAN     = 32'h7FC0_0000;
  localparam logic [31:0] FP32_POS_INF  = 32'h7F80_0000;
  localparam logic [31:0] FP32_NEG_INF  = 32'hFF80_0000;
  localparam logic [31:0] FP32_POS_ZERO = 32'h0000_0000;

  // --------------------------------------------------------------------------
  // Helper: 3:2 Carry-Save Adder (36-bit)
  // --------------------------------------------------------------------------
  function automatic void csa36(
    input  logic [35:0] a,
    input  logic [35:0] b,
    input  logic [35:0] c,
    output logic [35:0] sum_o,
    output logic [35:0] cry_o
  );
    sum_o = a ^ b ^ c;
    cry_o = {((a[34:0] & b[34:0]) | (b[34:0] & c[34:0]) | (a[34:0] & c[34:0])), 1'b0};
  endfunction

  // --------------------------------------------------------------------------
  // Helper: Decode OCP MX element (MXFP4/6/8) -> Q1.3 sig4 + signed exp_unb
  // --------------------------------------------------------------------------
  function automatic void decode_mx_elem(
    input  logic [7:0] raw,
    input  cm1_fmt_e   efmt,
    output logic       sign_o,
    output logic [3:0] sig4_o,
    output logic signed [9:0] exp_o,
    output logic       is_zero_o,
    output logic       is_inf_o,
    output logic       is_nan_o
  );
    logic [4:0] e;
    logic [2:0] m;
    sign_o    = 1'b0;
    sig4_o    = 4'd0;
    exp_o     = 10'sd0;
    is_zero_o = 1'b1;
    is_inf_o  = 1'b0;
    is_nan_o  = 1'b0;
    e         = 5'd0;
    m         = 3'd0;

    unique case (efmt)
      FMT_MXFP4_E2M1: begin
        sign_o = raw[3];
        e      = {3'b000, raw[2:1]};
        m      = {2'b00, raw[0]};
        if (e[1:0] == 2'd0 && m[0] == 1'b0) begin
          is_zero_o = 1'b1;
        end else begin
          is_zero_o = 1'b0;
          sig4_o    = {(e[1:0] != 2'd0), m[0], 2'b00};
          exp_o     = (e[1:0] == 2'd0) ? 10'sd0 : ($signed({8'd0, e[1:0]}) - 10'sd1);
        end
      end

      FMT_MXFP6_E3M2: begin
        sign_o = raw[5];
        e      = {2'b00, raw[4:2]};
        m      = {1'b0, raw[1:0]};
        if (e[2:0] == 3'd0 && m[1:0] == 2'd0) begin
          is_zero_o = 1'b1;
        end else begin
          is_zero_o = 1'b0;
          sig4_o    = {(e[2:0] != 3'd0), m[1:0], 1'b0};
          exp_o     = (e[2:0] == 3'd0) ? -10'sd2 : ($signed({7'd0, e[2:0]}) - 10'sd3);
        end
      end

      FMT_MXFP6_E2M3: begin
        sign_o = raw[5];
        e      = {3'b000, raw[4:3]};
        m      = raw[2:0];
        if (e[1:0] == 2'd0 && m == 3'd0) begin
          is_zero_o = 1'b1;
        end else begin
          is_zero_o = 1'b0;
          sig4_o    = {(e[1:0] != 2'd0), m};
          exp_o     = (e[1:0] == 2'd0) ? 10'sd0 : ($signed({8'd0, e[1:0]}) - 10'sd1);
        end
      end

      FMT_MXFP8_E4M3: begin
        sign_o = raw[7];
        e      = {1'b0, raw[6:3]};
        m      = raw[2:0];
        if (e[3:0] == 4'hF && m == 3'h7) begin
          is_zero_o = 1'b0;
          is_nan_o  = 1'b1;
        end else if (e[3:0] == 4'd0 && m == 3'd0) begin
          is_zero_o = 1'b1;
        end else begin
          is_zero_o = 1'b0;
          sig4_o    = {(e[3:0] != 4'd0), m};
          exp_o     = (e[3:0] == 4'd0) ? -10'sd6 : ($signed({6'd0, e[3:0]}) - 10'sd7);
        end
      end

      FMT_MXFP8_E5M2: begin
        sign_o = raw[7];
        e      = raw[6:2];
        m      = {1'b0, raw[1:0]};
        if (e == 5'h1F) begin
          is_zero_o = 1'b0;
          if (m[1:0] == 2'd0) is_inf_o = 1'b1;
          else                is_nan_o = 1'b1;
        end else if (e == 5'd0 && m[1:0] == 2'd0) begin
          is_zero_o = 1'b1;
        end else begin
          is_zero_o = 1'b0;
          sig4_o    = {(e != 5'd0), m[1:0], 1'b0};
          exp_o     = (e == 5'd0) ? -10'sd14 : ($signed({5'd0, e}) - 10'sd15);
        end
      end

      default: begin
        is_zero_o = 1'b1;
      end
    endcase
  endfunction

  // --------------------------------------------------------------------------
  // Helper: IEEE-754 Single-Precision FP32 Adder (Bit-Exact RTNE + Subnormals)
  // --------------------------------------------------------------------------
  function automatic logic [31:0] fp32_add_func(
    input logic [31:0] a,
    input logic [31:0] b
  );
    logic        sa, sb, a_nan, b_nan, a_inf, b_inf;
    logic [7:0]  ea, eb, exp_a, exp_b;
    logic [22:0] ma, mb;
    logic [23:0] sig_a, sig_b;
    logic        a_ge_b;
    logic        s_big, s_sml, eff_sub;
    logic [7:0]  exp_big, exp_sml, exp_diff;
    logic [23:0] sig_big, sig_sml;
    logic [26:0] big27, sml_full, sml27, shifted_sml, mask_sml;
    logic        sticky_align;
    logic [27:0] sum28;
    logic        zero_sign;
    logic [8:0]  norm_exp, exp_final;
    logic [22:0] mant23;
    logic [23:0] mant_plus;
    logic        g, r, s, round_up;
    logic [4:0]  lz;
    logic [26:0] shifted27;
    logic [4:0]  lshift;
    logic        found_lz;
    int          k;

    sa = a[31]; ea = a[30:23]; ma = a[22:0];
    sb = b[31]; eb = b[30:23]; mb = b[22:0];

    a_nan = (ea == 8'hFF) && (ma != 23'd0);
    b_nan = (eb == 8'hFF) && (mb != 23'd0);
    a_inf = (ea == 8'hFF) && (ma == 23'd0);
    b_inf = (eb == 8'hFF) && (mb == 23'd0);

    if (a_nan || b_nan) begin
      return FP32_QNAN;
    end else if (a_inf && b_inf) begin
      return (sa != sb) ? FP32_QNAN : {sa, 8'hFF, 23'd0};
    end else if (a_inf) begin
      return {sa, 8'hFF, 23'd0};
    end else if (b_inf) begin
      return {sb, 8'hFF, 23'd0};
    end

    exp_a = (ea == 8'd0) ? 8'd1 : ea;
    sig_a = (ea == 8'd0) ? {1'b0, ma} : {1'b1, ma};
    exp_b = (eb == 8'd0) ? 8'd1 : eb;
    sig_b = (eb == 8'd0) ? {1'b0, mb} : {1'b1, mb};

    a_ge_b = ({exp_a, sig_a} >= {exp_b, sig_b});
    if (a_ge_b) begin
      s_big = sa; exp_big = exp_a; sig_big = sig_a;
      s_sml = sb; exp_sml = exp_b; sig_sml = sig_b;
    end else begin
      s_big = sb; exp_big = exp_b; sig_big = sig_b;
      s_sml = sa; exp_sml = exp_a; sig_sml = sig_a;
    end

    eff_sub  = s_big ^ s_sml;
    exp_diff = exp_big - exp_sml;

    big27    = {sig_big, 3'b000};
    sml_full = {sig_sml, 3'b000};

    if (exp_diff == 8'd0) begin
      sml27 = sml_full;
    end else if (exp_diff >= 8'd27) begin
      sml27 = (sig_sml != 24'd0) ? 27'd1 : 27'd0;
    end else begin
      shifted_sml  = sml_full >> exp_diff[4:0];
      mask_sml     = (27'd1 << exp_diff[4:0]) - 27'd1;
      sticky_align = |(sml_full & mask_sml);
      sml27        = {shifted_sml[26:1], shifted_sml[0] | sticky_align};
    end

    sum28 = eff_sub ? ({1'b0, big27} - {1'b0, sml27})
                    : ({1'b0, big27} + {1'b0, sml27});

    if (sum28 == 28'd0) begin
      zero_sign = (sa == sb) ? sa : 1'b0;
      return {zero_sign, 31'd0};
    end

    if (sum28[27]) begin
      norm_exp = {1'b0, exp_big} + 9'd1;
      mant23   = sum28[26:4];
      g        = sum28[3];
      r        = sum28[2];
      s        = sum28[1] | sum28[0];
    end else begin
      lz       = 5'd26;
      found_lz = 1'b0;
      for (k = 26; k >= 0; k = k - 1) begin
        if (!found_lz && sum28[k]) begin
          lz       = 5'(26 - k);
          found_lz = 1'b1;
        end
      end

      if ({1'b0, exp_big} > {4'd0, lz}) begin
        norm_exp  = {1'b0, exp_big} - {4'd0, lz};
        shifted27 = sum28[26:0] << lz;
      end else begin
        lshift    = exp_big[4:0] - 5'd1;
        shifted27 = sum28[26:0] << lshift;
        norm_exp  = shifted27[26] ? 9'd1 : 9'd0;
      end
      mant23 = shifted27[25:3];
      g      = shifted27[2];
      r      = shifted27[1];
      s      = shifted27[0];
    end

    round_up  = g && (r || s || mant23[0]);
    mant_plus = {1'b0, mant23} + {23'd0, round_up};
    exp_final = norm_exp + {8'd0, mant_plus[23]};

    if (exp_final >= 9'd255) begin
      return {s_big, 8'hFF, 23'd0};
    end else begin
      return {s_big, exp_final[7:0], mant_plus[22:0]};
    end
  endfunction

  // ==========================================================================
  // STAGE 0 -> STAGE 1: Unpack, 2:4 Zero-Skip, Composable 16x(4x 4bx4b) Muls
  // ==========================================================================
  logic        valid_s1, acc_clear_s1, acc_en_s1;
  logic signed [9:0] scale_exp_s1;
  logic        any_nan_s1, any_pinf_s1, any_ninf_s1;
  logic [15:0] prod16_lo_s1 [0:15];   // Lanes 0..15 (full Q2.14 for BF16 & MX)
  logic [7:0]  prod8_hi_s1  [0:15];   // Lanes 16..31 (Q2.6 MX-only, implicit 8'b0)
  logic [31:0] prod_sign_s1;
  logic [31:0] prod_nz_s1;
  logic signed [9:0] prod_exp_s1 [0:31];

  // Combinational decode & composable sub-word multiplier outputs
  logic [15:0] c_prod16_lo [0:15];
  logic [7:0]  c_prod8_hi  [0:15];
  logic [31:0] c_prod_sign;
  logic [31:0] c_prod_nz;
  logic signed [9:0] c_prod_exp [0:31];
  logic        c_any_nan, c_any_pinf, c_any_ninf;
  logic signed [9:0] c_scale_exp;

  always_comb begin
    logic        is_bf16;
    cm1_fmt_e    fmt_a, fmt_b;
    logic        sa_lo, sb_lo, za_lo, zb_lo, infa_lo, infb_lo, nana_lo, nanb_lo;
    logic        sa_hi, sb_hi, za_hi, zb_hi, infa_hi, infb_hi, nana_hi, nanb_hi;
    logic [3:0]  siga4_lo, sigb4_lo, siga4_hi, sigb4_hi;
    logic signed [9:0] expa_lo, expb_lo, expa_hi, expb_hi;
    logic [7:0]  siga8_bf, sigb8_bf;
    logic [3:0]  m00_a, m00_b, m01_a, m01_b, m10_a, m10_b, m11_a, m11_b;
    logic [7:0]  p00, p01, p10, p11;
    logic [15:0] p_bf16;
    logic        en_lo, en_hi, ps_lo, ps_hi;
    logic [15:0] raw_bfa, raw_bfb;

    is_bf16 = (fmt == FMT_BF16);
    fmt_a   = (fmt == FMT_W4A8) ? FMT_MXFP8_E4M3 : fmt;
    fmt_b   = (fmt == FMT_W4A8) ? FMT_MXFP4_E2M1 : fmt;

    c_scale_exp = is_bf16 ? 10'sd0
                          : ($signed({2'b00, scale_a}) + $signed({2'b00, scale_b}) - 10'sd254);
    c_any_nan   = is_bf16 ? 1'b0 : ((scale_a == 8'hFF) || (scale_b == 8'hFF));
    c_any_pinf  = 1'b0;
    c_any_ninf  = 1'b0;

    c_prod_sign = 32'd0;
    c_prod_nz   = 32'd0;

    for (int i = 0; i < 16; i = i + 1) begin
      c_prod16_lo[i]  = 16'd0;
      c_prod8_hi[i]   = 8'd0;
      c_prod_exp[i]   = -10'sd512;
      c_prod_exp[i+16]= -10'sd512;

      en_lo = (!sp24_en) || sp24_mask[i];
      en_hi = (!is_bf16) && ((!sp24_en) || sp24_mask[i+16]);

      // Decode lane i (either BF16 or MX)
      raw_bfa = a_data[16*i +: 16];
      raw_bfb = b_data[16*i +: 16];

      if (is_bf16) begin
        sa_lo   = raw_bfa[15];
        sb_lo   = raw_bfb[15];
        nana_lo = (raw_bfa[14:7] == 8'hFF) && (raw_bfa[6:0] != 7'd0);
        nanb_lo = (raw_bfb[14:7] == 8'hFF) && (raw_bfb[6:0] != 7'd0);
        infa_lo = (raw_bfa[14:7] == 8'hFF) && (raw_bfa[6:0] == 7'd0);
        infb_lo = (raw_bfb[14:7] == 8'hFF) && (raw_bfb[6:0] == 7'd0);
        za_lo   = (raw_bfa[14:7] == 8'd0)  && (raw_bfa[6:0] == 7'd0);
        zb_lo   = (raw_bfb[14:7] == 8'd0)  && (raw_bfb[6:0] == 7'd0);
        siga8_bf = {(raw_bfa[14:7] != 8'd0), raw_bfa[6:0]};
        sigb8_bf = {(raw_bfb[14:7] != 8'd0), raw_bfb[6:0]};
        expa_lo = (raw_bfa[14:7] == 8'd0) ? -10'sd126 : ($signed({2'b00, raw_bfa[14:7]}) - 10'sd127);
        expb_lo = (raw_bfb[14:7] == 8'd0) ? -10'sd126 : ($signed({2'b00, raw_bfb[14:7]}) - 10'sd127);

        siga4_lo = 4'd0; sigb4_lo = 4'd0;
        sa_hi = 1'b0; sb_hi = 1'b0; siga4_hi = 4'd0; sigb4_hi = 4'd0;
        expa_hi = 10'sd0; expb_hi = 10'sd0;
        za_hi = 1'b1; zb_hi = 1'b1; infa_hi = 1'b0; infb_hi = 1'b0; nana_hi = 1'b0; nanb_hi = 1'b0;
      end else begin
        siga8_bf = 8'd0; sigb8_bf = 8'd0;
        decode_mx_elem(a_data[8*i +: 8],      fmt_a, sa_lo, siga4_lo, expa_lo, za_lo, infa_lo, nana_lo);
        decode_mx_elem(b_data[8*i +: 8],      fmt_b, sb_lo, sigb4_lo, expb_lo, zb_lo, infb_lo, nanb_lo);
        decode_mx_elem(a_data[8*(i+16) +: 8], fmt_a, sa_hi, siga4_hi, expa_hi, za_hi, infa_hi, nana_hi);
        decode_mx_elem(b_data[8*(i+16) +: 8], fmt_b, sb_hi, sigb4_hi, expb_hi, zb_hi, infb_hi, nanb_hi);
      end

      // Composable 4-quad (4x 4b x 4b) multiplier slice with operand zero-gating
      if (is_bf16) begin
        m00_a = en_lo ? siga8_bf[3:0] : 4'd0;
        m00_b = en_lo ? sigb8_bf[3:0] : 4'd0;
        m01_a = en_lo ? siga8_bf[3:0] : 4'd0;
        m01_b = en_lo ? sigb8_bf[7:4] : 4'd0;
        m10_a = en_lo ? siga8_bf[7:4] : 4'd0;
        m10_b = en_lo ? sigb8_bf[3:0] : 4'd0;
        m11_a = en_lo ? siga8_bf[7:4] : 4'd0;
        m11_b = en_lo ? sigb8_bf[7:4] : 4'd0;
      end else begin
        // MX modes: m00 handles lane i, m11 handles lane i+16, m01/m10 gated to 0!
        m00_a = en_lo ? siga4_lo : 4'd0;
        m00_b = en_lo ? sigb4_lo : 4'd0;
        m01_a = 4'd0; m01_b = 4'd0;
        m10_a = 4'd0; m10_b = 4'd0;
        m11_a = en_hi ? siga4_hi : 4'd0;
        m11_b = en_hi ? sigb4_hi : 4'd0;
      end

      p00    = m00_a * m00_b;
      p01    = m01_a * m01_b;
      p10    = m10_a * m10_b;
      p11    = m11_a * m11_b;
      p_bf16 = {p11, 8'd0} + ({3'd0, ({1'b0, p01} + {1'b0, p10}), 4'd0}) + {8'd0, p00};

      // Lane i status & product
      ps_lo = sa_lo ^ sb_lo;
      if (en_lo) begin
        if (nana_lo || nanb_lo || (infa_lo && zb_lo) || (infb_lo && za_lo)) begin
          c_any_nan = 1'b1;
        end else if (infa_lo || infb_lo) begin
          if (ps_lo) c_any_ninf = 1'b1;
          else       c_any_pinf = 1'b1;
        end else if (!(za_lo || zb_lo)) begin
          c_prod16_lo[i] = is_bf16 ? p_bf16 : {p00, 8'd0};
          c_prod_sign[i] = ps_lo;
          c_prod_exp[i]  = expa_lo + expb_lo;
          c_prod_nz[i]   = 1'b1;
        end
      end

      // Lane i+16 status & product (MX modes only)
      ps_hi = sa_hi ^ sb_hi;
      if (en_hi) begin
        if (nana_hi || nanb_hi || (infa_hi && zb_hi) || (infb_hi && za_hi)) begin
          c_any_nan = 1'b1;
        end else if (infa_hi || infb_hi) begin
          if (ps_hi) c_any_ninf = 1'b1;
          else       c_any_pinf = 1'b1;
        end else if (!(za_hi || zb_hi)) begin
          c_prod8_hi[i]     = p11;
          c_prod_sign[i+16] = ps_hi;
          c_prod_exp[i+16]  = expa_hi + expb_hi;
          c_prod_nz[i+16]   = 1'b1;
        end
      end
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      valid_s1     <= 1'b0;
      acc_clear_s1 <= 1'b0;
      acc_en_s1    <= 1'b0;
      scale_exp_s1 <= 10'sd0;
      any_nan_s1   <= 1'b0;
      any_pinf_s1  <= 1'b0;
      any_ninf_s1  <= 1'b0;
      prod_sign_s1 <= 32'd0;
      prod_nz_s1   <= 32'd0;
      for (int i = 0; i < 16; i = i + 1) begin
        prod16_lo_s1[i] <= 16'd0;
        prod8_hi_s1[i]  <= 8'd0;
      end
      for (int i = 0; i < 32; i = i + 1) begin
        prod_exp_s1[i] <= -10'sd512;
      end
    end else begin
      valid_s1     <= valid_in;
      acc_clear_s1 <= acc_clear;
      acc_en_s1    <= acc_en;
      scale_exp_s1 <= c_scale_exp;
      any_nan_s1   <= c_any_nan;
      any_pinf_s1  <= c_any_pinf;
      any_ninf_s1  <= c_any_ninf;
      prod_sign_s1 <= c_prod_sign;
      prod_nz_s1   <= c_prod_nz;
      for (int i = 0; i < 16; i = i + 1) begin
        prod16_lo_s1[i] <= c_prod16_lo[i];
        prod8_hi_s1[i]  <= c_prod8_hi[i];
      end
      for (int i = 0; i < 32; i = i + 1) begin
        prod_exp_s1[i] <= c_prod_exp[i];
      end
    end
  end

  // ==========================================================================
  // STAGE 1 -> STAGE 2: 5-Level Max-Exponent Comparator Tree (32 -> 1)
  // ==========================================================================
  logic signed [9:0] max_l1 [0:15];
  logic signed [9:0] max_l2 [0:7];
  logic signed [9:0] max_l3 [0:3];
  logic signed [9:0] max_l4 [0:1];
  logic signed [9:0] c_e_max;

  always_comb begin
    logic signed [9:0] eff_e [0:31];
    for (int i = 0; i < 32; i = i + 1) begin
      eff_e[i] = prod_nz_s1[i] ? prod_exp_s1[i] : -10'sd512;
    end
    for (int i = 0; i < 16; i = i + 1)
      max_l1[i] = (eff_e[2*i] >= eff_e[2*i+1]) ? eff_e[2*i] : eff_e[2*i+1];
    for (int i = 0; i < 8; i = i + 1)
      max_l2[i] = (max_l1[2*i] >= max_l1[2*i+1]) ? max_l1[2*i] : max_l1[2*i+1];
    for (int i = 0; i < 4; i = i + 1)
      max_l3[i] = (max_l2[2*i] >= max_l2[2*i+1]) ? max_l2[2*i] : max_l2[2*i+1];
    for (int i = 0; i < 2; i = i + 1)
      max_l4[i] = (max_l3[2*i] >= max_l3[2*i+1]) ? max_l3[2*i] : max_l3[2*i+1];
    c_e_max = (|prod_nz_s1) ? ((max_l4[0] >= max_l4[1]) ? max_l4[0] : max_l4[1]) : 10'sd0;
  end

  logic        valid_s2, acc_clear_s2, acc_en_s2;
  logic signed [9:0] scale_exp_s2, e_max_s2;
  logic        any_nan_s2, any_pinf_s2, any_ninf_s2;
  logic [15:0] prod16_lo_s2 [0:15];
  logic [7:0]  prod8_hi_s2  [0:15];
  logic [31:0] prod_sign_s2, prod_nz_s2;
  logic signed [9:0] prod_exp_s2 [0:31];

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      valid_s2     <= 1'b0;
      acc_clear_s2 <= 1'b0;
      acc_en_s2    <= 1'b0;
      scale_exp_s2 <= 10'sd0;
      e_max_s2     <= 10'sd0;
      any_nan_s2   <= 1'b0;
      any_pinf_s2  <= 1'b0;
      any_ninf_s2  <= 1'b0;
      prod_sign_s2 <= 32'd0;
      prod_nz_s2   <= 32'd0;
      for (int i = 0; i < 16; i = i + 1) begin
        prod16_lo_s2[i] <= 16'd0;
        prod8_hi_s2[i]  <= 8'd0;
      end
      for (int i = 0; i < 32; i = i + 1) begin
        prod_exp_s2[i] <= -10'sd512;
      end
    end else begin
      valid_s2     <= valid_s1;
      acc_clear_s2 <= acc_clear_s1;
      acc_en_s2    <= acc_en_s1;
      scale_exp_s2 <= scale_exp_s1;
      e_max_s2     <= c_e_max;
      any_nan_s2   <= any_nan_s1;
      any_pinf_s2  <= any_pinf_s1;
      any_ninf_s2  <= any_ninf_s1;
      prod_sign_s2 <= prod_sign_s1;
      prod_nz_s2   <= prod_nz_s1;
      for (int i = 0; i < 16; i = i + 1) begin
        prod16_lo_s2[i] <= prod16_lo_s1[i];
        prod8_hi_s2[i]  <= prod8_hi_s1[i];
      end
      for (int i = 0; i < 32; i = i + 1) begin
        prod_exp_s2[i] <= prod_exp_s1[i];
      end
    end
  end

  // ==========================================================================
  // STAGE 2 -> STAGE 3: Align to 29b + One's-Comp CSA Tree Part 1 (33 -> 10)
  //   Exact identity: sum_i (-1)^s_i * M_i = sum_i sext36(s_i ? ~M_i : M_i) + popcount(active_s)
  //   Eliminates 32 x 36-bit carry-propagate subtractors before the CSA tree!
  // ==========================================================================
  logic [35:0] csa_l3_v [0:9];

  always_comb begin
    logic [35:0] t0 [0:32]; // 32 aligned one's-complement terms + 1 popcount(sign) correction
    logic [35:0] l1 [0:21]; // 33 -> 22 (11 CSAs)
    logic [35:0] l2 [0:14]; // 22 -> 15 (7 CSAs + 1 pass)
    logic signed [9:0] delta;
    logic [28:0] wide29, mag29, xored29;
    logic [5:0]  sign_cnt;
    logic        neg_active;

    sign_cnt = 6'd0;
    for (int i = 0; i < 32; i = i + 1) begin
      delta      = 10'sd0;
      wide29     = 29'd0;
      mag29      = 29'd0;
      xored29    = 29'd0;
      neg_active = 1'b0;
      if (prod_nz_s2[i]) begin
        delta = e_max_s2 - prod_exp_s2[i];
        if (i < 16) wide29 = {prod16_lo_s2[i], 13'd0};
        else        wide29 = {prod8_hi_s2[i-16], 21'd0};
        if (delta >= 10'sd29) mag29 = 29'd0;
        else                  mag29 = wide29 >> delta[4:0];
        neg_active = prod_sign_s2[i];
        xored29    = neg_active ? (~mag29) : mag29;
        t0[i]      = {{7{neg_active}}, xored29};
        sign_cnt   = sign_cnt + {5'd0, neg_active};
      end else begin
        t0[i] = 36'd0;
      end
    end
    t0[32] = {30'd0, sign_cnt};

    // CSA Level 1: 33 -> 22
    for (int g = 0; g < 11; g = g + 1) begin
      csa36(t0[3*g], t0[3*g+1], t0[3*g+2], l1[2*g], l1[2*g+1]);
    end

    // CSA Level 2: 22 -> 15
    for (int g = 0; g < 7; g = g + 1) begin
      csa36(l1[3*g], l1[3*g+1], l1[3*g+2], l2[2*g], l2[2*g+1]);
    end
    l2[14] = l1[21];

    // CSA Level 3: 15 -> 10
    for (int g = 0; g < 5; g = g + 1) begin
      csa36(l2[3*g], l2[3*g+1], l2[3*g+2], csa_l3_v[2*g], csa_l3_v[2*g+1]);
    end
  end

  logic        valid_s3, acc_clear_s3, acc_en_s3;
  logic signed [9:0] scale_exp_s3, e_max_s3;
  logic        any_nan_s3, any_pinf_s3, any_ninf_s3;
  logic [35:0] csa_s3 [0:9];

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      valid_s3     <= 1'b0;
      acc_clear_s3 <= 1'b0;
      acc_en_s3    <= 1'b0;
      scale_exp_s3 <= 10'sd0;
      e_max_s3     <= 10'sd0;
      any_nan_s3   <= 1'b0;
      any_pinf_s3  <= 1'b0;
      any_ninf_s3  <= 1'b0;
      for (int i = 0; i < 10; i = i + 1) csa_s3[i] <= 36'd0;
    end else begin
      valid_s3     <= valid_s2;
      acc_clear_s3 <= acc_clear_s2;
      acc_en_s3    <= acc_en_s2;
      scale_exp_s3 <= scale_exp_s2;
      e_max_s3     <= e_max_s2;
      any_nan_s3   <= any_nan_s2;
      any_pinf_s3  <= any_pinf_s2;
      any_ninf_s3  <= any_ninf_s2;
      for (int i = 0; i < 10; i = i + 1) csa_s3[i] <= csa_l3_v[i];
    end
  end

  // ==========================================================================
  // STAGE 3 -> STAGE 4: CSA Part 2 (10 -> 2) + Single 36-bit CPA
  // ==========================================================================
  logic [35:0] c_csa_sum;

  always_comb begin
    logic [35:0] l4 [0:6]; // 10 -> 7 (3 CSAs + 1 pass)
    logic [35:0] l5 [0:4]; // 7 -> 5  (2 CSAs + 1 pass)
    logic [35:0] l6 [0:3]; // 5 -> 4  (1 CSA  + 2 pass)
    logic [35:0] l7 [0:2]; // 4 -> 3  (1 CSA  + 1 pass)
    logic [35:0] fin_s, fin_c;

    // 10 -> 7
    csa36(csa_s3[0], csa_s3[1], csa_s3[2], l4[0], l4[1]);
    csa36(csa_s3[3], csa_s3[4], csa_s3[5], l4[2], l4[3]);
    csa36(csa_s3[6], csa_s3[7], csa_s3[8], l4[4], l4[5]);
    l4[6] = csa_s3[9];

    // 7 -> 5
    csa36(l4[0], l4[1], l4[2], l5[0], l5[1]);
    csa36(l4[3], l4[4], l4[5], l5[2], l5[3]);
    l5[4] = l4[6];

    // 5 -> 4
    csa36(l5[0], l5[1], l5[2], l6[0], l6[1]);
    l6[2] = l5[3];
    l6[3] = l5[4];

    // 4 -> 3
    csa36(l6[0], l6[1], l6[2], l7[0], l7[1]);
    l7[2] = l6[3];

    // 3 -> 2
    csa36(l7[0], l7[1], l7[2], fin_s, fin_c);

    // Single 36-bit carry-propagate adder
    c_csa_sum = fin_s + fin_c;
  end

  logic        valid_s4, acc_clear_s4, acc_en_s4;
  logic signed [9:0] scale_exp_s4, e_max_s4;
  logic        any_nan_s4, any_pinf_s4, any_ninf_s4;
  logic [35:0] csa_sum_s4;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      valid_s4     <= 1'b0;
      acc_clear_s4 <= 1'b0;
      acc_en_s4    <= 1'b0;
      scale_exp_s4 <= 10'sd0;
      e_max_s4     <= 10'sd0;
      any_nan_s4   <= 1'b0;
      any_pinf_s4  <= 1'b0;
      any_ninf_s4  <= 1'b0;
      csa_sum_s4   <= 36'd0;
    end else begin
      valid_s4     <= valid_s3;
      acc_clear_s4 <= acc_clear_s3;
      acc_en_s4    <= acc_en_s3;
      scale_exp_s4 <= scale_exp_s3;
      e_max_s4     <= e_max_s3;
      any_nan_s4   <= any_nan_s3;
      any_pinf_s4  <= any_pinf_s3;
      any_ninf_s4  <= any_ninf_s3;
      csa_sum_s4   <= c_csa_sum;
    end
  end

  // ==========================================================================
  // STAGE 4 -> STAGE 5: Normalize 36-bit CSA Sum + Shared Scale -> IEEE FP32
  // ==========================================================================
  logic [31:0] c_dot_fp32;

  always_comb begin
    logic        res_sign;
    logic [34:0] abs_sum, norm35, mask_sub;
    logic [33:0] shifted_sub;
    logic [5:0]  lzc_pos, sh_left;
    logic        found_hi;
    logic signed [10:0] exp_unb, exp_biased, sub_shift;
    logic [22:0] mant23;
    logic [23:0] mant_plus;
    logic        g, r, s, lost_sticky, round_up;
    logic signed [10:0] exp_final;
    int          k;

    res_sign    = 1'b0;
    abs_sum     = 35'd0;
    norm35      = 35'd0;
    shifted_sub = 34'd0;
    mask_sub    = 35'd0;
    lzc_pos     = 6'd0;
    sh_left     = 6'd0;
    found_hi    = 1'b0;
    exp_unb     = 11'sd0;
    exp_biased  = 11'sd0;
    sub_shift   = 11'sd0;
    mant23      = 23'd0;
    mant_plus   = 24'd0;
    g           = 1'b0;
    r           = 1'b0;
    s           = 1'b0;
    lost_sticky = 1'b0;
    round_up    = 1'b0;
    exp_final   = 11'sd0;

    if (any_nan_s4 || (any_pinf_s4 && any_ninf_s4)) begin
      c_dot_fp32 = FP32_QNAN;
    end else if (any_pinf_s4) begin
      c_dot_fp32 = FP32_POS_INF;
    end else if (any_ninf_s4) begin
      c_dot_fp32 = FP32_NEG_INF;
    end else if (csa_sum_s4 == 36'd0) begin
      c_dot_fp32 = FP32_POS_ZERO;
    end else begin
      res_sign = csa_sum_s4[35];
      abs_sum  = res_sign ? (-csa_sum_s4[34:0]) : csa_sum_s4[34:0];

      lzc_pos  = 6'd0;
      found_hi = 1'b0;
      for (k = 34; k >= 0; k = k - 1) begin
        if (!found_hi && abs_sum[k]) begin
          lzc_pos  = 6'(k);
          found_hi = 1'b1;
        end
      end

      sh_left    = 6'd34 - lzc_pos;
      norm35     = abs_sum << sh_left;
      exp_unb    = $signed({e_max_s4[9], e_max_s4}) - 11'sd27
                   + $signed({scale_exp_s4[9], scale_exp_s4})
                   + $signed({5'd0, lzc_pos});
      exp_biased = exp_unb + 11'sd127;

      if (exp_biased >= 11'sd255) begin
        c_dot_fp32 = {res_sign, 8'hFF, 23'd0};
      end else if (exp_biased <= 11'sd0) begin
        sub_shift = 11'sd1 - exp_biased;
        if (sub_shift >= 11'sd26) begin
          c_dot_fp32 = {res_sign, 31'd0};
        end else begin
          shifted_sub = 34'(norm35 >> sub_shift[4:0]);
          mask_sub    = (35'd1 << sub_shift[4:0]) - 35'd1;
          lost_sticky = |(norm35 & mask_sub);
          mant23      = shifted_sub[33:11];
          g           = shifted_sub[10];
          r           = shifted_sub[9];
          s           = (|shifted_sub[8:0]) | lost_sticky;
          round_up    = g && (r || s || mant23[0]);
          mant_plus   = {1'b0, mant23} + {23'd0, round_up};
          if (mant_plus[23]) c_dot_fp32 = {res_sign, 8'd1, mant_plus[22:0]};
          else               c_dot_fp32 = {res_sign, 8'd0, mant_plus[22:0]};
        end
      end else begin
        mant23    = norm35[33:11];
        g         = norm35[10];
        r         = norm35[9];
        s         = |norm35[8:0];
        round_up  = g && (r || s || mant23[0]);
        mant_plus = {1'b0, mant23} + {23'd0, round_up};
        exp_final = exp_biased + $signed({10'd0, mant_plus[23]});
        if (exp_final >= 11'sd255) c_dot_fp32 = {res_sign, 8'hFF, 23'd0};
        else                       c_dot_fp32 = {res_sign, exp_final[7:0], mant_plus[22:0]};
      end
    end
  end

  logic        valid_s5, acc_clear_s5, acc_en_s5;
  logic [31:0] dot_fp32_s5;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      valid_s5     <= 1'b0;
      acc_clear_s5 <= 1'b0;
      acc_en_s5    <= 1'b0;
      dot_fp32_s5  <= FP32_POS_ZERO;
    end else begin
      valid_s5     <= valid_s4;
      acc_clear_s5 <= acc_clear_s4;
      acc_en_s5    <= acc_en_s4;
      dot_fp32_s5  <= c_dot_fp32;
    end
  end

  // ==========================================================================
  // STAGE 5 -> STAGE 6: IEEE-754 FP32 Master Accumulator (II=1)
  // ==========================================================================
  logic [31:0] acc_reg;
  logic [31:0] dot_out_reg;
  logic        valid_out_reg;
  logic [31:0] acc_next;

  always_comb begin
    logic [31:0] acc_base;
    acc_base = acc_clear_s5 ? FP32_POS_ZERO : acc_reg;
    acc_next = fp32_add_func(acc_base, dot_fp32_s5);
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      acc_reg       <= FP32_POS_ZERO;
      dot_out_reg   <= FP32_POS_ZERO;
      valid_out_reg <= 1'b0;
    end else begin
      valid_out_reg <= valid_s5;
      dot_out_reg   <= dot_fp32_s5;
      if (valid_s5 && acc_en_s5) begin
        acc_reg <= acc_next;
      end
    end
  end

  assign valid_out = valid_out_reg;
  assign dot_out   = dot_out_reg;
  assign acc_out   = acc_reg;

endmodule : mx_bdpu_lane
