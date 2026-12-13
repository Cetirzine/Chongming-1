// ============================================================================
// Chongming-1 (CM1-DUV) — Canonical k=32 Composable MX-BDPU Lane
// Charter v0.1.0 | IEEE 1800-2017 | Wave 2C timing-closure pipeline (II=1)
//
// Functionality (unchanged, bit-exact to verif/golden/bit_exact_ops.py):
//   * FMT_MXFP4_E2M1 / MXFP6_E3M2 / MXFP6_E2M3 / MXFP8_E4M3 / MXFP8_E5M2 /
//     W4A8 (32 products) and FMT_BF16 (16 products, 8b x 8b significands)
//   * 2:4 structured zero-skip gating (sp24_en & sp24_mask)
//   * 36-bit signed max-exponent-aligned CSA reduction
//     (1 sign + 6 carry/int guard + 29 aligned mantissa bits; |sum| < 2^34)
//   * shared E8M0 scale combine (scale_a + scale_b - 254 + e_max)
//   * IEEE-754 FP32 master accumulation (RTNE)
//
// Pipeline (all multiplier/adder/compare/LZC networks are explicit log-depth
// structures from pkg_cm1_arith; <= ~13 gate levels per stage):
//   M0  decode + 2:4 gate + exponent add + special flags
//   M1  partial-product CSA (8x8 lo / 4x4 hi) + max-exp radix-4 (32->8) + sign popcount
//   M2  product CPA + BF16/MX alignment + max-exp radix-4 (8->2)
//   M3  e_max (2->1)
//   M4  delta = e_max - p_i, saturate, exponent base for the final normaliser
//   M5  barrel align + one's-complement + CSA levels 1,2
//   M6  CSA levels 3..8 (-> 2 vectors)
//   M7  dual 36b Kogge-Stone CPA (S and S-1 => |S| without a negate chain)
//   M8  LZC + normalise + exponent / subnormal-shift arithmetic
//   M9  regime select + subnormal right-shift + g/rs
//   M10 RTNE round + pack + special override  -> dot (FP32)
//   A1..A6 6-stage FP32 adder (cm1_fp32_add_pipe) into the accumulator bank.
//
// ACCUMULATOR CONTRACT: the FP32 master accumulator is a bank of ACC_SLOTS = 6
// independent registers addressed by `acc_slot` (0..5).  A beat that reads slot
// s must be issued >= 6 cycles after the previous beat that wrote slot s
// (round-robin slot = beat mod 6 is always legal at II = 1).  `acc_out` and
// `acc_slot_out` report the freshly written value and its slot.
// Latency valid_in -> valid_out: MX_LANE_LATENCY = 17 cycles.
// ============================================================================
module mx_bdpu_lane
  import pkg_cm1_types::*;
  import pkg_cm1_arith::*;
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
  input  logic [2:0]   acc_slot,
  output logic         valid_out,
  output logic [31:0]  dot_out,
  output logic [31:0]  acc_out,
  output logic [2:0]   acc_slot_out
);
  // verilator lint_off UNUSEDSIGNAL
  // (KW=40-bit padded arithmetic: upper bits are intentionally unused and pruned by synthesis)

  localparam logic [31:0] FP32_QNAN     = 32'h7FC0_0000;
  localparam logic [31:0] FP32_POS_INF  = 32'h7F80_0000;
  localparam logic [31:0] FP32_NEG_INF  = 32'hFF80_0000;
  localparam logic [31:0] FP32_POS_ZERO = 32'h0000_0000;
  localparam int ACC_SLOTS = 6;

  typedef struct packed {
    logic       valid;
    logic       clr;
    logic       en;
    logic [2:0] slot;
  } ctl_t;

  // --------------------------------------------------------------------------
  // Helpers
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

  // radix-4 signed 10-bit maximum: 6 parallel compares + one-hot AND-OR select
  function automatic logic signed [9:0] smax4(
    input logic signed [9:0] p0,
    input logic signed [9:0] p1,
    input logic signed [9:0] p2,
    input logic signed [9:0] p3
  );
    logic g01, g02, g03, g12, g13, g23, w0, w1, w2, w3;
    g01 = ge_s10(p0, p1);
    g02 = ge_s10(p0, p2);
    g03 = ge_s10(p0, p3);
    g12 = ge_s10(p1, p2);
    g13 = ge_s10(p1, p3);
    g23 = ge_s10(p2, p3);
    w0  = g01 & g02 & g03;
    w1  = ~g01 & g12 & g13;
    w2  = ~g02 & ~g12 & g23;
    w3  = ~g03 & ~g13 & ~g23;
    return ({10{w0}} & p0) | ({10{w1}} & p1) | ({10{w2}} & p2) | ({10{w3}} & p3);
  endfunction

  function automatic logic signed [9:0] smax2(
    input logic signed [9:0] x,
    input logic signed [9:0] y
  );
    return ge_s10(x, y) ? x : y;
  endfunction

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

  // ==========================================================================
  // M0: decode, 2:4 gating, special flags, product exponent  (-> R0)
  // ==========================================================================
  logic [7:0]  c0_alo [0:15];
  logic [7:0]  c0_blo [0:15];
  logic [3:0]  c0_ahi [0:15];
  logic [3:0]  c0_bhi [0:15];
  logic [31:0] c0_psign;
  logic signed [9:0] c0_pexp [0:31];
  logic        c0_nan, c0_pinf, c0_ninf, c0_is_bf16;
  logic signed [9:0] c0_scale_exp;

  always_comb begin
    logic        is_bf16;
    cm1_fmt_e    fmt_a, fmt_b;
    logic        sa_lo, sb_lo, za_lo, zb_lo, infa_lo, infb_lo, nana_lo, nanb_lo;
    logic        sa_hi, sb_hi, za_hi, zb_hi, infa_hi, infb_hi, nana_hi, nanb_hi;
    logic [3:0]  siga4_lo, sigb4_lo, siga4_hi, sigb4_hi;
    logic signed [9:0] expa_lo, expb_lo, expa_hi, expb_hi;
    logic [7:0]  siga8_bf, sigb8_bf;
    logic        en_lo, en_hi;
    logic [15:0] raw_bfa, raw_bfb;
    logic [KW-1:0] t;

    is_bf16 = (fmt == FMT_BF16);
    fmt_a   = (fmt == FMT_W4A8) ? FMT_MXFP8_E4M3 : fmt;
    fmt_b   = (fmt == FMT_W4A8) ? FMT_MXFP4_E2M1 : fmt;

    c0_is_bf16   = is_bf16;
    t            = ks_sum(KW'(scale_a), KW'(scale_b), 1'b0);
    t            = ks_sub(t, KW'(254));                     // scale_a + scale_b - 254
    c0_scale_exp = is_bf16 ? 10'sd0 : $signed(t[9:0]);
    c0_nan       = is_bf16 ? 1'b0 : ((scale_a == 8'hFF) || (scale_b == 8'hFF));
    c0_pinf      = 1'b0;
    c0_ninf      = 1'b0;
    c0_psign     = 32'd0;

    for (int i = 0; i < 16; i = i + 1) begin
      c0_alo[i]       = 8'd0;
      c0_blo[i]       = 8'd0;
      c0_ahi[i]       = 4'd0;
      c0_bhi[i]       = 4'd0;
      c0_pexp[i]      = -10'sd512;
      c0_pexp[i+16]   = -10'sd512;

      en_lo = (!sp24_en) || sp24_mask[i];
      en_hi = (!is_bf16) && ((!sp24_en) || sp24_mask[i+16]);

      raw_bfa  = a_data[16*i +: 16];
      raw_bfb  = b_data[16*i +: 16];
      siga8_bf = 8'd0;
      sigb8_bf = 8'd0;
      siga4_lo = 4'd0; sigb4_lo = 4'd0; siga4_hi = 4'd0; sigb4_hi = 4'd0;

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

        sa_hi = 1'b0; sb_hi = 1'b0;
        expa_hi = 10'sd0; expb_hi = 10'sd0;
        za_hi = 1'b1; zb_hi = 1'b1; infa_hi = 1'b0; infb_hi = 1'b0; nana_hi = 1'b0; nanb_hi = 1'b0;
      end else begin
        decode_mx_elem(a_data[8*i +: 8],      fmt_a, sa_lo, siga4_lo, expa_lo, za_lo, infa_lo, nana_lo);
        decode_mx_elem(b_data[8*i +: 8],      fmt_b, sb_lo, sigb4_lo, expb_lo, zb_lo, infb_lo, nanb_lo);
        decode_mx_elem(a_data[8*(i+16) +: 8], fmt_a, sa_hi, siga4_hi, expa_hi, za_hi, infa_hi, nana_hi);
        decode_mx_elem(b_data[8*(i+16) +: 8], fmt_b, sb_hi, sigb4_hi, expb_hi, zb_hi, infb_hi, nanb_hi);
      end

      // Lane i (lo): BF16 element i, or MX element i
      if (en_lo) begin
        if (nana_lo || nanb_lo || (infa_lo && zb_lo) || (infb_lo && za_lo)) begin
          c0_nan = 1'b1;
        end else if (infa_lo || infb_lo) begin
          if (sa_lo ^ sb_lo) c0_ninf = 1'b1;
          else               c0_pinf = 1'b1;
        end else if (!(za_lo || zb_lo)) begin
          c0_alo[i]     = is_bf16 ? siga8_bf : {4'd0, siga4_lo};
          c0_blo[i]     = is_bf16 ? sigb8_bf : {4'd0, sigb4_lo};
          c0_psign[i]   = sa_lo ^ sb_lo;
          t             = ks_sum(KW'(expa_lo), KW'(expb_lo), 1'b0);
          c0_pexp[i]    = $signed(t[9:0]);
        end
      end

      // Lane i+16 (hi): MX modes only
      if (en_hi) begin
        if (nana_hi || nanb_hi || (infa_hi && zb_hi) || (infb_hi && za_hi)) begin
          c0_nan = 1'b1;
        end else if (infa_hi || infb_hi) begin
          if (sa_hi ^ sb_hi) c0_ninf = 1'b1;
          else               c0_pinf = 1'b1;
        end else if (!(za_hi || zb_hi)) begin
          c0_ahi[i]       = siga4_hi;
          c0_bhi[i]       = sigb4_hi;
          c0_psign[i+16]  = sa_hi ^ sb_hi;
          t               = ks_sum(KW'(expa_hi), KW'(expb_hi), 1'b0);
          c0_pexp[i+16]   = $signed(t[9:0]);
        end
      end
    end
  end

  ctl_t        ctl0;
  logic [7:0]  r0_alo [0:15];
  logic [7:0]  r0_blo [0:15];
  logic [3:0]  r0_ahi [0:15];
  logic [3:0]  r0_bhi [0:15];
  logic [31:0] r0_psign;
  logic signed [9:0] r0_pexp [0:31];
  logic        r0_nan, r0_pinf, r0_ninf, r0_is_bf16;
  logic signed [9:0] r0_scale_exp;

  always_ff @(posedge clk) begin
    if (!rst_n) ctl0 <= '0;
    else        ctl0 <= '{valid: valid_in, clr: acc_clear, en: acc_en, slot: acc_slot};
    for (int i = 0; i < 16; i = i + 1) begin
      r0_alo[i] <= c0_alo[i];
      r0_blo[i] <= c0_blo[i];
      r0_ahi[i] <= c0_ahi[i];
      r0_bhi[i] <= c0_bhi[i];
    end
    for (int i = 0; i < 32; i = i + 1) r0_pexp[i] <= c0_pexp[i];
    r0_psign     <= c0_psign;
    r0_nan       <= c0_nan;
    r0_pinf      <= c0_pinf;
    r0_ninf      <= c0_ninf;
    r0_is_bf16   <= c0_is_bf16;
    r0_scale_exp <= c0_scale_exp;
  end

  // ==========================================================================
  // M1: partial-product CSA + max-exponent radix-4 (32 -> 8) + sign popcount (-> R1)
  // ==========================================================================
  logic [15:0] c1_slo [0:15];
  logic [15:0] c1_klo [0:15];
  logic [7:0]  c1_shi [0:15];
  logic [7:0]  c1_khi [0:15];
  logic signed [9:0] c1_max8 [0:7];
  logic [5:0]  c1_scnt;

  always_comb begin
    for (int i = 0; i < 16; i = i + 1) begin
      mul8_csa(r0_alo[i], r0_blo[i], c1_slo[i], c1_klo[i]);
      mul4_csa(r0_ahi[i], r0_bhi[i], c1_shi[i], c1_khi[i]);
    end
    for (int i = 0; i < 8; i = i + 1)
      c1_max8[i] = smax4(r0_pexp[4*i], r0_pexp[4*i+1], r0_pexp[4*i+2], r0_pexp[4*i+3]);
    c1_scnt = popcnt32(r0_psign);
  end

  ctl_t        ctl1;
  logic [15:0] r1_slo [0:15];
  logic [15:0] r1_klo [0:15];
  logic [7:0]  r1_shi [0:15];
  logic [7:0]  r1_khi [0:15];
  logic [31:0] r1_psign;
  logic signed [9:0] r1_pexp [0:31];
  logic signed [9:0] r1_max8 [0:7];
  logic [5:0]  r1_scnt;
  logic        r1_nan, r1_pinf, r1_ninf, r1_is_bf16;
  logic signed [9:0] r1_scale_exp;

  always_ff @(posedge clk) begin
    if (!rst_n) ctl1 <= '0;
    else        ctl1 <= ctl0;
    for (int i = 0; i < 16; i = i + 1) begin
      r1_slo[i] <= c1_slo[i];
      r1_klo[i] <= c1_klo[i];
      r1_shi[i] <= c1_shi[i];
      r1_khi[i] <= c1_khi[i];
    end
    for (int i = 0; i < 32; i = i + 1) r1_pexp[i] <= r0_pexp[i];
    for (int i = 0; i < 8; i = i + 1)  r1_max8[i] <= c1_max8[i];
    r1_psign     <= r0_psign;
    r1_scnt      <= c1_scnt;
    r1_nan       <= r0_nan;
    r1_pinf      <= r0_pinf;
    r1_ninf      <= r0_ninf;
    r1_is_bf16   <= r0_is_bf16;
    r1_scale_exp <= r0_scale_exp;
  end

  // ==========================================================================
  // M2: product CPA + alignment (BF16 Q2.14 / MX Q2.6<<8) + max-exp (8 -> 2) (-> R2)
  // ==========================================================================
  logic [15:0] c2_prod16 [0:15];
  logic [7:0]  c2_phi [0:15];
  logic signed [9:0] c2_max2 [0:1];

  always_comb begin
    logic [KW-1:0] t;
    for (int i = 0; i < 16; i = i + 1) begin
      t = ks_sum(KW'(r1_slo[i]), KW'(r1_klo[i]), 1'b0);
      c2_prod16[i] = r1_is_bf16 ? t[15:0] : {t[7:0], 8'd0};
      t = ks_sum(KW'(r1_shi[i]), KW'(r1_khi[i]), 1'b0);
      c2_phi[i] = t[7:0];
    end
    c2_max2[0] = smax4(r1_max8[0], r1_max8[1], r1_max8[2], r1_max8[3]);
    c2_max2[1] = smax4(r1_max8[4], r1_max8[5], r1_max8[6], r1_max8[7]);
  end

  ctl_t        ctl2;
  logic [15:0] r2_prod16 [0:15];
  logic [7:0]  r2_phi [0:15];
  logic [31:0] r2_psign;
  logic [5:0]  r2_scnt;
  logic signed [9:0] r2_pexp [0:31];
  logic signed [9:0] r2_max2 [0:1];
  logic        r2_nan, r2_pinf, r2_ninf;
  logic signed [9:0] r2_scale_exp;

  always_ff @(posedge clk) begin
    if (!rst_n) ctl2 <= '0;
    else        ctl2 <= ctl1;
    for (int i = 0; i < 16; i = i + 1) begin
      r2_prod16[i] <= c2_prod16[i];
      r2_phi[i]    <= c2_phi[i];
    end
    for (int i = 0; i < 32; i = i + 1) r2_pexp[i] <= r1_pexp[i];
    r2_max2[0]    <= c2_max2[0];
    r2_max2[1]    <= c2_max2[1];
    r2_psign      <= r1_psign;
    r2_scnt       <= r1_scnt;
    r2_nan        <= r1_nan;
    r2_pinf       <= r1_pinf;
    r2_ninf       <= r1_ninf;
    r2_scale_exp  <= r1_scale_exp;
  end

  // ==========================================================================
  // M3: e_max (2 -> 1)  (-> R3)
  // ==========================================================================
  logic signed [9:0] c3_emax;
  always_comb c3_emax = smax2(r2_max2[0], r2_max2[1]);

  ctl_t        ctl3;
  logic [15:0] r3_prod16 [0:15];
  logic [7:0]  r3_phi [0:15];
  logic [31:0] r3_psign;
  logic [5:0]  r3_scnt;
  logic signed [9:0] r3_pexp [0:31];
  logic signed [9:0] r3_emax;
  logic        r3_nan, r3_pinf, r3_ninf;
  logic signed [9:0] r3_scale_exp;

  always_ff @(posedge clk) begin
    if (!rst_n) ctl3 <= '0;
    else        ctl3 <= ctl2;
    for (int i = 0; i < 16; i = i + 1) begin
      r3_prod16[i] <= r2_prod16[i];
      r3_phi[i]    <= r2_phi[i];
    end
    for (int i = 0; i < 32; i = i + 1) r3_pexp[i] <= r2_pexp[i];
    r3_emax       <= c3_emax;
    r3_psign      <= r2_psign;
    r3_scnt       <= r2_scnt;
    r3_nan        <= r2_nan;
    r3_pinf       <= r2_pinf;
    r3_ninf       <= r2_ninf;
    r3_scale_exp  <= r2_scale_exp;
  end

  // ==========================================================================
  // M4: delta_i = e_max - p_i (saturating), exponent base for the normaliser (-> R4)
  //   base127 = e_max - 27 + scale_exp + 127 = e_max + scale_exp + 100
  // ==========================================================================
  logic [4:0]  c4_delta5 [0:31];
  logic [31:0] c4_dz;
  logic signed [10:0] c4_base127;

  always_comb begin
    logic [KW-1:0] t;
    logic [9:0]    delta;
    for (int i = 0; i < 32; i = i + 1) begin
      t            = ks_sub(KW'(r3_emax), KW'(r3_pexp[i]));
      delta        = t[9:0];
      c4_delta5[i] = delta[4:0];
      c4_dz[i]     = (delta[9:5] != 5'd0) || (delta[4:0] >= 5'd29);
    end
    t          = ks_sum(KW'(r3_emax), KW'(r3_scale_exp), 1'b0);
    t          = ks_sum(t, KW'(100), 1'b0);
    c4_base127 = $signed(t[10:0]);
  end

  ctl_t        ctl4;
  logic [15:0] r4_prod16 [0:15];
  logic [7:0]  r4_phi [0:15];
  logic [31:0] r4_psign;
  logic [5:0]  r4_scnt;
  logic [4:0]  r4_delta5 [0:31];
  logic [31:0] r4_dz;
  logic signed [10:0] r4_base127;
  logic        r4_nan, r4_pinf, r4_ninf;

  always_ff @(posedge clk) begin
    if (!rst_n) ctl4 <= '0;
    else        ctl4 <= ctl3;
    for (int i = 0; i < 16; i = i + 1) begin
      r4_prod16[i] <= r3_prod16[i];
      r4_phi[i]    <= r3_phi[i];
    end
    for (int i = 0; i < 32; i = i + 1) r4_delta5[i] <= c4_delta5[i];
    r4_dz         <= c4_dz;
    r4_base127    <= c4_base127;
    r4_psign      <= r3_psign;
    r4_scnt       <= r3_scnt;
    r4_nan        <= r3_nan;
    r4_pinf       <= r3_pinf;
    r4_ninf       <= r3_ninf;
  end

  // ==========================================================================
  // M5: align (barrel) + one's-complement + CSA levels 1,2  (-> R5)
  //   Exact identity: sum_i (-1)^s_i M_i = sum_i sext36(s_i ? ~M_i : M_i) + popcount(s)
  // ==========================================================================
  logic [35:0] c5_v [0:14];

  always_comb begin
    logic [35:0] t0 [0:31];
    logic [35:0] l1 [0:21];
    logic [35:0] l2 [0:14];
    logic [28:0] wide29, mag29, xored29;

    for (int i = 0; i < 32; i = i + 1) begin
      if (i < 16) wide29 = {r4_prod16[i], 13'd0};
      else        wide29 = {r4_phi[i-16], 21'd0};
      mag29   = r4_dz[i] ? 29'd0 : (wide29 >> r4_delta5[i]);
      xored29 = r4_psign[i] ? (~mag29) : mag29;
      t0[i]   = {{7{r4_psign[i]}}, xored29};
    end

    for (int g = 0; g < 10; g = g + 1)
      csa36(t0[3*g], t0[3*g+1], t0[3*g+2], l1[2*g], l1[2*g+1]);
    l1[20] = t0[30];
    l1[21] = t0[31];

    for (int g = 0; g < 7; g = g + 1)
      csa36(l1[3*g], l1[3*g+1], l1[3*g+2], l2[2*g], l2[2*g+1]);
    l2[14] = l1[21];

    for (int i = 0; i < 15; i = i + 1) c5_v[i] = l2[i];
  end

  ctl_t        ctl5;
  logic [35:0] r5_v [0:14];
  logic [5:0]  r5_scnt;
  logic signed [10:0] r5_base127;
  logic        r5_nan, r5_pinf, r5_ninf;

  always_ff @(posedge clk) begin
    if (!rst_n) ctl5 <= '0;
    else        ctl5 <= ctl4;
    for (int i = 0; i < 15; i = i + 1) r5_v[i] <= c5_v[i];
    r5_scnt       <= r4_scnt;
    r5_base127    <= r4_base127;
    r5_nan        <= r4_nan;
    r5_pinf       <= r4_pinf;
    r5_ninf       <= r4_ninf;
  end

  // ==========================================================================
  // M6: remaining CSA levels (16 -> 2 vectors)  (-> R6)
  // ==========================================================================
  logic [35:0] c6_x, c6_y;

  always_comb begin
    logic [35:0] v0 [0:15];
    logic [35:0] v1 [0:10];
    logic [35:0] v2 [0:7];
    logic [35:0] v3 [0:5];
    logic [35:0] v4 [0:3];
    logic [35:0] v5 [0:2];

    for (int i = 0; i < 15; i = i + 1) v0[i] = r5_v[i];
    v0[15] = {30'd0, r5_scnt};

    for (int g = 0; g < 5; g = g + 1)
      csa36(v0[3*g], v0[3*g+1], v0[3*g+2], v1[2*g], v1[2*g+1]);
    v1[10] = v0[15];

    for (int g = 0; g < 3; g = g + 1)
      csa36(v1[3*g], v1[3*g+1], v1[3*g+2], v2[2*g], v2[2*g+1]);
    v2[6] = v1[9];
    v2[7] = v1[10];

    for (int g = 0; g < 2; g = g + 1)
      csa36(v2[3*g], v2[3*g+1], v2[3*g+2], v3[2*g], v3[2*g+1]);
    v3[4] = v2[6];
    v3[5] = v2[7];

    csa36(v3[0], v3[1], v3[2], v4[0], v4[1]);
    csa36(v3[3], v3[4], v3[5], v4[2], v4[3]);

    csa36(v4[0], v4[1], v4[2], v5[0], v5[1]);
    v5[2] = v4[3];

    csa36(v5[0], v5[1], v5[2], c6_x, c6_y);
  end

  ctl_t        ctl6;
  logic [35:0] r6_x, r6_y;
  logic signed [10:0] r6_base127;
  logic        r6_nan, r6_pinf, r6_ninf;

  always_ff @(posedge clk) begin
    if (!rst_n) ctl6 <= '0;
    else        ctl6 <= ctl5;
    r6_x          <= c6_x;
    r6_y          <= c6_y;
    r6_base127    <= r5_base127;
    r6_nan        <= r5_nan;
    r6_pinf       <= r5_pinf;
    r6_ninf       <= r5_ninf;
  end

  // ==========================================================================
  // M7: dual 36-bit Kogge-Stone CPA (S and S-1 -> |S| without a negate chain)
  //   -S = ~(S - 1) = ~(X + Y + all_ones);  X+Y-1 = KS(~(X^Y), (X|Y)<<1)
  // ==========================================================================
  logic [35:0] csa_sum36;          // exposed for formal: signed 36-bit CSA total
  logic [34:0] c7_abs;
  logic        c7_sign;

  always_comb begin
    logic [KW-1:0] ts, tm;
    ts         = ks_sum(KW'(r6_x), KW'(r6_y), 1'b0);
    tm         = ks_sum(KW'(~(r6_x ^ r6_y)), KW'({(r6_x[34:0] | r6_y[34:0]), 1'b0}), 1'b0);
    csa_sum36  = ts[35:0];
    c7_sign    = ts[35];
    c7_abs     = c7_sign ? ~tm[34:0] : ts[34:0];
  end

  ctl_t        ctl7;
  logic [34:0] r7_abs;
  logic        r7_sign;
  logic signed [10:0] r7_base127;
  logic        r7_nan, r7_pinf, r7_ninf;

  always_ff @(posedge clk) begin
    if (!rst_n) ctl7 <= '0;
    else        ctl7 <= ctl6;
    r7_abs      <= c7_abs;
    r7_sign     <= c7_sign;
    r7_base127  <= r6_base127;
    r7_nan      <= r6_nan;
    r7_pinf     <= r6_pinf;
    r7_ninf     <= r6_ninf;
  end

  // ==========================================================================
  // M8: LZC + normalise + exponent / subnormal-shift arithmetic  (-> R8)
  // ==========================================================================
  logic [34:0] c8_norm;
  logic signed [10:0] c8_expb, c8_subraw;
  logic        c8_zero;

  always_comb begin
    logic [5:0]  lzc_pos, lz6;
    logic        az;
    logic [KW-1:0] t;

    c8_zero = (r7_abs == 35'd0);
    lz6     = lzc64({r7_abs, 29'h1FFF_FFFF}, az);        // leading zeros within 35 bits
    c8_norm = r7_abs << lz6;
    lzc_pos = 6'd34 - lz6;
    t         = ks_sum(KW'(r7_base127), KW'({5'd0, lzc_pos}), 1'b0);
    c8_expb   = $signed(t[10:0]);
    // sub_shift = 1 - exp_biased = (1 - base127) - lzc_pos
    t         = ks_sub(KW'(11'sd1) , KW'(r7_base127));
    t         = ks_sub(t, KW'({5'd0, lzc_pos}));
    c8_subraw = $signed(t[10:0]);
  end

  ctl_t        ctl8;
  logic [34:0] r8_norm;
  logic signed [10:0] r8_expb, r8_subraw;
  logic        r8_sign, r8_zero, r8_nan, r8_pinf, r8_ninf;

  always_ff @(posedge clk) begin
    if (!rst_n) ctl8 <= '0;
    else        ctl8 <= ctl7;
    r8_norm   <= c8_norm;
    r8_expb   <= c8_expb;
    r8_subraw <= c8_subraw;
    r8_sign   <= r7_sign;
    r8_zero   <= c8_zero;
    r8_nan    <= r7_nan;
    r8_pinf   <= r7_pinf;
    r8_ninf   <= r7_ninf;
  end

  // ==========================================================================
  // M9: regime select, subnormal right-shift, g / rs extraction  (-> R9)
  //   cls: 00 normal, 01 subnormal (round), 10 +/-Inf, 11 +/-0 (underflow)
  // ==========================================================================
  logic [22:0] c9_mant;
  logic        c9_g, c9_rs;
  logic [1:0]  c9_cls;
  logic [2:0]  c9_ovr;   // 0 none, 1 QNaN, 2 +Inf, 3 -Inf, 4 +0

  always_comb begin
    logic [33:0] shifted_sub;
    logic [34:0] mask_sub;
    logic        lost_sticky;
    logic [4:0]  sub5;
    logic        ge255, le0, sub_big;

    shifted_sub = 34'd0;
    mask_sub    = 35'd0;
    lost_sticky = 1'b0;
    sub5        = r8_subraw[4:0];
    ge255       = ge_s11(r8_expb, 11'sd255);
    le0         = ge_s11(11'sd0, r8_expb);
    sub_big     = ge_s11(r8_subraw, 11'sd26);

    c9_mant = r8_norm[33:11];
    c9_g    = r8_norm[10];
    c9_rs   = |r8_norm[9:0];
    c9_cls  = 2'b00;

    if (ge255) begin
      c9_cls = 2'b10;
    end else if (le0) begin
      if (sub_big) begin
        c9_cls = 2'b11;
      end else begin
        c9_cls      = 2'b01;
        shifted_sub = 34'(r8_norm >> sub5);
        mask_sub    = (35'd1 << sub5) - 35'd1;
        lost_sticky = |(r8_norm & mask_sub);
        c9_mant     = shifted_sub[33:11];
        c9_g        = shifted_sub[10];
        c9_rs       = (|shifted_sub[9:0]) | lost_sticky;
      end
    end

    if (r8_nan || (r8_pinf && r8_ninf)) c9_ovr = 3'd1;
    else if (r8_pinf)                   c9_ovr = 3'd2;
    else if (r8_ninf)                   c9_ovr = 3'd3;
    else if (r8_zero)                   c9_ovr = 3'd4;
    else                                c9_ovr = 3'd0;
  end

  ctl_t        ctl9;
  logic [22:0] r9_mant;
  logic        r9_g, r9_rs, r9_sign;
  logic [1:0]  r9_cls;
  logic [2:0]  r9_ovr;
  logic [7:0]  r9_exp8;

  always_ff @(posedge clk) begin
    if (!rst_n) ctl9 <= '0;
    else        ctl9 <= ctl8;
    r9_mant <= c9_mant;
    r9_g    <= c9_g;
    r9_rs   <= c9_rs;
    r9_cls  <= c9_cls;
    r9_ovr  <= c9_ovr;
    r9_sign <= r8_sign;
    r9_exp8 <= r8_expb[7:0];
  end

  // ==========================================================================
  // M10: RTNE round + pack + special override -> dot FP32  (-> R10)
  // ==========================================================================
  logic [31:0] c10_dot;

  always_comb begin
    logic        round_up, carry_m;
    logic [22:0] mant_inc;
    logic [7:0]  exp_inc;
    logic [KW-1:0] t;
    logic [31:0] res;

    round_up = r9_g & (r9_rs | r9_mant[0]);
    carry_m  = round_up & (&r9_mant);
    t        = ks_sum(KW'(r9_mant), KW'(0), round_up);
    mant_inc = t[22:0];
    t        = ks_sum(KW'(r9_exp8), KW'(0), carry_m);
    exp_inc  = t[7:0];

    unique case (r9_cls)
      2'b00:   res = (carry_m && (r9_exp8 == 8'd254)) ? {r9_sign, 8'hFF, 23'd0}
                                                      : {r9_sign, exp_inc, mant_inc};
      2'b01:   res = carry_m ? {r9_sign, 8'd1, mant_inc} : {r9_sign, 8'd0, mant_inc};
      2'b10:   res = {r9_sign, 8'hFF, 23'd0};
      default: res = {r9_sign, 31'd0};
    endcase

    unique case (r9_ovr)
      3'd1:    c10_dot = FP32_QNAN;
      3'd2:    c10_dot = FP32_POS_INF;
      3'd3:    c10_dot = FP32_NEG_INF;
      3'd4:    c10_dot = FP32_POS_ZERO;
      default: c10_dot = res;
    endcase
  end

  ctl_t        ctl10;
  logic [31:0] r10_dot;

  always_ff @(posedge clk) begin
    if (!rst_n) ctl10 <= '0;
    else        ctl10 <= ctl9;
    r10_dot <= c10_dot;
  end

  // ==========================================================================
  // A1..A6: interleaved FP32 master accumulator (6 slots, 6-stage adder)
  // ==========================================================================
  logic [31:0] acc_slots [0:ACC_SLOTS-1];
  logic [31:0] acc_rd, add_a, add_b, add_y;

  always_comb begin
    unique case (ctl10.slot)
      3'd1:    acc_rd = acc_slots[1];
      3'd2:    acc_rd = acc_slots[2];
      3'd3:    acc_rd = acc_slots[3];
      3'd4:    acc_rd = acc_slots[4];
      3'd5:    acc_rd = acc_slots[5];
      default: acc_rd = acc_slots[0];
    endcase
    add_a = (ctl10.clr && ctl10.en) ? FP32_POS_ZERO : acc_rd;
    add_b = ctl10.en ? r10_dot : FP32_POS_ZERO;   // en=0: acc + (+0) == acc (acc is never -0)
  end

  cm1_fp32_add_pipe u_acc_add (
    .clk (clk),
    .a   (add_a),
    .b   (add_b),
    .y   (add_y)
  );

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
      ctl_a1 <= ctl10;
      ctl_a2 <= ctl_a1;
      ctl_a3 <= ctl_a2;
      ctl_a4 <= ctl_a3;
      ctl_a5 <= ctl_a4;
    end
    dd[0] <= r10_dot;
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

endmodule : mx_bdpu_lane
