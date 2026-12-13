// ============================================================================
// Chongming-1 (CM1-DUV) — Philox-Seeded Xoroshiro64+ PRNG + Block-32 E8M0
//                         Scale Extractor + RTNE / Stochastic Rounding Unit
// Charter v0.1.0 | IEEE 1800-2017 | Synthesizable for ASAP7 7nm @ 1.5 GHz
//
// Features:
//   - 8 independent Xoroshiro64+ PRNG lanes initialized via Philox Weyl constants
//     (producing 32 x 8-bit independent random thresholds per cycle, II=1)
//   - 5-level block-32 E8M0 max-exponent extractor (with optional scale_override)
//   - Compact Unified Grid-Index Quantizer supporting:
//       FMT_MXFP4_E2M1, FMT_MXFP6_E3M2, FMT_MXFP6_E2M3,
//       FMT_MXFP8_E4M3, FMT_MXFP8_E5M2
//   - Exact RTNE (full 23-bit sticky) and provably grid-bracketing 8-bit SR
//   - 3-stage pipeline (II=1)
// ============================================================================
module sr_philox
  import pkg_cm1_types::*;
(
  input  logic          clk,
  input  logic          rst_n,
  input  logic          valid_in,
  input  logic [1023:0] x_in,              // 32 x IEEE-754 FP32 elements
  input  cm1_fmt_e      fmt,               // Target OCP MX format (0..4)
  input  logic          sr_en,             // 0 = RTNE, 1 = 8-bit Stochastic Rounding
  input  logic          scale_override_en, // 1 = force scale_override
  input  logic [7:0]    scale_override,
  input  logic          seed_load,         // Pulse to load seed_in into PRNG bank
  input  logic [63:0]   seed_in,
  output logic          valid_out,
  output logic [7:0]    scale_e8m0_out,
  output logic [255:0]  q_out              // 32 x 8-bit zero-extended OCP MX codes
);

  localparam logic [63:0] DEFAULT_SEED = 64'h1234_5678_9ABC_DEF0;
  localparam logic [31:0] WEYL_LO      = 32'h9E37_79B9;
  localparam logic [31:0] WEYL_HI      = 32'hBB67_AE85;

  function automatic logic [31:0] rotl32(input logic [31:0] x, input int k);
    return (x << k) | (x >> (32 - k));
  endfunction

  // --------------------------------------------------------------------------
  // 8-Lane Xoroshiro64+ PRNG Bank (32 x 8-bit independent thresholds/cycle)
  // --------------------------------------------------------------------------
  logic [31:0] prng_s0 [0:7];
  logic [31:0] prng_s1 [0:7];
  logic [7:0]  prng_rand8 [0:31];

  always_comb begin
    for (int k = 0; k < 8; k = k + 1) begin
      logic [31:0] r32;
      r32                = prng_s0[k] + prng_s1[k];
      prng_rand8[4*k]    = r32[7:0];
      prng_rand8[4*k+1]  = r32[15:8];
      prng_rand8[4*k+2]  = r32[23:16];
      prng_rand8[4*k+3]  = r32[31:24];
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      for (int k = 0; k < 8; k = k + 1) begin
        prng_s0[k] <= (DEFAULT_SEED[31:0]  ^ (WEYL_LO * 32'(k + 1))) | (32'd1 << k);
        prng_s1[k] <= (DEFAULT_SEED[63:32] ^ (WEYL_HI * 32'(k + 1))) ^ 32'hA5A5_5A5A;
      end
    end else if (seed_load) begin
      for (int k = 0; k < 8; k = k + 1) begin
        prng_s0[k] <= (seed_in[31:0]  ^ (WEYL_LO * 32'(k + 1))) | (32'd1 << k);
        prng_s1[k] <= (seed_in[63:32] ^ (WEYL_HI * 32'(k + 1))) ^ 32'hA5A5_5A5A;
      end
    end else if (valid_in && sr_en) begin
      for (int k = 0; k < 8; k = k + 1) begin
        logic [31:0] t;
        t          = prng_s1[k] ^ prng_s0[k];
        prng_s0[k] <= rotl32(prng_s0[k], 26) ^ t ^ (t << 9);
        prng_s1[k] <= rotl32(t, 13);
      end
    end
  end

  // ==========================================================================
  // STAGE 0 -> STAGE 1: Block-32 E8M0 Max-Exp Extractor + Compact Pre-Unpack
  //   Stores only top 11 mantissa bits + 1 sticky bit per lane (exact for all
  //   formats with mbits<=3 + 8-bit SR + exact RTNE sticky!).
  // ==========================================================================
  logic [7:0]  c_scale_e8m0;
  logic [31:0] c_sign, c_is_zero, c_is_sub_fp32, c_is_inf, c_is_nan;
  logic [7:0]  c_exp_fp32 [0:31];
  logic [10:0] c_m11      [0:31]; // top 11 bits of FP32 mantissa [22:12]
  logic [31:0] c_m_lo_stk;        // |mant[11:0]

  always_comb begin
    logic [7:0] eff_e [0:31];
    logic [7:0] m1 [0:15], m2 [0:7], m3 [0:3], m4 [0:1], max_e;
    logic [7:0] emax_unb;
    logic [8:0] scale_diff;

    for (int i = 0; i < 32; i = i + 1) begin
      logic [31:0] u;
      logic [7:0]  e;
      logic [22:0] m;
      u = x_in[32*i +: 32];
      e = u[30:23];
      m = u[22:0];

      c_sign[i]        = u[31];
      c_exp_fp32[i]    = e;
      c_m11[i]         = m[22:12];
      c_m_lo_stk[i]    = |m[11:0];
      c_is_nan[i]      = (e == 8'hFF) && (m != 23'd0);
      c_is_inf[i]      = (e == 8'hFF) && (m == 23'd0);
      c_is_zero[i]     = (e == 8'd0)  && (m == 23'd0);
      c_is_sub_fp32[i] = (e == 8'd0)  && (m != 23'd0);
      eff_e[i]         = (e == 8'hFF) ? 8'd0 : e;
    end

    for (int i = 0; i < 16; i = i + 1) m1[i] = (eff_e[2*i] >= eff_e[2*i+1]) ? eff_e[2*i] : eff_e[2*i+1];
    for (int i = 0; i < 8;  i = i + 1) m2[i] = (m1[2*i] >= m1[2*i+1]) ? m1[2*i] : m1[2*i+1];
    for (int i = 0; i < 4;  i = i + 1) m3[i] = (m2[2*i] >= m2[2*i+1]) ? m2[2*i] : m2[2*i+1];
    for (int i = 0; i < 2;  i = i + 1) m4[i] = (m3[2*i] >= m3[2*i+1]) ? m3[2*i] : m3[2*i+1];
    max_e = (m4[0] >= m4[1]) ? m4[0] : m4[1];

    unique case (fmt)
      FMT_MXFP4_E2M1: emax_unb = 8'd2;
      FMT_MXFP6_E3M2: emax_unb = 8'd4;
      FMT_MXFP6_E2M3: emax_unb = 8'd2;
      FMT_MXFP8_E4M3: emax_unb = 8'd8;
      FMT_MXFP8_E5M2: emax_unb = 8'd15;
      default:        emax_unb = 8'd8;
    endcase

    scale_diff = 9'd0;
    if (scale_override_en) begin
      c_scale_e8m0 = scale_override;
    end else if (max_e <= emax_unb) begin
      c_scale_e8m0 = 8'd0;
    end else begin
      scale_diff   = {1'b0, max_e} - {1'b0, emax_unb};
      c_scale_e8m0 = (scale_diff > 9'd254) ? 8'd254 : scale_diff[7:0];
    end
  end

  logic        valid_s1, sr_en_s1;
  cm1_fmt_e    fmt_s1;
  logic [7:0]  scale_s1;
  logic [31:0] sign_s1, is_zero_s1, is_sub_s1, is_inf_s1, is_nan_s1, m_lo_stk_s1;
  logic [7:0]  exp_s1   [0:31];
  logic [10:0] m11_s1   [0:31];
  logic [7:0]  rand8_s1 [0:31];

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      valid_s1    <= 1'b0;
      sr_en_s1    <= 1'b0;
      fmt_s1      <= FMT_MXFP4_E2M1;
      scale_s1    <= 8'd0;
      sign_s1     <= 32'd0;
      is_zero_s1  <= 32'd0;
      is_sub_s1   <= 32'd0;
      is_inf_s1   <= 32'd0;
      is_nan_s1   <= 32'd0;
      m_lo_stk_s1 <= 32'd0;
      for (int i = 0; i < 32; i = i + 1) begin
        exp_s1[i]   <= 8'd0;
        m11_s1[i]   <= 11'd0;
        rand8_s1[i] <= 8'd0;
      end
    end else begin
      valid_s1    <= valid_in;
      sr_en_s1    <= sr_en;
      fmt_s1      <= fmt;
      scale_s1    <= c_scale_e8m0;
      sign_s1     <= c_sign;
      is_zero_s1  <= c_is_zero;
      is_sub_s1   <= c_is_sub_fp32;
      is_inf_s1   <= c_is_inf;
      is_nan_s1   <= c_is_nan;
      m_lo_stk_s1 <= c_m_lo_stk;
      for (int i = 0; i < 32; i = i + 1) begin
        exp_s1[i]   <= c_exp_fp32[i];
        m11_s1[i]   <= c_m11[i];
        rand8_s1[i] <= prng_rand8[i];
      end
    end
  end

  // ==========================================================================
  // STAGE 1 -> STAGE 2: Compact Relative Exponent Alignment & Grid Extraction
  // ==========================================================================
  logic [31:0] c_bypass_s2;
  logic [7:0]  c_bypass_code_s2 [0:31];
  logic [6:0]  c_floor_code_s2  [0:31];
  logic [7:0]  c_frac8_s2       [0:31];
  logic [31:0] c_sticky_s2;
  logic [31:0] c_lsb_s2;

  always_comb begin
    logic [4:0] fmt_bias, fmt_emax_b;
    logic [1:0] fmt_mbits;
    logic [6:0] max_mag;
    logic [2:0] sign_sh;

    unique case (fmt_s1)
      FMT_MXFP4_E2M1: begin fmt_bias = 5'd1;  fmt_emax_b = 5'd3;  fmt_mbits = 2'd1; max_mag = 7'h07; sign_sh = 3'd3; end
      FMT_MXFP6_E3M2: begin fmt_bias = 5'd3;  fmt_emax_b = 5'd7;  fmt_mbits = 2'd2; max_mag = 7'h1F; sign_sh = 3'd5; end
      FMT_MXFP6_E2M3: begin fmt_bias = 5'd1;  fmt_emax_b = 5'd3;  fmt_mbits = 2'd3; max_mag = 7'h1F; sign_sh = 3'd5; end
      FMT_MXFP8_E4M3: begin fmt_bias = 5'd7;  fmt_emax_b = 5'd15; fmt_mbits = 2'd3; max_mag = 7'h7E; sign_sh = 3'd7; end
      FMT_MXFP8_E5M2: begin fmt_bias = 5'd15; fmt_emax_b = 5'd30; fmt_mbits = 2'd2; max_mag = 7'h7B; sign_sh = 3'd7; end
      default:        begin fmt_bias = 5'd7;  fmt_emax_b = 5'd15; fmt_mbits = 2'd3; max_mag = 7'h7E; sign_sh = 3'd7; end
    endcase

    for (int i = 0; i < 32; i = i + 1) begin
      logic signed [9:0] e_tgt, sh;
      logic [2:0]  m_keep;
      logic [11:0] sig12;
      logic [13:0] wide14, sub_mask;
      logic [12:0] sub_val;
      logic        sub_lost, extra_sticky;
      logic [7:0]  sgn_bit_pos;

      e_tgt                = 10'sd0;
      sh                   = 10'sd0;
      m_keep               = 3'd0;
      sig12                = {1'b1, m11_s1[i]};
      wide14               = 14'd0;
      sub_val              = 13'd0;
      sub_mask             = 14'd0;
      sub_lost             = 1'b0;
      extra_sticky         = 1'b0;
      sgn_bit_pos          = {7'd0, sign_s1[i]} << sign_sh;

      c_bypass_s2[i]       = 1'b0;
      c_bypass_code_s2[i]  = 8'd0;
      c_floor_code_s2[i]   = 7'd0;
      c_frac8_s2[i]        = 8'd0;
      c_sticky_s2[i]       = 1'b0;
      c_lsb_s2[i]          = 1'b0;

      if (is_nan_s1[i]) begin
        c_bypass_s2[i] = 1'b1;
        if (fmt_s1 == FMT_MXFP8_E4M3)      c_bypass_code_s2[i] = {sign_s1[i], 7'h7F};
        else if (fmt_s1 == FMT_MXFP8_E5M2) c_bypass_code_s2[i] = {sign_s1[i], 7'h7D};
        else                               c_bypass_code_s2[i] = sgn_bit_pos | {1'b0, max_mag};
      end else if (is_inf_s1[i]) begin
        c_bypass_s2[i] = 1'b1;
        if (fmt_s1 == FMT_MXFP8_E5M2)      c_bypass_code_s2[i] = {sign_s1[i], 7'h7C};
        else                               c_bypass_code_s2[i] = sgn_bit_pos | {1'b0, max_mag};
      end else if (is_zero_s1[i]) begin
        c_bypass_s2[i]      = 1'b1;
        c_bypass_code_s2[i] = sgn_bit_pos;
      end else if (is_sub_s1[i]) begin
        // FP32 subnormal (< 2^-126): strictly between 0 and smallest MX grid point
        // (unless scale_e8m0 == 0, still cleanly bracketed in [0, smallest_sub])
        c_floor_code_s2[i] = 7'd0;
        c_frac8_s2[i]      = 8'd0;
        c_sticky_s2[i]     = 1'b1;
        c_lsb_s2[i]        = 1'b0;
      end else begin
        e_tgt = $signed({2'b00, exp_s1[i]})
                - $signed({2'b00, scale_s1})
                + $signed({5'd0, fmt_bias});

        if (e_tgt > $signed({5'd0, fmt_emax_b})) begin
          c_bypass_s2[i]      = 1'b1;
          c_bypass_code_s2[i] = sgn_bit_pos | {1'b0, max_mag};
        end else if (e_tgt >= 10'sd1) begin
          unique case (fmt_mbits)
            2'd1: begin
              m_keep        = {2'b00, m11_s1[i][10]};
              c_frac8_s2[i] = m11_s1[i][9:2];
              extra_sticky  = (|m11_s1[i][1:0]) | m_lo_stk_s1[i];
            end
            2'd2: begin
              m_keep        = {1'b0, m11_s1[i][10:9]};
              c_frac8_s2[i] = m11_s1[i][8:1];
              extra_sticky  = m11_s1[i][0] | m_lo_stk_s1[i];
            end
            default: begin // 3
              m_keep        = m11_s1[i][10:8];
              c_frac8_s2[i] = m11_s1[i][7:0];
              extra_sticky  = m_lo_stk_s1[i];
            end
          endcase
          c_floor_code_s2[i] = ({2'b00, e_tgt[4:0]} << fmt_mbits) | {4'd0, m_keep};
          c_sticky_s2[i]     = extra_sticky;
          c_lsb_s2[i]        = m_keep[0];
        end else begin
          sh = 10'sd1 - e_tgt;
          if (sh >= 10'sd13) begin
            c_floor_code_s2[i] = 7'd0;
            c_frac8_s2[i]      = 8'd0;
            c_sticky_s2[i]     = 1'b1;
            c_lsb_s2[i]        = 1'b0;
          end else begin
            // wide14: bit 13 is 1.0 (implicit 1), bits [12:2] are m11, bits [1:0] are 0
            wide14   = {sig12, 2'b00};
            sub_val  = 13'(wide14 >> sh[3:0]);
            sub_mask = (14'd1 << sh[3:0]) - 14'd1;
            sub_lost = (|(wide14 & sub_mask)) | m_lo_stk_s1[i];
            unique case (fmt_mbits)
              2'd1: begin
                m_keep        = {2'b00, sub_val[12]};
                c_frac8_s2[i] = sub_val[11:4];
                extra_sticky  = (|sub_val[3:0]) | sub_lost;
              end
              2'd2: begin
                m_keep        = {1'b0, sub_val[12:11]};
                c_frac8_s2[i] = sub_val[10:3];
                extra_sticky  = (|sub_val[2:0]) | sub_lost;
              end
              default: begin // 3
                m_keep        = sub_val[12:10];
                c_frac8_s2[i] = sub_val[9:2];
                extra_sticky  = (|sub_val[1:0]) | sub_lost;
              end
            endcase
            c_floor_code_s2[i] = {4'd0, m_keep};
            c_sticky_s2[i]     = extra_sticky;
            c_lsb_s2[i]        = m_keep[0];
          end
        end
      end
    end
  end

  logic        valid_s2, sr_en_s2;
  cm1_fmt_e    fmt_s2;
  logic [7:0]  scale_s2;
  logic [31:0] sign_s2, bypass_s2, sticky_s2, lsb_s2;
  logic [7:0]  bypass_code_s2 [0:31];
  logic [6:0]  floor_code_s2  [0:31];
  logic [7:0]  frac8_s2       [0:31];
  logic [7:0]  rand8_s2       [0:31];

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      valid_s2  <= 1'b0;
      sr_en_s2  <= 1'b0;
      fmt_s2    <= FMT_MXFP4_E2M1;
      scale_s2  <= 8'd0;
      sign_s2   <= 32'd0;
      bypass_s2 <= 32'd0;
      sticky_s2 <= 32'd0;
      lsb_s2    <= 32'd0;
      for (int i = 0; i < 32; i = i + 1) begin
        bypass_code_s2[i] <= 8'd0;
        floor_code_s2[i]  <= 7'd0;
        frac8_s2[i]       <= 8'd0;
        rand8_s2[i]       <= 8'd0;
      end
    end else begin
      valid_s2  <= valid_s1;
      sr_en_s2  <= sr_en_s1;
      fmt_s2    <= fmt_s1;
      scale_s2  <= scale_s1;
      sign_s2   <= sign_s1;
      bypass_s2 <= c_bypass_s2;
      sticky_s2 <= c_sticky_s2;
      lsb_s2    <= c_lsb_s2;
      for (int i = 0; i < 32; i = i + 1) begin
        bypass_code_s2[i] <= c_bypass_code_s2[i];
        floor_code_s2[i]  <= c_floor_code_s2[i];
        frac8_s2[i]       <= c_frac8_s2[i];
        rand8_s2[i]       <= rand8_s1[i];
      end
    end
  end

  // ==========================================================================
  // STAGE 2 -> STAGE 3: RTNE / 8-bit SR Round Decision, Saturate & Output Pack
  // ==========================================================================
  logic [255:0] c_q_out;

  always_comb begin
    logic [6:0] max_mag;
    logic [2:0] sign_sh;

    unique case (fmt_s2)
      FMT_MXFP4_E2M1: begin max_mag = 7'h07; sign_sh = 3'd3; end
      FMT_MXFP6_E3M2: begin max_mag = 7'h1F; sign_sh = 3'd5; end
      FMT_MXFP6_E2M3: begin max_mag = 7'h1F; sign_sh = 3'd5; end
      FMT_MXFP8_E4M3: begin max_mag = 7'h7E; sign_sh = 3'd7; end
      FMT_MXFP8_E5M2: begin max_mag = 7'h7B; sign_sh = 3'd7; end
      default:        begin max_mag = 7'h7E; sign_sh = 3'd7; end
    endcase

    for (int i = 0; i < 32; i = i + 1) begin
      logic       round_up;
      logic [7:0] cand_code;
      logic [6:0] mag_final;
      logic [7:0] sgn_bit_pos;

      round_up    = 1'b0;
      cand_code   = 8'd0;
      mag_final   = 7'd0;
      sgn_bit_pos = 8'd0;

      if (bypass_s2[i]) begin
        c_q_out[8*i +: 8] = bypass_code_s2[i];
      end else begin
        if (sr_en_s2) begin
          round_up = (frac8_s2[i] > rand8_s2[i])
                     || ((frac8_s2[i] == rand8_s2[i]) && sticky_s2[i]);
        end else begin
          round_up = frac8_s2[i][7]
                     && ((|frac8_s2[i][6:0]) || sticky_s2[i] || lsb_s2[i]);
        end
        cand_code         = {1'b0, floor_code_s2[i]} + {7'd0, round_up};
        mag_final         = (cand_code > {1'b0, max_mag}) ? max_mag : cand_code[6:0];
        sgn_bit_pos       = {7'd0, sign_s2[i]} << sign_sh;
        c_q_out[8*i +: 8] = sgn_bit_pos | {1'b0, mag_final};
      end
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      valid_out      <= 1'b0;
      scale_e8m0_out <= 8'd0;
      q_out          <= 256'd0;
    end else begin
      valid_out      <= valid_s2;
      scale_e8m0_out <= scale_s2;
      q_out          <= c_q_out;
    end
  end

endmodule : sr_philox
