// ============================================================================
// Chongming-1 (CM1-DUV) — Philox-Seeded Xoroshiro64+ PRNG + Block-32 E8M0
//                         Scale Extractor + RTNE / Stochastic Rounding Unit
// Charter v0.1.0 | IEEE 1800-2017 | Wave 2C timing-closure pipeline (II=1)
//
// Bit-exact to verif/golden/bit_exact_ops.py::sr_philox_quantize_block.
//   C0 unpack + max-exp L1,L2 | C1 max-exp L3,L4 | C2 max-exp L5 + E8M0 scale
//   C3 relative exponent / regime flags | C4 grid extract (floor/frac/sticky)
//   C5 RTNE / 8-bit SR round, saturate, pack          (SR_PHILOX_LATENCY = 6)
// The Xoroshiro64+ bank advances when the beat is in stage C4 (in beat order),
// so seed_load must be pulsed while the pipeline is idle (same as the golden
// "one step per SR block" model).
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

  function automatic logic [7:0] umax8(input logic [7:0] x, input logic [7:0] y);
    return (x >= y) ? x : y;
  endfunction

  // --------------------------------------------------------------------------
  // 8-Lane Xoroshiro64+ PRNG Bank (32 x 8-bit independent thresholds/beat)
  // --------------------------------------------------------------------------
  logic [31:0] prng_s0 [0:7];
  logic [31:0] prng_s1 [0:7];
  logic [7:0]  prng_rand8 [0:31];
  logic        prng_adv;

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
    end else if (prng_adv) begin
      for (int k = 0; k < 8; k = k + 1) begin
        logic [31:0] t;
        t          = prng_s1[k] ^ prng_s0[k];
        prng_s0[k] <= rotl32(prng_s0[k], 26) ^ t ^ (t << 9);
        prng_s1[k] <= rotl32(t, 13);
      end
    end
  end

  // ==========================================================================
  // C0: unpack + max-exponent levels 1,2   (-> R0)
  // ==========================================================================
  logic [31:0] c0_sign, c0_nan, c0_inf, c0_zero, c0_sub, c0_mstk;
  logic [7:0]  c0_exp [0:31];
  logic [10:0] c0_m11 [0:31];
  logic [7:0]  c0_max8 [0:7];

  always_comb begin
    logic [7:0] eff [0:31];
    logic [7:0] l1 [0:15];
    for (int i = 0; i < 32; i = i + 1) begin
      logic [31:0] u;
      logic [7:0]  e;
      logic [22:0] m;
      u = x_in[32*i +: 32];
      e = u[30:23];
      m = u[22:0];
      c0_sign[i] = u[31];
      c0_exp[i]  = e;
      c0_m11[i]  = m[22:12];
      c0_mstk[i] = |m[11:0];
      c0_nan[i]  = (e == 8'hFF) && (m != 23'd0);
      c0_inf[i]  = (e == 8'hFF) && (m == 23'd0);
      c0_zero[i] = (e == 8'd0)  && (m == 23'd0);
      c0_sub[i]  = (e == 8'd0)  && (m != 23'd0);
      eff[i]     = (e == 8'hFF) ? 8'd0 : e;
    end
    for (int i = 0; i < 16; i = i + 1) l1[i] = umax8(eff[2*i], eff[2*i+1]);
    for (int i = 0; i < 8; i = i + 1)  c0_max8[i] = umax8(l1[2*i], l1[2*i+1]);
  end

  logic        v0, sr0, ovr_en0;
  cm1_fmt_e    fmt0;
  logic [7:0]  ovr0;
  logic [31:0] r0_sign, r0_nan, r0_inf, r0_zero, r0_sub, r0_mstk;
  logic [7:0]  r0_exp [0:31];
  logic [10:0] r0_m11 [0:31];
  logic [7:0]  r0_max8 [0:7];

  always_ff @(posedge clk) begin
    if (!rst_n) v0 <= 1'b0;
    else        v0 <= valid_in;
    sr0     <= sr_en;
    fmt0    <= fmt;
    ovr_en0 <= scale_override_en;
    ovr0    <= scale_override;
    r0_sign <= c0_sign;
    r0_nan  <= c0_nan;
    r0_inf  <= c0_inf;
    r0_zero <= c0_zero;
    r0_sub  <= c0_sub;
    r0_mstk <= c0_mstk;
    for (int i = 0; i < 32; i = i + 1) begin
      r0_exp[i] <= c0_exp[i];
      r0_m11[i] <= c0_m11[i];
    end
    for (int i = 0; i < 8; i = i + 1) r0_max8[i] <= c0_max8[i];
  end

  // ==========================================================================
  // C1: max-exponent levels 3,4   (-> R1)
  // ==========================================================================
  logic [7:0] c1_max2 [0:1];

  always_comb begin
    logic [7:0] l3 [0:3];
    for (int i = 0; i < 4; i = i + 1) l3[i] = umax8(r0_max8[2*i], r0_max8[2*i+1]);
    c1_max2[0] = umax8(l3[0], l3[1]);
    c1_max2[1] = umax8(l3[2], l3[3]);
  end

  logic        v1, sr1, ovr_en1;
  cm1_fmt_e    fmt1;
  logic [7:0]  ovr1;
  logic [31:0] r1_sign, r1_nan, r1_inf, r1_zero, r1_sub, r1_mstk;
  logic [7:0]  r1_exp [0:31];
  logic [10:0] r1_m11 [0:31];
  logic [7:0]  r1_max2 [0:1];

  always_ff @(posedge clk) begin
    if (!rst_n) v1 <= 1'b0;
    else        v1 <= v0;
    sr1     <= sr0;
    fmt1    <= fmt0;
    ovr_en1 <= ovr_en0;
    ovr1    <= ovr0;
    r1_sign <= r0_sign;
    r1_nan  <= r0_nan;
    r1_inf  <= r0_inf;
    r1_zero <= r0_zero;
    r1_sub  <= r0_sub;
    r1_mstk <= r0_mstk;
    for (int i = 0; i < 32; i = i + 1) begin
      r1_exp[i] <= r0_exp[i];
      r1_m11[i] <= r0_m11[i];
    end
    r1_max2[0] <= c1_max2[0];
    r1_max2[1] <= c1_max2[1];
  end

  // ==========================================================================
  // C2: max-exponent level 5 + shared E8M0 scale   (-> R2)
  // ==========================================================================
  logic [7:0] c2_scale;

  always_comb begin
    logic [7:0] max_e, emax_unb;
    logic [8:0] scale_diff;
    max_e = umax8(r1_max2[0], r1_max2[1]);
    unique case (fmt1)
      FMT_MXFP4_E2M1: emax_unb = 8'd2;
      FMT_MXFP6_E3M2: emax_unb = 8'd4;
      FMT_MXFP6_E2M3: emax_unb = 8'd2;
      FMT_MXFP8_E4M3: emax_unb = 8'd8;
      FMT_MXFP8_E5M2: emax_unb = 8'd15;
      default:        emax_unb = 8'd8;
    endcase
    scale_diff = {1'b0, max_e} - {1'b0, emax_unb};
    if (ovr_en1)                c2_scale = ovr1;
    else if (max_e <= emax_unb) c2_scale = 8'd0;
    else                        c2_scale = (scale_diff > 9'd254) ? 8'd254 : scale_diff[7:0];
  end

  logic        v2, sr2;
  cm1_fmt_e    fmt2;
  logic [7:0]  r2_scale;
  logic [31:0] r2_sign, r2_nan, r2_inf, r2_zero, r2_sub, r2_mstk;
  logic [7:0]  r2_exp [0:31];
  logic [10:0] r2_m11 [0:31];

  always_ff @(posedge clk) begin
    if (!rst_n) v2 <= 1'b0;
    else        v2 <= v1;
    sr2      <= sr1;
    fmt2     <= fmt1;
    r2_scale <= c2_scale;
    r2_sign  <= r1_sign;
    r2_nan   <= r1_nan;
    r2_inf   <= r1_inf;
    r2_zero  <= r1_zero;
    r2_sub   <= r1_sub;
    r2_mstk  <= r1_mstk;
    for (int i = 0; i < 32; i = i + 1) begin
      r2_exp[i] <= r1_exp[i];
      r2_m11[i] <= r1_m11[i];
    end
  end

  // ==========================================================================
  // C3: relative exponent and regime flags   (-> R3)
  // ==========================================================================
  logic [31:0] c3_ovf, c3_nrm, c3_shbig;
  logic [4:0]  c3_e5  [0:31];
  logic [3:0]  c3_sh4 [0:31];

  always_comb begin
    logic signed [9:0] bias_s, emax_s, t_s, e_tgt, sh;
    unique case (fmt2)
      FMT_MXFP4_E2M1: begin bias_s = 10'sd1;  emax_s = 10'sd3;  end
      FMT_MXFP6_E3M2: begin bias_s = 10'sd3;  emax_s = 10'sd7;  end
      FMT_MXFP6_E2M3: begin bias_s = 10'sd1;  emax_s = 10'sd3;  end
      FMT_MXFP8_E4M3: begin bias_s = 10'sd7;  emax_s = 10'sd15; end
      FMT_MXFP8_E5M2: begin bias_s = 10'sd15; emax_s = 10'sd30; end
      default:        begin bias_s = 10'sd7;  emax_s = 10'sd15; end
    endcase
    t_s = $signed({2'b00, r2_scale}) - bias_s;               // scale - bias
    for (int i = 0; i < 32; i = i + 1) begin
      e_tgt         = $signed({2'b00, r2_exp[i]}) - t_s;     // exp - scale + bias
      sh            = (t_s + 10'sd1) - $signed({2'b00, r2_exp[i]});  // 1 - e_tgt
      c3_ovf[i]     = (e_tgt > emax_s);
      c3_nrm[i]     = (e_tgt >= 10'sd1);
      c3_e5[i]      = e_tgt[4:0];
      c3_shbig[i]   = (sh >= 10'sd13);
      c3_sh4[i]     = sh[3:0];
    end
  end

  logic        v3, sr3;
  cm1_fmt_e    fmt3;
  logic [7:0]  r3_scale;
  logic [31:0] r3_sign, r3_nan, r3_inf, r3_zero, r3_sub, r3_mstk, r3_ovf, r3_nrm, r3_shbig;
  logic [10:0] r3_m11 [0:31];
  logic [4:0]  r3_e5  [0:31];
  logic [3:0]  r3_sh4 [0:31];

  always_ff @(posedge clk) begin
    if (!rst_n) v3 <= 1'b0;
    else        v3 <= v2;
    sr3      <= sr2;
    fmt3     <= fmt2;
    r3_scale <= r2_scale;
    r3_sign  <= r2_sign;
    r3_nan   <= r2_nan;
    r3_inf   <= r2_inf;
    r3_zero  <= r2_zero;
    r3_sub   <= r2_sub;
    r3_mstk  <= r2_mstk;
    r3_ovf   <= c3_ovf;
    r3_nrm   <= c3_nrm;
    r3_shbig <= c3_shbig;
    for (int i = 0; i < 32; i = i + 1) begin
      r3_m11[i] <= r2_m11[i];
      r3_e5[i]  <= c3_e5[i];
      r3_sh4[i] <= c3_sh4[i];
    end
  end

  // ==========================================================================
  // C4: grid extraction (floor code / frac8 / sticky / lsb) + PRNG capture (-> R4)
  // ==========================================================================
  logic [31:0] c4_bypass, c4_sticky, c4_lsb;
  logic [7:0]  c4_bypass_code [0:31];
  logic [6:0]  c4_floor [0:31];
  logic [7:0]  c4_frac8 [0:31];

  always_comb begin
    logic [1:0] fmt_mbits;
    logic [6:0] max_mag;
    logic [2:0] sign_sh;

    unique case (fmt3)
      FMT_MXFP4_E2M1: begin fmt_mbits = 2'd1; max_mag = 7'h07; sign_sh = 3'd3; end
      FMT_MXFP6_E3M2: begin fmt_mbits = 2'd2; max_mag = 7'h1F; sign_sh = 3'd5; end
      FMT_MXFP6_E2M3: begin fmt_mbits = 2'd3; max_mag = 7'h1F; sign_sh = 3'd5; end
      FMT_MXFP8_E4M3: begin fmt_mbits = 2'd3; max_mag = 7'h7E; sign_sh = 3'd7; end
      FMT_MXFP8_E5M2: begin fmt_mbits = 2'd2; max_mag = 7'h7B; sign_sh = 3'd7; end
      default:        begin fmt_mbits = 2'd3; max_mag = 7'h7E; sign_sh = 3'd7; end
    endcase

    for (int i = 0; i < 32; i = i + 1) begin
      logic [2:0]  m_keep;
      logic [11:0] sig12;
      logic [13:0] wide14, sub_mask;
      logic [12:0] sub_val;
      logic        sub_lost, extra_sticky;
      logic [7:0]  sgn_bit_pos;

      m_keep        = 3'd0;
      sig12         = {1'b1, r3_m11[i]};
      wide14        = 14'd0;
      sub_val       = 13'd0;
      sub_mask      = 14'd0;
      sub_lost      = 1'b0;
      extra_sticky  = 1'b0;
      sgn_bit_pos   = {7'd0, r3_sign[i]} << sign_sh;

      c4_bypass[i]       = 1'b0;
      c4_bypass_code[i]  = 8'd0;
      c4_floor[i]        = 7'd0;
      c4_frac8[i]        = 8'd0;
      c4_sticky[i]       = 1'b0;
      c4_lsb[i]          = 1'b0;

      if (r3_nan[i]) begin
        c4_bypass[i] = 1'b1;
        if (fmt3 == FMT_MXFP8_E4M3)      c4_bypass_code[i] = {r3_sign[i], 7'h7F};
        else if (fmt3 == FMT_MXFP8_E5M2) c4_bypass_code[i] = {r3_sign[i], 7'h7D};
        else                             c4_bypass_code[i] = sgn_bit_pos | {1'b0, max_mag};
      end else if (r3_inf[i]) begin
        c4_bypass[i] = 1'b1;
        if (fmt3 == FMT_MXFP8_E5M2)      c4_bypass_code[i] = {r3_sign[i], 7'h7C};
        else                             c4_bypass_code[i] = sgn_bit_pos | {1'b0, max_mag};
      end else if (r3_zero[i]) begin
        c4_bypass[i]      = 1'b1;
        c4_bypass_code[i] = sgn_bit_pos;
      end else if (r3_sub[i]) begin
        c4_floor[i]  = 7'd0;
        c4_frac8[i]  = 8'd0;
        c4_sticky[i] = 1'b1;
        c4_lsb[i]    = 1'b0;
      end else if (r3_ovf[i]) begin
        c4_bypass[i]      = 1'b1;
        c4_bypass_code[i] = sgn_bit_pos | {1'b0, max_mag};
      end else if (r3_nrm[i]) begin
        unique case (fmt_mbits)
          2'd1: begin
            m_keep        = {2'b00, r3_m11[i][10]};
            c4_frac8[i]   = r3_m11[i][9:2];
            extra_sticky  = (|r3_m11[i][1:0]) | r3_mstk[i];
          end
          2'd2: begin
            m_keep        = {1'b0, r3_m11[i][10:9]};
            c4_frac8[i]   = r3_m11[i][8:1];
            extra_sticky  = r3_m11[i][0] | r3_mstk[i];
          end
          default: begin
            m_keep        = r3_m11[i][10:8];
            c4_frac8[i]   = r3_m11[i][7:0];
            extra_sticky  = r3_mstk[i];
          end
        endcase
        c4_floor[i]  = ({2'b00, r3_e5[i]} << fmt_mbits) | {4'd0, m_keep};
        c4_sticky[i] = extra_sticky;
        c4_lsb[i]    = m_keep[0];
      end else begin
        if (r3_shbig[i]) begin
          c4_floor[i]  = 7'd0;
          c4_frac8[i]  = 8'd0;
          c4_sticky[i] = 1'b1;
          c4_lsb[i]    = 1'b0;
        end else begin
          wide14   = {sig12, 2'b00};
          sub_val  = 13'(wide14 >> r3_sh4[i]);
          sub_mask = (14'd1 << r3_sh4[i]) - 14'd1;
          sub_lost = (|(wide14 & sub_mask)) | r3_mstk[i];
          unique case (fmt_mbits)
            2'd1: begin
              m_keep        = {2'b00, sub_val[12]};
              c4_frac8[i]   = sub_val[11:4];
              extra_sticky  = (|sub_val[3:0]) | sub_lost;
            end
            2'd2: begin
              m_keep        = {1'b0, sub_val[12:11]};
              c4_frac8[i]   = sub_val[10:3];
              extra_sticky  = (|sub_val[2:0]) | sub_lost;
            end
            default: begin
              m_keep        = sub_val[12:10];
              c4_frac8[i]   = sub_val[9:2];
              extra_sticky  = (|sub_val[1:0]) | sub_lost;
            end
          endcase
          c4_floor[i]  = {4'd0, m_keep};
          c4_sticky[i] = extra_sticky;
          c4_lsb[i]    = m_keep[0];
        end
      end
    end
  end

  assign prng_adv = v3 && sr3;

  logic        v4, sr4;
  cm1_fmt_e    fmt4;
  logic [7:0]  r4_scale;
  logic [31:0] r4_sign, r4_bypass, r4_sticky, r4_lsb;
  logic [7:0]  r4_bypass_code [0:31];
  logic [6:0]  r4_floor [0:31];
  logic [7:0]  r4_frac8 [0:31];
  logic [7:0]  r4_rand8 [0:31];

  always_ff @(posedge clk) begin
    if (!rst_n) v4 <= 1'b0;
    else        v4 <= v3;
    sr4      <= sr3;
    fmt4     <= fmt3;
    r4_scale <= r3_scale;
    r4_sign  <= r3_sign;
    r4_bypass <= c4_bypass;
    r4_sticky <= c4_sticky;
    r4_lsb    <= c4_lsb;
    for (int i = 0; i < 32; i = i + 1) begin
      r4_bypass_code[i] <= c4_bypass_code[i];
      r4_floor[i]       <= c4_floor[i];
      r4_frac8[i]       <= c4_frac8[i];
      r4_rand8[i]       <= prng_rand8[i];
    end
  end

  // ==========================================================================
  // C5: RTNE / 8-bit SR round decision, saturate & pack   (-> outputs)
  // ==========================================================================
  logic [255:0] c5_q;

  always_comb begin
    logic [6:0] max_mag;
    logic [2:0] sign_sh;

    unique case (fmt4)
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

      sgn_bit_pos = {7'd0, r4_sign[i]} << sign_sh;
      if (sr4) begin
        round_up = (r4_frac8[i] > r4_rand8[i])
                   || ((r4_frac8[i] == r4_rand8[i]) && r4_sticky[i]);
      end else begin
        round_up = r4_frac8[i][7]
                   && ((|r4_frac8[i][6:0]) || r4_sticky[i] || r4_lsb[i]);
      end
      cand_code = {1'b0, r4_floor[i]} + {7'd0, round_up};
      mag_final = (cand_code > {1'b0, max_mag}) ? max_mag : cand_code[6:0];

      if (r4_bypass[i]) c5_q[8*i +: 8] = r4_bypass_code[i];
      else              c5_q[8*i +: 8] = sgn_bit_pos | {1'b0, mag_final};
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) valid_out <= 1'b0;
    else        valid_out <= v4;
    scale_e8m0_out <= r4_scale;
    q_out          <= c5_q;
  end

endmodule : sr_philox
