// ============================================================================
// Chongming-1 (CM1-DUV) — Matched k=16 BF16 Baseline Lane (H1 Control)
// Charter v0.1.0 | IEEE 1800-2017 | Synthesizable for ASAP7 7nm @ 1.5 GHz
//
// Apples-to-apples silicon PPA baseline for Hypothesis H1:
//   - 16 parallel BF16 x BF16 -> IEEE-754 FP32 multipliers
//   - 4-level balanced binary IEEE-754 FP32 adder tree (8 + 4 + 2 + 1 = 15 adders)
//   - Pipelined 6-stage (II=1) datapath matching mx_bdpu_lane latency & clock target
//   - IEEE-754 FP32 master accumulator (acc_clear, acc_en)
// ============================================================================
module bf16_baseline_lane
  import pkg_cm1_types::*;
(
  input  logic         clk,
  input  logic         rst_n,
  input  logic         valid_in,
  input  logic [255:0] a_data,     // 16 x 16-bit BF16
  input  logic [255:0] b_data,     // 16 x 16-bit BF16
  input  logic         acc_clear,
  input  logic         acc_en,
  output logic         valid_out,
  output logic [31:0]  dot_out,
  output logic [31:0]  acc_out
);

  localparam logic [31:0] FP32_QNAN     = 32'h7FC0_0000;
  localparam logic [31:0] FP32_POS_ZERO = 32'h0000_0000;

  // --------------------------------------------------------------------------
  // Helper: Exact BF16 x BF16 -> IEEE-754 FP32 Multiplier
  // --------------------------------------------------------------------------
  function automatic logic [31:0] bf16_mul_fp32_func(
    input logic [15:0] a,
    input logic [15:0] b
  );
    logic        sa, sb, sign;
    logic [7:0]  ea, eb;
    logic [6:0]  ma, mb;
    logic        a_nan, b_nan, a_inf, b_inf, a_zero, b_zero;
    logic [7:0]  sig_a, sig_b;
    logic signed [9:0] exp_a, exp_b, exp_unb, exp_biased, sub_shift;
    logic [15:0] prod16;
    logic [3:0]  lead_pos;
    logic        found;
    logic [23:0] sig24, shifted, mask, lost, half, res;
    logic        round_up;
    int          k;

    sa = a[15]; ea = a[14:7]; ma = a[6:0];
    sb = b[15]; eb = b[14:7]; mb = b[6:0];
    sign = sa ^ sb;

    a_nan  = (ea == 8'hFF) && (ma != 7'd0);
    b_nan  = (eb == 8'hFF) && (mb != 7'd0);
    a_inf  = (ea == 8'hFF) && (ma == 7'd0);
    b_inf  = (eb == 8'hFF) && (mb == 7'd0);
    a_zero = (ea == 8'd0)  && (ma == 7'd0);
    b_zero = (eb == 8'd0)  && (mb == 7'd0);

    if (a_nan || b_nan || (a_inf && b_zero) || (b_inf && a_zero)) begin
      return FP32_QNAN;
    end else if (a_inf || b_inf) begin
      return {sign, 8'hFF, 23'd0};
    end else if (a_zero || b_zero) begin
      return {sign, 31'd0};
    end

    sig_a = (ea == 8'd0) ? {1'b0, ma} : {1'b1, ma};
    exp_a = (ea == 8'd0) ? -10'sd126 : ($signed({2'b00, ea}) - 10'sd127);
    sig_b = (eb == 8'd0) ? {1'b0, mb} : {1'b1, mb};
    exp_b = (eb == 8'd0) ? -10'sd126 : ($signed({2'b00, eb}) - 10'sd127);

    prod16 = sig_a * sig_b;

    lead_pos = 4'd0;
    found    = 1'b0;
    for (k = 15; k >= 0; k = k - 1) begin
      if (!found && prod16[k]) begin
        lead_pos = 4'(k);
        found    = 1'b1;
      end
    end

    exp_unb    = exp_a + exp_b - 10'sd14 + $signed({6'd0, lead_pos});
    exp_biased = exp_unb + 10'sd127;
    sig24      = {8'd0, prod16} << (5'd23 - {1'b0, lead_pos});

    if (exp_biased >= 10'sd255) begin
      return {sign, 8'hFF, 23'd0};
    end else if (exp_biased <= 10'sd0) begin
      sub_shift = 10'sd1 - exp_biased;
      if (sub_shift >= 10'sd26) begin
        return {sign, 31'd0};
      end else begin
        shifted  = sig24 >> sub_shift[4:0];
        mask     = (24'd1 << sub_shift[4:0]) - 24'd1;
        lost     = sig24 & mask;
        half     = 24'd1 << (sub_shift[4:0] - 5'd1);
        round_up = (lost > half) || ((lost == half) && shifted[0]);
        res      = shifted + {23'd0, round_up};
        if (res[23]) return {sign, 8'd1, res[22:0]};
        else         return {sign, 8'd0, res[22:0]};
      end
    end else begin
      return {sign, exp_biased[7:0], sig24[22:0]};
    end
  endfunction

  // --------------------------------------------------------------------------
  // Helper: Exact IEEE-754 FP32 Adder (Identical to mx_bdpu_lane)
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

  // Pipeline registers (6 stages total, II=1)
  logic [4:0]  vld_pipe, clr_pipe, en_pipe;
  logic [31:0] p_s1  [0:15];
  logic [31:0] t1_s2 [0:7];
  logic [31:0] t2_s3 [0:3];
  logic [31:0] t3_s4 [0:1];
  logic [31:0] dot_s5;

  logic [31:0] c_p  [0:15];
  logic [31:0] c_t1 [0:7];
  logic [31:0] c_t2 [0:3];
  logic [31:0] c_t3 [0:1];
  logic [31:0] c_dot;
  logic [31:0] acc_reg, dot_out_reg, acc_next;
  logic        valid_out_reg;

  always_comb begin
    for (int i = 0; i < 16; i = i + 1)
      c_p[i] = bf16_mul_fp32_func(a_data[16*i +: 16], b_data[16*i +: 16]);
    for (int i = 0; i < 8; i = i + 1)
      c_t1[i] = fp32_add_func(p_s1[2*i], p_s1[2*i+1]);
    for (int i = 0; i < 4; i = i + 1)
      c_t2[i] = fp32_add_func(t1_s2[2*i], t1_s2[2*i+1]);
    for (int i = 0; i < 2; i = i + 1)
      c_t3[i] = fp32_add_func(t2_s3[2*i], t2_s3[2*i+1]);
    c_dot    = fp32_add_func(t3_s4[0], t3_s4[1]);
    acc_next = fp32_add_func(clr_pipe[4] ? FP32_POS_ZERO : acc_reg, dot_s5);
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      vld_pipe      <= 5'd0;
      clr_pipe      <= 5'd0;
      en_pipe       <= 5'd0;
      dot_s5        <= FP32_POS_ZERO;
      acc_reg       <= FP32_POS_ZERO;
      dot_out_reg   <= FP32_POS_ZERO;
      valid_out_reg <= 1'b0;
      for (int i = 0; i < 16; i = i + 1) p_s1[i]  <= FP32_POS_ZERO;
      for (int i = 0; i < 8;  i = i + 1) t1_s2[i] <= FP32_POS_ZERO;
      for (int i = 0; i < 4;  i = i + 1) t2_s3[i] <= FP32_POS_ZERO;
      for (int i = 0; i < 2;  i = i + 1) t3_s4[i] <= FP32_POS_ZERO;
    end else begin
      vld_pipe <= {vld_pipe[3:0], valid_in};
      clr_pipe <= {clr_pipe[3:0], acc_clear};
      en_pipe  <= {en_pipe[3:0],  acc_en};

      for (int i = 0; i < 16; i = i + 1) p_s1[i]  <= c_p[i];
      for (int i = 0; i < 8;  i = i + 1) t1_s2[i] <= c_t1[i];
      for (int i = 0; i < 4;  i = i + 1) t2_s3[i] <= c_t2[i];
      for (int i = 0; i < 2;  i = i + 1) t3_s4[i] <= c_t3[i];
      dot_s5        <= c_dot;
      valid_out_reg <= vld_pipe[4];
      dot_out_reg   <= dot_s5;
      if (vld_pipe[4] && en_pipe[4]) begin
        acc_reg <= acc_next;
      end
    end
  end

  assign valid_out = valid_out_reg;
  assign dot_out   = dot_out_reg;
  assign acc_out   = acc_reg;

endmodule : bf16_baseline_lane
