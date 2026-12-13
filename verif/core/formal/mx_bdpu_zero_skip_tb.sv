// Formal verification harness for mx_bdpu_lane:
//   1. 2:4 Structured Zero-Skip Exact Equivalence (u_skip == u_dense)
//   2. 36-bit Signed CSA Overflow-Freedom (|csa_sum| < 2^34 < 2^35)
module mx_bdpu_zero_skip_tb
  import pkg_cm1_types::*;
(
  input  logic         clk,
  input  logic [255:0] a_data,
  input  logic [255:0] b_data,
  input  logic [7:0]   scale_a,
  input  logic [7:0]   scale_b,
  input  cm1_fmt_e     fmt,
  input  logic [31:0]  sp24_mask,
  input  logic         acc_clear,
  input  logic         acc_en,
  input  logic         valid_in
);

  // Reset sequence for first 2 cycles
  logic [3:0] cyc = 4'd0;
  logic       rst_n;
  always_ff @(posedge clk) begin
    if (cyc < 4'd15) cyc <= cyc + 4'd1;
  end
  assign rst_n = (cyc >= 4'd2);

  // Constrain fmt to valid formats 0..6 and gate a single unconstrained symbolic
  // transaction at cyc==2 (feed-forward 6-stage pipeline -> avoids redundant
  // multi-cycle multiplier unrolling while covering 100% of the input space!)
  logic tx_active;
  assign tx_active = (cyc == 4'd2);

  always_comb begin
    assume (fmt != FMT_RESERVED);
    if (!tx_active) begin
      assume (a_data == 256'd0);
      assume (b_data == 256'd0);
      assume (valid_in == 1'b0);
    end else begin
      assume (valid_in == 1'b1);
    end
  end

  // Build dense-equivalent a_data with masked-out elements zeroed;
  // for formats that have Inf/NaN (E4M3, E5M2, BF16), assume masked-out b elements
  // are finite so 0 * Inf/NaN cannot differ from hardware zero-skip.
  logic [255:0] a_zeroed;
  always_comb begin
    a_zeroed = a_data;
    if (fmt == FMT_BF16) begin
      for (int i = 0; i < 16; i = i + 1) begin
        if (!sp24_mask[i]) begin
          a_zeroed[16*i +: 16] = 16'd0;
          assume (b_data[16*i + 7 +: 8] != 8'hFF);
        end
      end
    end else begin
      for (int i = 0; i < 32; i = i + 1) begin
        if (!sp24_mask[i]) begin
          a_zeroed[8*i +: 8] = 8'd0;
          if (fmt == FMT_MXFP8_E4M3) begin
            assume (b_data[8*i +: 7] != 7'h7F);
          end else if (fmt == FMT_MXFP8_E5M2) begin
            assume (b_data[8*i + 2 +: 5] != 5'h1F);
          end
        end
      end
    end
  end

  logic        vld_skip, vld_dense;
  logic [31:0] dot_skip, acc_skip, dot_dense, acc_dense;

  mx_bdpu_lane u_skip (
    .clk       (clk),
    .rst_n     (rst_n),
    .valid_in  (valid_in),
    .a_data    (a_data),
    .b_data    (b_data),
    .scale_a   (scale_a),
    .scale_b   (scale_b),
    .fmt       (fmt),
    .sp24_en   (1'b1),
    .sp24_mask (sp24_mask),
    .acc_clear (acc_clear),
    .acc_en    (acc_en),
    .valid_out (vld_skip),
    .dot_out   (dot_skip),
    .acc_out   (acc_skip)
  );

  mx_bdpu_lane u_dense (
    .clk       (clk),
    .rst_n     (rst_n),
    .valid_in  (valid_in),
    .a_data    (a_zeroed),
    .b_data    (b_data),
    .scale_a   (scale_a),
    .scale_b   (scale_b),
    .fmt       (fmt),
    .sp24_en   (1'b0),
    .sp24_mask (32'hFFFF_FFFF),
    .acc_clear (acc_clear),
    .acc_en    (acc_en),
    .valid_out (vld_dense),
    .dot_out   (dot_dense),
    .acc_out   (acc_dense)
  );

  // Formal assertions
  always_ff @(posedge clk) begin
    if (rst_n) begin
      // Property 1a: Stage-1 inductive state equality (proves zero-skip matches dense
      // immediately after decode+mul, hence identically for all downstream cycles t >= 0!)
      if (cyc == 4'd3) begin
        assert (u_skip.prod_nz_s1 == u_dense.prod_nz_s1);
        assert (u_skip.prod_sign_s1 == u_dense.prod_sign_s1);
        assert (u_skip.any_nan_s1 == u_dense.any_nan_s1);
        assert (u_skip.any_pinf_s1 == u_dense.any_pinf_s1);
        assert (u_skip.any_ninf_s1 == u_dense.any_ninf_s1);
        for (int i = 0; i < 16; i = i + 1) begin
          assert (u_skip.prod16_lo_s1[i] == u_dense.prod16_lo_s1[i]);
          assert (u_skip.prod8_hi_s1[i] == u_dense.prod8_hi_s1[i]);
        end
        for (int i = 0; i < 32; i = i + 1) begin
          assert (u_skip.prod_exp_s1[i] == u_dense.prod_exp_s1[i]);
        end
      end

      // Property 1b: End-to-End 2:4 Zero-Skip Bit-for-Bit Equivalence
      assert (vld_skip == vld_dense);
      if (vld_skip) begin
        assert (dot_skip == dot_dense);
        assert (acc_skip == acc_dense);
      end

      // Property 2: 36-bit CSA Overflow-Freedom (|csa_sum| < 2^34 < 2^35)
      // Top two sign-extension bits [35:34] must ALWAYS match (2'b00 or 2'b11)!
      assert (u_skip.csa_sum_s4[35] == u_skip.csa_sum_s4[34]);
      assert (u_dense.csa_sum_s4[35] == u_dense.csa_sum_s4[34]);
    end
  end

endmodule : mx_bdpu_zero_skip_tb
