// Single-instance formal proof of 36-bit signed CSA overflow-freedom in mx_bdpu_lane:
// Proves |csa_sum36| < 2^34 < 2^35 (top two sign bits [35:34] always identical) across all 7 formats!
module mx_bdpu_csa_overflow_tb
  import pkg_cm1_types::*;
(
  input  logic         clk,
  input  logic [255:0] a_data,
  input  logic [255:0] b_data,
  input  logic [7:0]   scale_a,
  input  logic [7:0]   scale_b,
  input  cm1_fmt_e     fmt,
  input  logic         sp24_en,
  input  logic [31:0]  sp24_mask
);
  logic [3:0] cyc = 4'd0;
  logic       rst_n;
  always_ff @(posedge clk) begin
    if (cyc < 4'd15) cyc <= cyc + 4'd1;
  end
  assign rst_n = (cyc >= 4'd2);

  logic tx_active;
  assign tx_active = (cyc == 4'd2);

  always_comb begin
    assume (fmt != FMT_RESERVED);
    if (!tx_active) begin
      assume (a_data == 256'd0);
      assume (b_data == 256'd0);
    end
  end

  logic        vld_out;
  logic [31:0] dot_out, acc_out;
  logic [2:0]  slot_out;

  mx_bdpu_lane u_dut (
    .clk          (clk),
    .rst_n        (rst_n),
    .valid_in     (tx_active),
    .a_data       (a_data),
    .b_data       (b_data),
    .scale_a      (scale_a),
    .scale_b      (scale_b),
    .fmt          (fmt),
    .sp24_en      (sp24_en),
    .sp24_mask    (sp24_mask),
    .acc_clear    (1'b1),
    .acc_en       (1'b1),
    .acc_slot     (3'd0),
    .valid_out    (vld_out),
    .dot_out      (dot_out),
    .acc_out      (acc_out),
    .acc_slot_out (slot_out)
  );

  always_ff @(posedge clk) begin
    if (rst_n && u_dut.ctl6.valid) begin
      assert (u_dut.csa_sum36[35] == u_dut.csa_sum36[34]);
    end
  end
endmodule : mx_bdpu_csa_overflow_tb
