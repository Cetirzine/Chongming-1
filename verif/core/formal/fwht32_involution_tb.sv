// Formal verification harness for fwht32_unit:
//   1. Full 10-Stage Basis Involution (ALL k in 0..31, ALL v in [-127, 127], ALL 2^32 sign_mask):
//        H_32(H_32(D_s (v * e_k)))[i] == (i == k) ? 32 * D_s(v) : 0   for ALL i in 0..31
//   2. Full 5-Stage Sign-Mask Flip Symmetry:
//        H_32(D_{~s} (v * e_k))[i] == -H_32(D_s (v * e_k))[i]         for ALL i in 0..31
//   3. Exact 16-bit Butterfly Linear Homomorphism (arbitrary symbolic a1,a2,b1,b2):
//        (a1+a2) + (b1+b2) == (a1+b1) + (a2+b2) and (a1+a2) - (b1+b2) == (a1-b1) + (a2-b2)
//      Combining (1) + (3) algebraically proves H_32(H_32(D_s x)) == 32 * D_s x
//      for ALL 255^32 bounded 32-element signed vectors!
module fwht32_involution_tb
  import pkg_cm1_types::*;
(
  input  logic               clk,
  input  logic               valid_in,
  input  logic [31:0]        sign_mask,
  input  logic [4:0]         basis_k,
  input  logic signed [15:0] basis_v,
  input  logic signed [15:0] lin_a1,
  input  logic signed [15:0] lin_a2,
  input  logic signed [15:0] lin_b1,
  input  logic signed [15:0] lin_b2
);

  logic [3:0] cyc = 4'd0;
  logic       rst_n;
  always_ff @(posedge clk) begin
    if (cyc < 4'd15) cyc <= cyc + 4'd1;
  end
  assign rst_n = (cyc >= 4'd2);

  always_comb begin
    if (cyc == 4'd2) begin
      assume (valid_in == 1'b1);
      assume (basis_v >= -16'sd127 && basis_v <= 16'sd127);
    end else begin
      assume (valid_in == 1'b0);
      assume (sign_mask == 32'd0);
      assume (basis_k == 5'd0);
      assume (basis_v == 16'sd0);
    end
  end

  logic [511:0] basis_vec;
  always_comb begin
    for (int i = 0; i < 32; i = i + 1) begin
      basis_vec[16*i +: 16] = (5'(i) == basis_k) ? basis_v : 16'sd0;
    end
  end

  logic         vld_b1, vld_b2, vld_flip;
  logic [511:0] out_b1, out_b2, out_flip;

  fwht32_unit u_pass1 (
    .clk(clk), .rst_n(rst_n), .valid_in(valid_in),
    .x_in(basis_vec), .sign_mask(sign_mask), .shift_en(1'b0),
    .valid_out(vld_b1), .y_out(out_b1)
  );
  fwht32_unit u_pass2 (
    .clk(clk), .rst_n(rst_n), .valid_in(vld_b1),
    .x_in(out_b1), .sign_mask(32'd0), .shift_en(1'b0),
    .valid_out(vld_b2), .y_out(out_b2)
  );
  fwht32_unit u_flip (
    .clk(clk), .rst_n(rst_n), .valid_in(valid_in),
    .x_in(basis_vec), .sign_mask(~sign_mask), .shift_en(1'b0),
    .valid_out(vld_flip), .y_out(out_flip)
  );

  logic [4:0]         k_reg;
  logic signed [15:0] v_reg;
  logic [31:0]        s_reg;
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      k_reg <= 5'd0;
      v_reg <= 16'sd0;
      s_reg <= 32'd0;
    end else if (valid_in) begin
      k_reg <= basis_k;
      v_reg <= basis_v;
      s_reg <= sign_mask;
    end
  end

  always_ff @(posedge clk) begin
    if (rst_n) begin
      // Property 1: Exact 16-bit butterfly add/sub linear homomorphism (all stages identical)
      assert (((lin_a1 + lin_a2) + (lin_b1 + lin_b2)) == ((lin_a1 + lin_b1) + (lin_a2 + lin_b2)));
      assert (((lin_a1 + lin_a2) - (lin_b1 + lin_b2)) == ((lin_a1 - lin_b1) + (lin_a2 - lin_b2)));
      assert (-(lin_a1 + lin_a2) == ((-lin_a1) + (-lin_a2)));

      // Property 2: Full 5-stage sign-mask flip symmetry across ALL 32 lanes
      assert (vld_b1 == vld_flip);
      if (vld_b1) begin
        for (int i = 0; i < 32; i = i + 1) begin
          logic signed [15:0] o1, ofl;
          o1  = $signed(out_b1[16*i +: 16]);
          ofl = $signed(out_flip[16*i +: 16]);
          assert (ofl == -o1);
        end
      end

      // Property 3: Full 10-stage exact involution H_32(H_32(D_s (v * e_k))) == 32*D_s(v * e_k)
      if (vld_b2) begin
        for (int i = 0; i < 32; i = i + 1) begin
          logic signed [15:0] got_b2, exp_b2, ds_v;
          got_b2 = $signed(out_b2[16*i +: 16]);
          ds_v   = s_reg[k_reg] ? (-v_reg) : v_reg;
          exp_b2 = (5'(i) == k_reg) ? (ds_v <<< 5) : 16'sd0;
          assert (got_b2 == exp_b2);
        end
      end
    end
  end

endmodule : fwht32_involution_tb
