// ============================================================================
// Chongming-1 (CM1-DUV) — Pillar P3: BPD-GR Line-Rate Boundary Codec
// Charter v0.1.0 | Canonical 64-bit lane, II=1, 3-cycle encode / 3-cycle decode
// Features:
//   1. ZigZag differential E8M0 exponent coder (Golomb-Rice k=1, 4b cap + 4'b1111 escape)
//   2. XOR-with-sign bit-plane transposition + non-zero plane OR-mask + prefix-sum packer
//   3. 1-bit raw_bypass guaranteeing total <= 73b (72b+1b) & payload <= 65b (64b+1b)
//   4. Modes: LOSSLESS (D=0), PROG_Q1/Q2 (bounded L_inf), SPARSE_24 (2:4 nibble packing)
// ============================================================================

/* verilator lint_off DECLFILENAME */
module bpd_gr_encoder
  import pkg_cm1_types::*;
(
  input  logic             clk,
  input  logic             rst_n,

  // Streaming input interface
  input  logic             in_valid,
  output logic             in_ready,
  input  cm1_codec_mode_e  in_mode,
  input  logic             in_exp_reset,  // 1: reference prev_exp = 8'd127
  input  logic [7:0]       in_exp,
  input  logic [63:0]      in_data,

  // Streaming compressed output interface (exact 3-cycle latency, II=1)
  output logic             out_valid,
  input  logic             out_ready,
  output cm1_codec_mode_e  out_mode,
  output logic             out_exp_reset,
  output logic             out_raw_bypass,
  output logic [6:0]       out_bitlen,          // Total frame bits: <= 73 (64b+8b+1b)
  output logic [6:0]       out_payload_bitlen,  // Payload+flag bits: <= 65 (64b+1b)
  output logic [72:0]      out_packet           // [72]=raw_bypass, [71:0]=MSB-exp / LSB-payload
);

  logic pipe_en;
  assign pipe_en  = !out_valid || out_ready;
  assign in_ready = pipe_en;

  // Running previous exponent for differential coding
  logic [7:0] prev_exp_q;

  // --------------------------------------------------------------------------
  // Stage 1 Combinational:
  //   - Differential E8M0 ZigZag + Golomb-Rice k=1 (MSB-aligned in 12b)
  //   - XOR-with-sign bit-plane transposition + mode Q1/Q2 masking + OR-mask
  //   - 2:4 sparse nibble compaction (4 groups x 12b = 48b)
  // --------------------------------------------------------------------------
  logic [7:0]  s1_ref_exp;
  logic [7:0]  s1_delta_u;

  logic [7:0][7:0] s1_planes;
  logic [7:0]      s1_nz_mask;

  logic            s1_sp24_ok;
  logic [47:0]     s1_sp24_payload;

  always_comb begin
    s1_ref_exp = in_exp_reset ? 8'd127 : prev_exp_q;
    s1_delta_u = in_exp - s1_ref_exp;
  end

  // Bit-plane transposition (8 elements x 8 bits) with XOR-with-sign
  always_comb begin
    for (int e = 0; e < 8; e++) begin
      logic [7:0] elem;
      elem = in_data[e*8 +: 8];
      s1_planes[7][e] = elem[7];
      for (int b = 0; b < 7; b++) begin
        s1_planes[b][e] = elem[b] ^ elem[7];
      end
    end

    // Apply Mode P progressive LSB bit-plane dropping
    if (in_mode == CODEC_MODE_PROG_Q1) begin
      s1_planes[0] = 8'h00;
    end else if (in_mode == CODEC_MODE_PROG_Q2) begin
      s1_planes[0] = 8'h00;
      s1_planes[1] = 8'h00;
    end

    // Non-zero plane OR-mask
    for (int b = 0; b < 8; b++) begin
      s1_nz_mask[b] = |s1_planes[b];
    end
  end

  // 2:4 Sparse nibble compaction: 4 groups of 4 nibbles -> 4 * (4b mask + 2*4b vals) = 48b
  always_comb begin
    s1_sp24_ok      = 1'b1;
    s1_sp24_payload = 48'd0;
    for (int g = 0; g < 4; g++) begin
      logic [3:0] n0, n1, n2, n3;
      logic [3:0] g_nz;
      logic [2:0] g_cnt;
      logic [3:0] v0, v1;

      n0 = in_data[g*16 +  0 +: 4];
      n1 = in_data[g*16 +  4 +: 4];
      n2 = in_data[g*16 +  8 +: 4];
      n3 = in_data[g*16 + 12 +: 4];

      g_nz  = {|n3, |n2, |n1, |n0};
      g_cnt = {2'd0, g_nz[0]} + {2'd0, g_nz[1]} + {2'd0, g_nz[2]} + {2'd0, g_nz[3]};
      if (g_cnt > 3'd2) begin
        s1_sp24_ok = 1'b0;
      end

      // First non-zero nibble (lowest active index)
      if (g_nz[0])      v0 = n0;
      else if (g_nz[1]) v0 = n1;
      else if (g_nz[2]) v0 = n2;
      else if (g_nz[3]) v0 = n3;
      else              v0 = 4'd0;

      // Second non-zero nibble (highest active index when count == 2)
      if (g_cnt == 3'd2) begin
        if (g_nz[3])      v1 = n3;
        else if (g_nz[2]) v1 = n2;
        else              v1 = n1;
      end else begin
        v1 = 4'd0;
      end

      s1_sp24_payload[g*12 +: 12] = {v1, v0, g_nz};
    end
  end

  // Stage 1 Pipeline Registers
  logic            st1_valid;
  cm1_codec_mode_e st1_mode;
  logic            st1_exp_reset;
  logic [7:0]      st1_raw_exp;
  logic [63:0]     st1_raw_data;
  logic [7:0]      st1_delta;
  logic [7:0][7:0] st1_planes;
  logic [7:0]      st1_nz_mask;
  logic            st1_sp24_ok;
  logic [47:0]     st1_sp24_payload;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      prev_exp_q       <= 8'd127;
      st1_valid        <= 1'b0;
      st1_mode         <= CODEC_MODE_LOSSLESS;
      st1_exp_reset    <= 1'b0;
      st1_raw_exp      <= 8'd0;
      st1_raw_data     <= 64'd0;
      st1_delta        <= 8'd0;
      st1_planes       <= '0;
      st1_nz_mask      <= 8'd0;
      st1_sp24_ok      <= 1'b0;
      st1_sp24_payload <= 48'd0;
    end else if (pipe_en) begin
      st1_valid <= in_valid;
      if (in_valid) begin
        prev_exp_q       <= in_exp;
        st1_mode         <= in_mode;
        st1_exp_reset    <= in_exp_reset;
        st1_raw_exp      <= in_exp;
        st1_raw_data     <= in_data;
        st1_delta        <= s1_delta_u;
        st1_planes       <= s1_planes;
        st1_nz_mask      <= s1_nz_mask;
        st1_sp24_ok      <= s1_sp24_ok;
        st1_sp24_payload <= s1_sp24_payload;
      end
    end
  end

  // --------------------------------------------------------------------------
  // Stage 2 Combinational:
  //   - Parallel prefix-sum over st1_nz_mask[7:0]
  //   - Dense packing of non-zero planes into 64b buffer (LSB-anchored)
  //   - Exact bit-budget check & automatic raw_bypass decision
  // --------------------------------------------------------------------------
  // ZigZag + Golomb-Rice k=1 (4-bit capped + 4'b1111 escape to the raw 8-bit exponent)
  logic [11:0] s2_gr_code_msb;
  logic [3:0]  s2_gr_len;
  always_comb begin
    logic [6:0] q7;
    logic       r1;
    q7 = st1_delta[6:0] ^ {7{st1_delta[7]}};   // zz[7:1]
    r1 = st1_delta[7];                          // zz[0] (= sign of the delta)
    if (q7 == 7'd0) begin
      s2_gr_code_msb = {1'b0, r1, 10'd0};        // q=0: 0 r
      s2_gr_len      = 4'd2;
    end else if (q7 == 7'd1) begin
      s2_gr_code_msb = {2'b10, r1, 9'd0};        // q=1: 10 r
      s2_gr_len      = 4'd3;
    end else if (q7 == 7'd2) begin
      s2_gr_code_msb = {3'b110, r1, 8'd0};       // q=2: 110 r
      s2_gr_len      = 4'd4;
    end else begin
      s2_gr_code_msb = {4'b1111, st1_raw_exp};   // escape: 1111 + raw exponent
      s2_gr_len      = 4'd12;
    end
  end

  logic [3:0]  s2_plane_cnt;
  logic [63:0] s2_packed_bp;
  logic [63:0] s2_payload_comp;
  logic        s2_raw_bypass;

  // 4-bit population count (2 logic levels)
  function automatic logic [2:0] pop4(input logic [3:0] x);
    return {2'b00, x[0]} + {2'b00, x[1]} + {2'b00, x[2]} + {2'b00, x[3]};
  endfunction

  always_comb begin
    logic [2:0] p_idx [0:7];   // number of active planes strictly below plane b (0..7)
    logic [2:0] lo_cnt, hi_cnt;
    lo_cnt = pop4(st1_nz_mask[3:0]);
    hi_cnt = pop4(st1_nz_mask[7:4]);
    p_idx[0] = 3'd0;
    p_idx[1] = {2'b00, st1_nz_mask[0]};
    p_idx[2] = pop4({2'b00, st1_nz_mask[1:0]});
    p_idx[3] = pop4({1'b0, st1_nz_mask[2:0]});
    p_idx[4] = lo_cnt;
    p_idx[5] = lo_cnt + {2'b00, st1_nz_mask[4]};
    p_idx[6] = lo_cnt + pop4({2'b00, st1_nz_mask[5:4]});
    p_idx[7] = lo_cnt + pop4({1'b0, st1_nz_mask[6:4]});
    s2_plane_cnt = {1'b0, lo_cnt} + {1'b0, hi_cnt};

    // LSB-anchored bit-plane payload: [7:0] = nz_mask, [8 + 8*k +: 8] = k-th active plane
    // Only valid without overflow when s2_plane_cnt <= 7 (<= 64 bits total)
    s2_packed_bp      = 64'd0;
    s2_packed_bp[7:0] = st1_nz_mask;
    for (int slot = 0; slot < 7; slot++) begin
      logic [7:0] chosen_plane;
      chosen_plane = 8'd0;
      for (int b = 0; b < 8; b++) begin
        if (st1_nz_mask[b] && (p_idx[b] == 3'(slot))) begin
          chosen_plane = chosen_plane | st1_planes[b];
        end
      end
      s2_packed_bp[8 + slot*8 +: 8] = chosen_plane;
    end

    if (st1_mode == CODEC_MODE_SPARSE_24) begin
      s2_payload_comp = {16'd0, st1_sp24_payload};
      // 1 + gr_len(<=12) + 48 = 61 <= 73 always: only an invalid 2:4 pattern bypasses
      s2_raw_bypass   = !st1_sp24_ok;
    end else begin
      s2_payload_comp = s2_packed_bp;
      // total = 1 + gr_len + 8 + 8*cnt. cnt == 8 -> payload 72b > 64b -> bypass;
      // cnt == 7 fits only while the exponent code is short (gr_len <= 4 -> 69b);
      // an escape code (gr_len == 12) would make it 77b > 73b -> bypass; cnt <= 6 is
      // always <= 69b. (Identical decision to the exhaustive length compare of Wave 2A.)
      s2_raw_bypass   = (&st1_nz_mask) ||
                        ((s2_gr_len == 4'd12) && (s2_plane_cnt == 4'd7));
    end
  end

  // Stage 2 Pipeline Registers
  logic            st2_valid;
  cm1_codec_mode_e st2_mode;
  logic            st2_exp_reset;
  logic [7:0]      st2_raw_exp;
  logic [63:0]     st2_raw_data;
  logic [11:0]     st2_gr_code_msb;
  logic [3:0]      st2_gr_len;
  logic [63:0]     st2_payload_comp;
  logic [2:0]      st2_plane_cnt;
  logic            st2_raw_bypass;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      st2_valid        <= 1'b0;
      st2_mode         <= CODEC_MODE_LOSSLESS;
      st2_exp_reset    <= 1'b0;
      st2_raw_exp      <= 8'd0;
      st2_raw_data     <= 64'd0;
      st2_gr_code_msb  <= 12'd0;
      st2_gr_len       <= 4'd0;
      st2_payload_comp <= 64'd0;
      st2_plane_cnt    <= 3'd0;
      st2_raw_bypass   <= 1'b0;
    end else if (pipe_en) begin
      st2_valid        <= st1_valid;
      st2_mode         <= st1_mode;
      st2_exp_reset    <= st1_exp_reset;
      st2_raw_exp      <= st1_raw_exp;
      st2_raw_data     <= st1_raw_data;
      st2_gr_code_msb  <= s2_gr_code_msb;
      st2_gr_len       <= s2_gr_len;
      st2_payload_comp <= s2_payload_comp;
      st2_plane_cnt    <= s2_plane_cnt[2:0];
      st2_raw_bypass   <= s2_raw_bypass;
    end
  end

  // --------------------------------------------------------------------------
  // Stage 3 Combinational + Output Register:
  //   Assemble final 73-bit frame:
  //     raw_bypass=1: {1'b1, raw_exp[7:0], raw_data[63:0]} (73b total, 65b payload+flag)
  //     raw_bypass=0: [72]=0, [71:60] MSB-anchored GR exp (gr_len bits),
  //                   [63:0] LSB-anchored compressed payload (disjoint since sum <= 72!)
  // --------------------------------------------------------------------------
  logic [72:0] s3_packet;
  logic [6:0]  s3_bitlen;
  logic [6:0]  s3_payload_bitlen;

  always_comb begin
    logic [71:0] exp_shifted;
    logic [71:0] pay_masked;
    logic [6:0]  payload_bits;
    // Place GR code in top bits [71 : 72-gr_len] cleanly zeroing unused bits
    unique case (st2_gr_len)
      4'd2:    exp_shifted = {st2_gr_code_msb[11:10], 70'd0};
      4'd3:    exp_shifted = {st2_gr_code_msb[11:9],  69'd0};
      4'd4:    exp_shifted = {st2_gr_code_msb[11:8],  68'd0};
      default: exp_shifted = {st2_gr_code_msb[11:0],  60'd0};
    endcase
    pay_masked = {8'd0, st2_payload_comp};

    // payload (mask + active planes, or 2:4 nibbles) bit count, then frame totals
    payload_bits = (st2_mode == CODEC_MODE_SPARSE_24) ? 7'd48
                                                      : (7'd8 + {st2_plane_cnt, 3'b000});
    if (st2_raw_bypass) begin
      s3_packet         = {1'b1, st2_raw_exp, st2_raw_data};
      s3_bitlen         = 7'd73;
      s3_payload_bitlen = 7'd65;
    end else begin
      s3_packet         = {1'b0, (exp_shifted | pay_masked)};
      s3_bitlen         = 7'd1 + {3'd0, st2_gr_len} + payload_bits;
      s3_payload_bitlen = 7'd1 + payload_bits;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      out_valid          <= 1'b0;
      out_mode           <= CODEC_MODE_LOSSLESS;
      out_exp_reset      <= 1'b0;
      out_raw_bypass     <= 1'b0;
      out_bitlen         <= 7'd0;
      out_payload_bitlen <= 7'd0;
      out_packet         <= 73'd0;
    end else if (pipe_en) begin
      out_valid          <= st2_valid;
      out_mode           <= st2_mode;
      out_exp_reset      <= st2_exp_reset;
      out_raw_bypass     <= st2_raw_bypass;
      out_bitlen         <= s3_bitlen;
      out_payload_bitlen <= s3_payload_bitlen;
      out_packet         <= s3_packet;
    end
  end

endmodule : bpd_gr_encoder


module bpd_gr_decoder
  import pkg_cm1_types::*;
(
  input  logic             clk,
  input  logic             rst_n,

  // Streaming compressed input interface
  input  logic             in_valid,
  output logic             in_ready,
  input  cm1_codec_mode_e  in_mode,
  input  logic             in_exp_reset,
  input  logic [72:0]      in_packet,

  // Streaming reconstructed output interface (exact 3-cycle latency, II=1)
  output logic             out_valid,
  input  logic             out_ready,
  output cm1_codec_mode_e  out_mode,
  output logic [7:0]       out_exp,
  output logic [63:0]      out_data
);

  logic pipe_en;
  assign pipe_en  = !out_valid || out_ready;
  assign in_ready = pipe_en;

  // --------------------------------------------------------------------------
  // Stage 1 Combinational:
  //   - Parse raw_bypass, Golomb-Rice exponent code from [71:60]
  //   - Compute prefix-sum over nz_mask = [7:0]
  //   - Decode 2:4 sparse nibbles from [47:0] in parallel
  // --------------------------------------------------------------------------
  logic        s1_raw_bypass;
  logic        s1_gr_is_esc;
  logic [7:0]  s1_gr_delta;
  logic [7:0]  s1_gr_raw_exp;
  logic [7:0]  s1_nz_mask;
  logic [7:0][2:0] s1_p_idx;
  logic [63:0] s1_sp24_data;

  always_comb begin
    logic [7:0] zz_val;
    logic [7:0] inv_zz;
    s1_raw_bypass = in_packet[72];
    s1_gr_is_esc  = 1'b0;
    s1_gr_raw_exp = in_packet[67:60];
    zz_val        = 8'd0;

    if (in_packet[71] == 1'b0) begin
      zz_val = {7'd0, in_packet[70]};
    end else if (in_packet[70] == 1'b0) begin
      zz_val = {6'd0, 1'b1, in_packet[69]};
    end else if (in_packet[69] == 1'b0) begin
      zz_val = {5'd0, 2'd2, in_packet[68]};
    end else begin
      s1_gr_is_esc = 1'b1;
    end

    // Inverse ZigZag: (zz >> 1) ^ -(zz & 1)
    inv_zz      = {1'b0, zz_val[7:1]} ^ {8{zz_val[0]}};
    s1_gr_delta = inv_zz;
  end

  always_comb begin
    logic [2:0] acc;
    s1_nz_mask = in_packet[7:0];
    acc = 3'd0;
    for (int b = 0; b < 8; b++) begin
      s1_p_idx[b] = acc;
      acc         = acc + {2'd0, s1_nz_mask[b]};
    end
  end

  always_comb begin
    s1_sp24_data = 64'd0;
    for (int g = 0; g < 4; g++) begin
      logic [3:0] g_nz, v0, v1;
      logic [3:0] n0, n1, n2, n3;
      g_nz = in_packet[g*12 + 0 +: 4];
      v0   = in_packet[g*12 + 4 +: 4];
      v1   = in_packet[g*12 + 8 +: 4];

      n0 = g_nz[0] ? v0 : 4'd0;
      n1 = g_nz[1] ? (g_nz[0] ? v1 : v0) : 4'd0;
      n2 = g_nz[2] ? ((g_nz[0] | g_nz[1]) ? v1 : v0) : 4'd0;
      n3 = g_nz[3] ? ((g_nz[0] | g_nz[1] | g_nz[2]) ? v1 : v0) : 4'd0;

      s1_sp24_data[g*16 +: 16] = {n3, n2, n1, n0};
    end
  end

  // Stage 1 Pipeline Registers
  logic            st1_valid;
  cm1_codec_mode_e st1_mode;
  logic            st1_exp_reset;
  logic            st1_raw_bypass;
  logic            st1_gr_is_esc;
  logic [7:0]      st1_gr_delta;
  logic [7:0]      st1_gr_raw_exp;
  logic [7:0]      st1_nz_mask;
  logic [7:0][2:0] st1_p_idx;
  logic [71:0]     st1_payload_raw;
  logic [63:0]     st1_sp24_data;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      st1_valid       <= 1'b0;
      st1_mode        <= CODEC_MODE_LOSSLESS;
      st1_exp_reset   <= 1'b0;
      st1_raw_bypass  <= 1'b0;
      st1_gr_is_esc   <= 1'b0;
      st1_gr_delta    <= 8'd0;
      st1_gr_raw_exp  <= 8'd0;
      st1_nz_mask     <= 8'd0;
      st1_p_idx       <= '0;
      st1_payload_raw <= 72'd0;
      st1_sp24_data   <= 64'd0;
    end else if (pipe_en) begin
      st1_valid <= in_valid;
      if (in_valid) begin
        st1_mode        <= in_mode;
        st1_exp_reset   <= in_exp_reset;
        st1_raw_bypass  <= s1_raw_bypass;
        st1_gr_is_esc   <= s1_gr_is_esc;
        st1_gr_delta    <= s1_gr_delta;
        st1_gr_raw_exp  <= s1_gr_raw_exp;
        st1_nz_mask     <= s1_nz_mask;
        st1_p_idx       <= s1_p_idx;
        st1_payload_raw <= in_packet[71:0];
        st1_sp24_data   <= s1_sp24_data;
      end
    end
  end

  // --------------------------------------------------------------------------
  // Stage 2 Combinational:
  //   - Reconstruct E8M0 exponent using running prev_exp_q
  //   - Unpack bit-planes using st1_p_idx
  // --------------------------------------------------------------------------
  logic [7:0]      dec_prev_exp_q;
  logic [7:0]      s2_exp;
  logic [7:0][7:0] s2_planes;

  always_comb begin
    logic [7:0] ref_exp;
    ref_exp = st1_exp_reset ? 8'd127 : dec_prev_exp_q;
    if (st1_raw_bypass) begin
      s2_exp = st1_payload_raw[71:64];
    end else if (st1_gr_is_esc) begin
      s2_exp = st1_gr_raw_exp;
    end else begin
      s2_exp = ref_exp + st1_gr_delta;
    end
  end

  always_comb begin
    for (int b = 0; b < 8; b++) begin
      if (!st1_nz_mask[b]) begin
        s2_planes[b] = 8'h00;
      end else begin
        // Packed planes sit in st1_payload_raw[8 + slot*8 +: 8] for slot in 0..6
        unique case (st1_p_idx[b])
          3'd0:    s2_planes[b] = st1_payload_raw[15:8];
          3'd1:    s2_planes[b] = st1_payload_raw[23:16];
          3'd2:    s2_planes[b] = st1_payload_raw[31:24];
          3'd3:    s2_planes[b] = st1_payload_raw[39:32];
          3'd4:    s2_planes[b] = st1_payload_raw[47:40];
          3'd5:    s2_planes[b] = st1_payload_raw[55:48];
          3'd6:    s2_planes[b] = st1_payload_raw[63:56];
          default: s2_planes[b] = 8'h00;
        endcase
      end
    end
  end

  // Stage 2 Pipeline Registers
  logic            st2_valid;
  cm1_codec_mode_e st2_mode;
  logic            st2_raw_bypass;
  logic [7:0]      st2_exp;
  logic [63:0]     st2_raw_data;
  logic [63:0]     st2_sp24_data;
  logic [7:0][7:0] st2_planes;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      dec_prev_exp_q <= 8'd127;
      st2_valid      <= 1'b0;
      st2_mode       <= CODEC_MODE_LOSSLESS;
      st2_raw_bypass <= 1'b0;
      st2_exp        <= 8'd0;
      st2_raw_data   <= 64'd0;
      st2_sp24_data  <= 64'd0;
      st2_planes     <= '0;
    end else if (pipe_en) begin
      st2_valid <= st1_valid;
      if (st1_valid) begin
        dec_prev_exp_q <= s2_exp;
        st2_mode       <= st1_mode;
        st2_raw_bypass <= st1_raw_bypass;
        st2_exp        <= s2_exp;
        st2_raw_data   <= st1_payload_raw[63:0];
        st2_sp24_data  <= st1_sp24_data;
        st2_planes     <= s2_planes;
      end
    end
  end

  // --------------------------------------------------------------------------
  // Stage 3 Combinational + Output Register:
  //   - Inverse XOR-with-sign transpose + final mode MUX
  // --------------------------------------------------------------------------
  logic [63:0] s3_bp_data;
  logic [63:0] s3_final_data;

  always_comb begin
    for (int e = 0; e < 8; e++) begin
      logic [7:0] elem;
      elem[7] = st2_planes[7][e];
      for (int b = 0; b < 7; b++) begin
        elem[b] = st2_planes[b][e] ^ st2_planes[7][e];
      end
      s3_bp_data[e*8 +: 8] = elem;
    end

    if (st2_raw_bypass) begin
      s3_final_data = st2_raw_data;
    end else if (st2_mode == CODEC_MODE_SPARSE_24) begin
      s3_final_data = st2_sp24_data;
    end else begin
      s3_final_data = s3_bp_data;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      out_valid <= 1'b0;
      out_mode  <= CODEC_MODE_LOSSLESS;
      out_exp   <= 8'd0;
      out_data  <= 64'd0;
    end else if (pipe_en) begin
      out_valid <= st2_valid;
      out_mode  <= st2_mode;
      out_exp   <= st2_exp;
      out_data  <= s3_final_data;
    end
  end

endmodule : bpd_gr_decoder
/* verilator lint_on DECLFILENAME */


// Full-duplex canonical 64-bit BPD-GR codec lane wrapper (TX encode + RX decode)
module bpd_gr_lane
  import pkg_cm1_types::*;
(
  input  logic             clk,
  input  logic             rst_n,

  // TX Encoder path
  input  logic             enc_in_valid,
  output logic             enc_in_ready,
  input  cm1_codec_mode_e  enc_in_mode,
  input  logic             enc_in_exp_reset,
  input  logic [7:0]       enc_in_exp,
  input  logic [63:0]      enc_in_data,

  output logic             enc_out_valid,
  input  logic             enc_out_ready,
  output cm1_codec_mode_e  enc_out_mode,
  output logic             enc_out_exp_reset,
  output logic             enc_out_raw_bypass,
  output logic [6:0]       enc_out_bitlen,
  output logic [6:0]       enc_out_payload_bitlen,
  output logic [72:0]      enc_out_packet,

  // RX Decoder path
  input  logic             dec_in_valid,
  output logic             dec_in_ready,
  input  cm1_codec_mode_e  dec_in_mode,
  input  logic             dec_in_exp_reset,
  input  logic [72:0]      dec_in_packet,

  output logic             dec_out_valid,
  input  logic             dec_out_ready,
  output cm1_codec_mode_e  dec_out_mode,
  output logic [7:0]       dec_out_exp,
  output logic [63:0]      dec_out_data
);

  bpd_gr_encoder u_enc (
    .clk                (clk),
    .rst_n              (rst_n),
    .in_valid           (enc_in_valid),
    .in_ready           (enc_in_ready),
    .in_mode            (enc_in_mode),
    .in_exp_reset       (enc_in_exp_reset),
    .in_exp             (enc_in_exp),
    .in_data            (enc_in_data),
    .out_valid          (enc_out_valid),
    .out_ready          (enc_out_ready),
    .out_mode           (enc_out_mode),
    .out_exp_reset      (enc_out_exp_reset),
    .out_raw_bypass     (enc_out_raw_bypass),
    .out_bitlen         (enc_out_bitlen),
    .out_payload_bitlen (enc_out_payload_bitlen),
    .out_packet         (enc_out_packet)
  );

  bpd_gr_decoder u_dec (
    .clk          (clk),
    .rst_n        (rst_n),
    .in_valid     (dec_in_valid),
    .in_ready     (dec_in_ready),
    .in_mode      (dec_in_mode),
    .in_exp_reset (dec_in_exp_reset),
    .in_packet    (dec_in_packet),
    .out_valid    (dec_out_valid),
    .out_ready    (dec_out_ready),
    .out_mode     (dec_out_mode),
    .out_exp      (dec_out_exp),
    .out_data     (dec_out_data)
  );

endmodule : bpd_gr_lane
