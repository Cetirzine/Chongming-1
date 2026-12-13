// ============================================================================
// Chongming-1 (CM1-DUV) — H1 Baseline: 64-bit 5-Port 4-VC Credit Wormhole Router
// Charter v0.1.0 | Apples-to-apples ASAP7 7nm baseline vs. tt_noc_router.sv
// Architecture:
//   - 5 ports x 4 VCs x 4-deep 64-bit input FIFOs (5,120 storage FFs)
//   - XY Dimension-Order Routing (DOR) with Y->X turn prohibition
//   - Per-output Virtual Channel Allocator (VA, 4 VCs/output)
//   - Separable 2-stage Switch Allocator (SA-1 input RR + SA-2 output RR)
//   - Per-(port, VC) credit counters (0..4) + 64-bit 5x5 registered crossbar
// ============================================================================
module noc_baseline_vc_router
  import pkg_cm1_types::*;
#(
  parameter int NUM_VCS       = 4,
  parameter int VC_FIFO_DEPTH = 4
) (
  input  logic                                   clk,
  input  logic                                   rst_n,

  input  logic [3:0]                             my_x,
  input  logic [3:0]                             my_y,

  // 5-port 64-bit flit ingress + per-VC credit return
  // Flit[63]=head, Flit[62]=tail; if head: [59:56]=dst_x, [55:52]=dst_y
  input  logic [NOC_PORTS-1:0]                   in_valid,
  input  logic [NOC_PORTS-1:0][1:0]              in_vc,
  input  logic [NOC_PORTS-1:0][NOC_FLIT_W-1:0]   in_flit,
  output logic [NOC_PORTS-1:0][NUM_VCS-1:0]      credit_out,

  // 5-port 64-bit flit egress + per-VC downstream credit input
  output logic [NOC_PORTS-1:0]                   out_valid,
  output logic [NOC_PORTS-1:0][1:0]              out_vc,
  output logic [NOC_PORTS-1:0][NOC_FLIT_W-1:0]   out_flit,
  input  logic [NOC_PORTS-1:0][NUM_VCS-1:0]      credit_in
);

  localparam logic [2:0] P_LOCAL = 3'd0;
  localparam logic [2:0] P_NORTH = 3'd1;
  localparam logic [2:0] P_EAST  = 3'd2;
  localparam logic [2:0] P_SOUTH = 3'd3;
  localparam logic [2:0] P_WEST  = 3'd4;

  // --------------------------------------------------------------------------
  // 1. Input VC FIFOs: 5 ports x 4 VCs x 4 deep x 64 bits
  // --------------------------------------------------------------------------
  logic [NOC_FLIT_W-1:0] fifo_mem [0:NOC_PORTS-1][0:NUM_VCS-1][0:VC_FIFO_DEPTH-1];
  logic [1:0]            wr_ptr   [0:NOC_PORTS-1][0:NUM_VCS-1];
  logic [1:0]            rd_ptr   [0:NOC_PORTS-1][0:NUM_VCS-1];
  logic [2:0]            occ      [0:NOC_PORTS-1][0:NUM_VCS-1];

  logic [NOC_FLIT_W-1:0] fifo_head [0:NOC_PORTS-1][0:NUM_VCS-1];
  logic                  fifo_ne   [0:NOC_PORTS-1][0:NUM_VCS-1];

  always_comb begin
    for (int p = 0; p < NOC_PORTS; p++) begin
      for (int v = 0; v < NUM_VCS; v++) begin
        fifo_ne[p][v]   = (occ[p][v] != 3'd0);
        fifo_head[p][v] = fifo_mem[p][v][rd_ptr[p][v]];
      end
    end
  end

  // Per-input-VC state: 0 = IDLE (needs VA), 1 = ACTIVE (allocated out_port, out_vc)
  logic       vc_active   [0:NOC_PORTS-1][0:NUM_VCS-1];
  logic [2:0] vc_out_port [0:NOC_PORTS-1][0:NUM_VCS-1];
  logic [1:0] vc_out_vc   [0:NOC_PORTS-1][0:NUM_VCS-1];

  // Downstream VC availability and credit counters (5 outputs x 4 VCs)
  logic       ov_free     [0:NOC_PORTS-1][0:NUM_VCS-1];
  logic [2:0] out_cred    [0:NOC_PORTS-1][0:NUM_VCS-1];

  // XY Dimension-Order Routing (with Y->X turn prohibition)
  function automatic logic [2:0] xy_route(
    input logic [2:0] in_p,
    input logic [3:0] dx,
    input logic [3:0] dy,
    input logic [3:0] mx,
    input logic [3:0] my
  );
    logic y_axis_in;
    y_axis_in = (in_p == P_NORTH) || (in_p == P_SOUTH);
    if (!y_axis_in) begin
      if (dx > mx)      xy_route = P_EAST;
      else if (dx < mx) xy_route = P_WEST;
      else if (dy > my) xy_route = P_NORTH;
      else if (dy < my) xy_route = P_SOUTH;
      else              xy_route = P_LOCAL;
    end else begin
      if (dy > my)      xy_route = P_NORTH;
      else if (dy < my) xy_route = P_SOUTH;
      else              xy_route = P_LOCAL;
    end
  endfunction

  // --------------------------------------------------------------------------
  // 2. Virtual Channel Allocator (VA): per output port o, allocates 1 free ov
  //    per cycle to a requesting IDLE input (p, v) via round-robin
  // --------------------------------------------------------------------------
  logic [4:0] va_rr_ptr   [0:NOC_PORTS-1]; // 0..19 flattened (p*4 + v)
  logic       va_gnt_en   [0:NOC_PORTS-1];
  logic [2:0] va_gnt_p    [0:NOC_PORTS-1];
  logic [1:0] va_gnt_v    [0:NOC_PORTS-1];
  logic [1:0] va_gnt_ov   [0:NOC_PORTS-1];

  always_comb begin
    for (int o = 0; o < NOC_PORTS; o++) begin
      logic       has_free_ov;
      logic [1:0] free_ov_id;
      logic       found;
      logic [2:0] win_p;
      logic [1:0] win_v;
      logic [5:0] flat_sum;
      logic [4:0] flat_idx;
      logic [2:0] cp;
      logic [1:0] cv;
      logic [2:0] tgt_o;

      has_free_ov = 1'b0;
      free_ov_id  = 2'd0;
      for (int ov = 0; ov < NUM_VCS; ov++) begin
        if (!has_free_ov && ov_free[o][ov]) begin
          has_free_ov = 1'b1;
          free_ov_id  = 2'(ov);
        end
      end

      found    = 1'b0;
      win_p    = 3'd0;
      win_v    = 2'd0;
      flat_sum = 6'd0;
      flat_idx = 5'd0;
      cp       = 3'd0;
      cv       = 2'd0;
      tgt_o    = 3'd0;

      for (int step = 0; step < (NOC_PORTS * NUM_VCS); step++) begin
        flat_sum = {1'b0, va_rr_ptr[o]} + 6'(step);
        flat_idx = (flat_sum >= 6'd20) ? 5'(flat_sum - 6'd20) : flat_sum[4:0];
        cp       = flat_idx[4:2];
        cv       = flat_idx[1:0];
        tgt_o    = xy_route(cp, fifo_head[cp][cv][59:56], fifo_head[cp][cv][55:52], my_x, my_y);
        if (has_free_ov && !found && fifo_ne[cp][cv] && !vc_active[cp][cv] &&
            fifo_head[cp][cv][63] && (tgt_o == 3'(o))) begin
          found = 1'b1;
          win_p = cp;
          win_v = cv;
        end
      end

      va_gnt_en[o] = found;
      va_gnt_p[o]  = win_p;
      va_gnt_v[o]  = win_v;
      va_gnt_ov[o] = free_ov_id;
    end
  end

  // --------------------------------------------------------------------------
  // 3. Separable Switch Allocator:
  //    SA-1: per input port p, pick 1 active VC v with data & downstream credit
  //    SA-2: per output port o, pick 1 winning input port p
  // --------------------------------------------------------------------------
  logic [1:0] sa1_rr_ptr  [0:NOC_PORTS-1];
  logic       sa1_valid   [0:NOC_PORTS-1];
  logic [1:0] sa1_vc      [0:NOC_PORTS-1];
  logic [2:0] sa1_out_p   [0:NOC_PORTS-1];
  logic [1:0] sa1_out_vc  [0:NOC_PORTS-1];

  always_comb begin
    for (int p = 0; p < NOC_PORTS; p++) begin
      logic       found;
      logic [1:0] win_v;
      found = 1'b0;
      win_v = 2'd0;
      for (int step = 0; step < NUM_VCS; step++) begin
        logic [1:0] cv;
        logic [2:0] op;
        logic [1:0] ov;
        cv = sa1_rr_ptr[p] + 2'(step);
        op = vc_out_port[p][cv];
        ov = vc_out_vc[p][cv];
        if (!found && vc_active[p][cv] && fifo_ne[p][cv] && (out_cred[op][ov] > 3'd0)) begin
          found = 1'b1;
          win_v = cv;
        end
      end
      sa1_valid[p]  = found;
      sa1_vc[p]     = win_v;
      sa1_out_p[p]  = vc_out_port[p][win_v];
      sa1_out_vc[p] = vc_out_vc[p][win_v];
    end
  end

  logic [2:0] sa2_rr_ptr [0:NOC_PORTS-1];
  logic       sa2_gnt    [0:NOC_PORTS-1];
  logic [2:0] sa2_in_p   [0:NOC_PORTS-1];
  logic [1:0] sa2_in_vc  [0:NOC_PORTS-1];
  logic [1:0] sa2_out_vc [0:NOC_PORTS-1];

  logic       in_vc_pop  [0:NOC_PORTS-1][0:NUM_VCS-1];

  always_comb begin
    for (int p = 0; p < NOC_PORTS; p++) begin
      for (int v = 0; v < NUM_VCS; v++) begin
        in_vc_pop[p][v] = 1'b0;
      end
    end

    for (int o = 0; o < NOC_PORTS; o++) begin
      logic       found;
      logic [2:0] win_p;
      found = 1'b0;
      win_p = 3'd0;
      for (int step = 0; step < NOC_PORTS; step++) begin
        logic [3:0] p_sum;
        logic [2:0] cp;
        p_sum = {1'b0, sa2_rr_ptr[o]} + 4'(step);
        cp    = (p_sum >= 4'd5) ? 3'(p_sum - 4'd5) : p_sum[2:0];
        if (!found && sa1_valid[cp] && (sa1_out_p[cp] == 3'(o))) begin
          found = 1'b1;
          win_p = cp;
        end
      end
      sa2_gnt[o]    = found;
      sa2_in_p[o]   = win_p;
      sa2_in_vc[o]  = sa1_vc[win_p];
      sa2_out_vc[o] = sa1_out_vc[win_p];
      if (found) begin
        in_vc_pop[win_p][sa1_vc[win_p]] = 1'b1;
      end
    end
  end

  // --------------------------------------------------------------------------
  // 4. Sequential State Update + 64-bit 5x5 Registered Crossbar
  // --------------------------------------------------------------------------
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      out_valid  <= '0;
      out_vc     <= '0;
      out_flit   <= '0;
      credit_out <= '0;
      for (int p = 0; p < NOC_PORTS; p++) begin
        va_rr_ptr[p]  <= 5'd0;
        sa1_rr_ptr[p] <= 2'd0;
        sa2_rr_ptr[p] <= 3'd0;
        for (int v = 0; v < NUM_VCS; v++) begin
          wr_ptr[p][v]      <= 2'd0;
          rd_ptr[p][v]      <= 2'd0;
          occ[p][v]         <= 3'd0;
          vc_active[p][v]   <= 1'b0;
          vc_out_port[p][v] <= 3'd0;
          vc_out_vc[p][v]   <= 2'd0;
          ov_free[p][v]     <= 1'b1;
          out_cred[p][v]    <= 3'(VC_FIFO_DEPTH);
          for (int d = 0; d < VC_FIFO_DEPTH; d++) begin
            fifo_mem[p][v][d] <= '0;
          end
        end
      end
    end else begin
      // 4a. Input VC FIFOs push/pop & credit return
      for (int p = 0; p < NOC_PORTS; p++) begin
        for (int v = 0; v < NUM_VCS; v++) begin
          logic do_push, do_pop;
          do_push = in_valid[p] && (in_vc[p] == 2'(v)) && (occ[p][v] < 3'(VC_FIFO_DEPTH));
          do_pop  = in_vc_pop[p][v];

          if (do_push) begin
            fifo_mem[p][v][wr_ptr[p][v]] <= in_flit[p];
            wr_ptr[p][v]                 <= wr_ptr[p][v] + 2'd1;
          end
          if (do_pop) begin
            rd_ptr[p][v] <= rd_ptr[p][v] + 2'd1;
            sa1_rr_ptr[p] <= 2'(v) + 2'd1;
          end

          case ({do_push, do_pop})
            2'b10:   occ[p][v] <= occ[p][v] + 3'd1;
            2'b01:   occ[p][v] <= occ[p][v] - 3'd1;
            default: occ[p][v] <= occ[p][v];
          endcase

          credit_out[p][v] <= do_pop;
        end
      end

      // 4b. VA grants: mark input VC active & reserve output VC
      for (int o = 0; o < NOC_PORTS; o++) begin
        if (va_gnt_en[o]) begin
          logic [2:0] gp;
          logic [1:0] gv, gov;
          logic [4:0] flat_g;
          gp  = va_gnt_p[o];
          gv  = va_gnt_v[o];
          gov = va_gnt_ov[o];

          vc_active[gp][gv]   <= 1'b1;
          vc_out_port[gp][gv] <= 3'(o);
          vc_out_vc[gp][gv]   <= gov;
          ov_free[o][gov]     <= 1'b0;

          flat_g       = {gp, gv};
          va_rr_ptr[o] <= (flat_g == 5'd19) ? 5'd0 : (flat_g + 5'd1);
        end
      end

      // 4c. Crossbar traversal, tail VC release, and downstream credit updates
      for (int o = 0; o < NOC_PORTS; o++) begin
        out_valid[o] <= sa2_gnt[o];
        if (sa2_gnt[o]) begin
          logic [2:0] sp;
          logic [1:0] sv, ov;
          sp = sa2_in_p[o];
          sv = sa2_in_vc[o];
          ov = sa2_out_vc[o];

          out_vc[o]     <= ov;
          out_flit[o]   <= {fifo_head[sp][sv][63:62], ov, fifo_head[sp][sv][59:0]};
          sa2_rr_ptr[o] <= (sp == 3'd4) ? 3'd0 : (sp + 3'd1);

          // Release VC upon sending tail flit
          if (fifo_head[sp][sv][62]) begin
            vc_active[sp][sv] <= 1'b0;
            ov_free[o][ov]    <= 1'b1;
          end
        end else begin
          out_vc[o]   <= 2'd0;
          out_flit[o] <= '0;
        end

        // Per-VC downstream credit update
        for (int ov = 0; ov < NUM_VCS; ov++) begin
          logic sent_this_ov;
          sent_this_ov = sa2_gnt[o] && (sa2_out_vc[o] == 2'(ov));
          case ({credit_in[o][ov], sent_this_ov})
            2'b10:   if (out_cred[o][ov] < 3'(VC_FIFO_DEPTH)) out_cred[o][ov] <= out_cred[o][ov] + 3'd1;
            2'b01:   out_cred[o][ov] <= out_cred[o][ov] - 3'd1;
            default: out_cred[o][ov] <= out_cred[o][ov];
          endcase
        end
      end
    end
  end

endmodule : noc_baseline_vc_router
