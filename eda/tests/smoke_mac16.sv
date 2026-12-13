// ============================================================================
// Chongming-1 EDA Infrastructure End-to-End Smoke Test Fixture
// Pipelined 16-bit packed dual-8b signed dot-product MAC into 36-bit CSA/acc
// (mirrors CM1-DUV MX-BDPU dot-product arithmetic; exercises Yosys+slang,
// Booth multiplication, ASAP7 FAx1 adder map, LCU CPA, DFF mapping, SPEF wire
// delay, Verilator 5.055 gate-level VCD power, OpenSTA 3.2.0 SS+TT timing,
// and EQY formal RTL-vs-ASAP7-gate equivalence).
// ============================================================================
module smoke_mac16 (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        valid_i,
    input  logic        clear_i,
    input  logic [15:0] a_i,
    input  logic [15:0] b_i,
    output logic        valid_o,
    output logic signed [35:0] acc_o
);
    // Stage 0: Input capture registers (creates clean reg2reg dot-product path)
    logic signed [7:0] a0_r, a1_r, b0_r, b1_r;
    logic              v_r, clr_r;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            a0_r  <= 8'sd0;
            a1_r  <= 8'sd0;
            b0_r  <= 8'sd0;
            b1_r  <= 8'sd0;
            v_r   <= 1'b0;
            clr_r <= 1'b0;
        end else begin
            a0_r  <= $signed(a_i[7:0]);
            a1_r  <= $signed(a_i[15:8]);
            b0_r  <= $signed(b_i[7:0]);
            b1_r  <= $signed(b_i[15:8]);
            v_r   <= valid_i;
            clr_r <= clear_i;
        end
    end

    // Stage 1: Dual signed 8x8 products + dot sum (reg2reg path 1)
    logic signed [16:0] dot_r;
    logic               v_s1_r, clr_s1_r;

    logic signed [15:0] p0_w, p1_w;
    assign p0_w = a0_r * b0_r;
    assign p1_w = a1_r * b1_r;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dot_r    <= 17'sd0;
            v_s1_r   <= 1'b0;
            clr_s1_r <= 1'b0;
        end else begin
            dot_r    <= {p0_w[15], p0_w} + {p1_w[15], p1_w};
            v_s1_r   <= v_r;
            clr_s1_r <= clr_r;
        end
    end

    // Stage 2: 36-bit signed accumulator (reg2reg path 2)
    logic signed [35:0] acc_r;
    logic               v_s2_r;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_r  <= 36'sd0;
            v_s2_r <= 1'b0;
        end else begin
            v_s2_r <= v_s1_r;
            if (clr_s1_r) begin
                acc_r <= v_s1_r ? {{19{dot_r[16]}}, dot_r} : 36'sd0;
            end else if (v_s1_r) begin
                acc_r <= acc_r + {{19{dot_r[16]}}, dot_r};
            end
        end
    end

    assign valid_o = v_s2_r;
    assign acc_o   = acc_r;
endmodule
