# ============================================================================
# Chongming-1 (CM1-DUV) Base Timing Constraints for Standalone OpenSTA 3.2.0
# Charter v0.1.0 — ASAP7 7.5T Units: 1ps / 1ff / 1pW / 1kohm
#
# Guardrails enforced:
#   - NO OpenROAD-only commands (NO set_wire_rc, NO remove_from_collection)
#   - Uses [all_inputs -no_clocks], set_driving_cell, set_load 3.898
#   - Explicit path groups: reg2reg, in2reg, reg2out, in2out
#   - Wire parasitics are loaded separately via native `read_spef`
# ============================================================================

if {![info exists CLK_PORT]}          { set CLK_PORT "clk" }
if {![info exists CLK_PERIOD_PS]}     { set CLK_PERIOD_PS 667.0 }
if {![info exists CLK_UNCERTAINTY_PS]} { set CLK_UNCERTAINTY_PS 50.0 }
if {![info exists IO_DELAY_FRAC]}     { set IO_DELAY_FRAC 0.15 }
if {![info exists IN_DELAY_PS]}       { set IN_DELAY_PS [expr {$CLK_PERIOD_PS * $IO_DELAY_FRAC}] }
if {![info exists OUT_DELAY_PS]}      { set OUT_DELAY_PS [expr {$CLK_PERIOD_PS * $IO_DELAY_FRAC}] }
if {![info exists DRIVE_CELL]}        { set DRIVE_CELL "BUFx2_ASAP7_75t_R" }
if {![info exists OUT_LOAD_FF]}       { set OUT_LOAD_FF 3.898 }

set clk_ports [get_ports -quiet $CLK_PORT]
if {[llength $clk_ports] > 0} {
    create_clock -name clk -period $CLK_PERIOD_PS $clk_ports
    set_clock_uncertainty $CLK_UNCERTAINTY_PS [get_clocks clk]
    set non_clk_inputs [all_inputs -no_clocks]
} else {
    # Purely combinational module fallback: virtual clock
    create_clock -name clk -period $CLK_PERIOD_PS
    set_clock_uncertainty $CLK_UNCERTAINTY_PS [get_clocks clk]
    set non_clk_inputs [all_inputs]
}

if {[llength $non_clk_inputs] > 0} {
    set_input_delay $IN_DELAY_PS -clock clk $non_clk_inputs
    set_driving_cell -lib_cell $DRIVE_CELL $non_clk_inputs
}

set all_outs [all_outputs]
if {[llength $all_outs] > 0} {
    set_output_delay $OUT_DELAY_PS -clock clk $all_outs
    set_load $OUT_LOAD_FF $all_outs
}

# Explicit path groups (OpenSTA 3.2.0 native)
set all_regs [all_registers]
if {[llength $all_regs] > 0} {
    group_path -name reg2reg -from [all_registers] -to [all_registers]
    if {[llength $non_clk_inputs] > 0} {
        group_path -name in2reg -from $non_clk_inputs -to [all_registers]
    }
    if {[llength $all_outs] > 0} {
        group_path -name reg2out -from [all_registers] -to $all_outs
    }
}
if {[llength $non_clk_inputs] > 0 && [llength $all_outs] > 0} {
    group_path -name in2out -from $non_clk_inputs -to $all_outs
}
