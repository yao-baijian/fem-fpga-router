# Build an unrouted, placement-and-pin-locked OOC benchmark DCP on xczu7ev-ffvc1156-2-e,
# export readable EDIF + DSP logic delays, and record Vivado native route_design baseline.
# argv: <rtl.v> <vtr_primitives.v> <top> <clk_port> <period_ns> <outdir> <dump_dsp_tcl>
set_param general.maxThreads 4
lassign $argv rtl prim top clkport period out dump_dsp_tcl
file mkdir $out
file mkdir $out/dsp
file mkdir $out/vivado_ref

set t0 [clock milliseconds]
read_verilog $prim
read_verilog $rtl
synth_design -top $top -part xczu7ev-ffvc1156-2-e -mode out_of_context
create_clock -name sys_clk -period $period [get_ports $clkport]
opt_design
place_design

# Lock placement and LUT pins identically to biRISC-V / Rocket2 protocol
lock_design -level placement
write_checkpoint -force $out/start.dcp
write_edif -force $out/start.edf
report_utilization -file $out/util.rpt
puts "STAGED_MS [expr {[clock milliseconds]-$t0}]"

# Dump DSP logic delays if design contains DSPs
set dsps [get_cells -quiet -hier -filter {REF_NAME =~ DSP*}]
puts "DSP_COUNT [llength $dsps]"
if {[llength $dsps] > 0} {
    set orig_dir [pwd]
    cd $out/dsp
    if {[catch {source $dump_dsp_tcl} err]} {
        puts "WARN_DSP_DUMP $err"
    }
    cd $orig_dir
}

# Measure Vivado native route_design reference baseline on the identical locked start.dcp
set tr0 [clock milliseconds]
route_design -directive Default
set tr1 [clock milliseconds]
puts "VIVADO_ROUTE_MS [expr {$tr1-$tr0}]"
report_route_status -file $out/vivado_ref/route.rpt
report_timing_summary -delay_type min_max -report_unconstrained -max_paths 10 -file $out/vivado_ref/timing.rpt
write_checkpoint -force $out/vivado_ref/routed.dcp
puts "BENCH_DONE $top"
