# Build an unrouted, placement-and-pin-locked OOC benchmark DCP on xczu7ev-ffvc1156-2-e,
# export readable EDIF + DSP logic delays (when DSP count <= 128), and record Vivado native route_design baseline.
# argv: <rtl.v> <vtr_primitives.v_or_NONE> <top_or_AUTO> <clk_or_AUTO> <period_ns> <outdir> <dump_dsp_tcl> <incdir>
set_param general.maxThreads 4
lassign $argv rtl prim top clkport period out dump_dsp_tcl incdir
file mkdir $out
file mkdir $out/dsp
file mkdir $out/vivado_ref

set t0 [clock milliseconds]
if {$prim ne "NONE" && [file exists $prim]} {
    read_verilog $prim
}
read_verilog $rtl

set synth_args [list -part xczu7ev-ffvc1156-2-e -mode out_of_context]
if {$top ne "AUTO"} {
    lappend synth_args -top $top
}
if {$incdir ne "" && $incdir ne "NONE" && [file isdirectory $incdir]} {
    lappend synth_args -include_dirs $incdir
}
synth_design {*}$synth_args

# Create clock on explicit or auto-detected clock port
set clks {}
if {$clkport ne "AUTO"} {
    set clks [get_ports -quiet $clkport]
}
if {[llength $clks] == 0} {
    set clks [get_ports -quiet -regexp -nocase {^.*(clk|clock).*$}]
}
if {[llength $clks] > 0} {
    set c0 [lindex $clks 0]
    puts "CLOCK_PORT $c0 period=$period"
    create_clock -name sys_clk -period $period $c0
} else {
    puts "WARN_NO_CLOCK_PORT"
}

opt_design
place_design

# Lock placement and LUT pins identically to biRISC-V / Rocket2 protocol
lock_design -level placement
write_checkpoint -force $out/start.dcp
write_edif -force $out/start.edf
report_utilization -file $out/util.rpt
puts "STAGED_MS [expr {[clock milliseconds]-$t0}]"

# Dump DSP logic delays if design contains a manageable number of DSP48E2 instances
set dsps [get_cells -quiet -hier -filter {PRIMITIVE_TYPE =~ ARITHMETIC.DSP.*}]
puts "DSP_COUNT [llength $dsps]"
if {[llength $dsps] > 0 && [llength $dsps] <= 64} {
    set orig_dir [pwd]
    cd $out/dsp
    if {[catch {source $dump_dsp_tcl; dump_all_dsp_delay} err]} {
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
puts "BENCH_DONE $out"
