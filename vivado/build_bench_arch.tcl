# Build a multi-architecture FPGA benchmark DCP (VCU108 UltraScale, Alveo U50 Multi-SLR, Alveo V80 Versal, ZCU106)
# argv: <part> <rtl_csv> <top_or_AUTO> <clk_or_AUTO> <period_ns> <outdir> <dump_dsp_tcl> <incdir> [pblock_mode]
# pblock_mode:
#   NONE      -> natural full-chip placement
#   SLR0      -> constrain placement inside SLR0 (required for RapidWright RWRoute/CUFR on multi-SLR Versal V80)
#   CROSS_SLR -> force multi-SLR spread across SLR0+SLR1 (tests Laguna SLL crossings on Alveo U50)
set_param general.maxThreads 4
lassign $argv part rtl_csv top clkport period out dump_dsp_tcl incdir pblock_mode
if {$pblock_mode eq ""} { set pblock_mode "NONE" }
file mkdir $out
file mkdir $out/dsp
file mkdir $out/vivado_ref

set t0 [clock milliseconds]
foreach f [split $rtl_csv ","] {
    if {$f ne "" && $f ne "NONE" && [file exists $f]} {
        if {[string match "*.sv" $f]} {
            read_verilog -sv $f
        } else {
            read_verilog $f
        }
    }
}

set synth_args [list -part $part -mode out_of_context -flatten_hierarchy rebuilt]
if {$top ne "AUTO"} {
    lappend synth_args -top $top
}
if {$incdir ne "" && $incdir ne "NONE" && [file isdirectory $incdir]} {
    lappend synth_args -include_dirs $incdir
}
synth_design {*}$synth_args

set clks {}
if {$clkport ne "AUTO"} {
    set clks [get_ports -quiet $clkport]
}
if {[llength $clks] == 0} {
    set clks [get_ports -quiet -regexp -nocase {^.*(clk|clock).*$}]
}
if {[llength $clks] > 0} {
    set c0 [lindex $clks 0]
    puts "CLOCK_PORT $c0 period=$period part=$part pblock=$pblock_mode"
    create_clock -name sys_clk -period $period $c0
} else {
    puts "WARN_NO_CLOCK_PORT part=$part"
}

opt_design

if {$pblock_mode eq "SLR0"} {
    create_pblock pblock_slr0
    resize_pblock pblock_slr0 -add SLR0
    add_cells_to_pblock pblock_slr0 [get_cells -quiet -hier -filter {IS_PRIMITIVE && PRIMITIVE_GROUP != CLOCK}]
    puts "APPLIED_PBLOCK SLR0"
} elseif {$pblock_mode eq "CROSS_SLR"} {
    # Split top-level sequential/logic hierarchies across SLR0 and SLR1 to exercise genuine Laguna SLL crossings!
    create_pblock pblock_slr0
    resize_pblock pblock_slr0 -add SLR0
    create_pblock pblock_slr1
    resize_pblock pblock_slr1 -add SLR1
    set top_insts [get_cells -quiet -filter {!IS_PRIMITIVE}]
    set n [llength $top_insts]
    if {$n >= 2} {
        set half [expr {$n / 2}]
        add_cells_to_pblock pblock_slr0 [lrange $top_insts 0 [expr {$half - 1}]]
        add_cells_to_pblock pblock_slr1 [lrange $top_insts $half end]
        puts "APPLIED_PBLOCK CROSS_SLR split=$half/[expr {$n - $half}] top_insts"
    } else {
        set prims [get_cells -quiet -hier -filter {IS_PRIMITIVE && PRIMITIVE_GROUP == FLOP_LATCH}]
        set nf [llength $prims]
        if {$nf >= 2} {
            set hf [expr {$nf / 2}]
            add_cells_to_pblock pblock_slr0 [lrange $prims 0 [expr {$hf - 1}]]
            add_cells_to_pblock pblock_slr1 [lrange $prims $hf end]
            puts "APPLIED_PBLOCK CROSS_SLR split=$hf/[expr {$nf - $hf}] flops"
        }
    }
}

place_design
lock_design -level placement
write_checkpoint -force $out/start.dcp
write_edif -force $out/start.edf
report_utilization -file $out/util.rpt
puts "STAGED_MS [expr {[clock milliseconds]-$t0}]"

# DSP delay dump (UltraScale+ only)
set dsps [get_cells -quiet -hier -filter {PRIMITIVE_TYPE =~ ARITHMETIC.DSP.*}]
puts "DSP_COUNT [llength $dsps]"
if {[llength $dsps] > 0 && [llength $dsps] <= 64 && [string match "xc*p*" $part] || ([string match "xcu*" $part] && [llength $dsps] > 0 && [llength $dsps] <= 64)} {
    set orig_dir [pwd]
    cd $out/dsp
    if {[catch {source $dump_dsp_tcl; dump_all_dsp_delay} err]} {
        puts "WARN_DSP_DUMP $err"
    }
    cd $orig_dir
}

set tr0 [clock milliseconds]
route_design -directive Default
set tr1 [clock milliseconds]
puts "VIVADO_ROUTE_MS [expr {$tr1-$tr0}]"
report_route_status -file $out/vivado_ref/route.rpt
report_timing_summary -delay_type min_max -report_unconstrained -max_paths 10 -file $out/vivado_ref/timing.rpt
write_checkpoint -force $out/vivado_ref/routed.dcp
puts "BENCH_DONE $out"
