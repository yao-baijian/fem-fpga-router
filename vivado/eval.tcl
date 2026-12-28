# Evaluate a routed checkpoint written by RapidWright (or Vivado). No routing is performed.
# argv: <routed.dcp> <outdir> [assist]   assist=1 -> afterwards let Vivado route remaining nets and report again
set_param general.maxThreads 4
lassign $argv dcp out assist
if {$assist eq ""} {set assist 0}
file mkdir $out
set t0 [clock milliseconds]
open_checkpoint $dcp
set t1 [clock milliseconds]
puts "OPEN_MS [expr {$t1-$t0}]"
report_route_status -file $out/route.rpt
set bad [get_nets -quiet -hier -filter {TYPE == SIGNAL && (ROUTE_STATUS == UNROUTED || ROUTE_STATUS == PARTIAL || ROUTE_STATUS == CONFLICTS || ROUTE_STATUS == ANTENNAS)}]
set f [open $out/bad_nets.tsv w]
foreach n $bad {puts $f "$n\t[get_property ROUTE_STATUS $n]"}
close $f
puts "BAD_SIGNAL_NETS [llength $bad]"
report_timing_summary -delay_type min_max -report_unconstrained -max_paths 10 -file $out/timing.rpt
report_timing -delay_type max -max_paths 200 -nworst 1 -unique_pins -file $out/top_setup_paths.rpt
set f [open $out/placement.tsv w]
foreach c [get_cells -hier -filter {IS_PRIMITIVE}] {puts $f "$c\t[get_property LOC $c]\t[get_property BEL $c]"}
close $f
puts "EVAL_MS [expr {[clock milliseconds]-$t1}]"
if {$assist} {
  set t2 [clock milliseconds]
  route_design -directive Default
  puts "ASSIST_ROUTE_MS [expr {[clock milliseconds]-$t2}]"
  report_route_status -file $out/assist_route.rpt
  report_timing_summary -delay_type min_max -report_unconstrained -max_paths 10 -file $out/assist_timing.rpt
}
puts EVAL_DONE
