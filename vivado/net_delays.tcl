# Dump per-connection interconnect delays (slow corner) of a routed checkpoint.
# argv: <routed.dcp> <out.tsv>
set_param general.maxThreads 4
lassign $argv dcp out
open_checkpoint $dcp
set t0 [clock milliseconds]
set f [open $out w]
set nets [get_nets -hier -filter {TYPE == SIGNAL && ROUTE_STATUS == ROUTED}]
set n 0
foreach net $nets {
  set ds [get_net_delays -quiet -interconnect_only -of_objects $net]
  foreach d $ds {
    set tp [get_property TO_PIN $d]
    set sp [get_site_pins -quiet -of_objects [get_pins -quiet $tp]]
    puts $f "$net\t$tp\t$sp\t[get_property SLOW_MAX $d]\t[get_property FAST_MAX $d]"
  }
  incr n
  if {$n % 2000 == 0} {flush $f; puts "NETS $n [expr {[clock milliseconds]-$t0}]"}
}
close $f
puts "DELAYS_DONE $n [expr {[clock milliseconds]-$t0}]"
