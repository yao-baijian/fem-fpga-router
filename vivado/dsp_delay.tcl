# argv: <placed.dcp> <outdir> : dumps DSP logic delays for RWRoute-style timing model
lassign $argv dcp out
file mkdir $out
open_checkpoint $dcp
cd $out
source [file join [file dirname [info script]] dump_all_dsp_delay.tcl]
dump_all_dsp_delay
puts DSP_DONE
