package require -exact qsys 16.1

set_module_property NAME npu_top
set_module_property VERSION 1.0
set_module_property DISPLAY_NAME "NPU INT8"
set_module_property EDITABLE false
set_module_property AUTHOR NPU_DATN

add_fileset QUARTUS_SYNTH QUARTUS_SYNTH "" ""
set_fileset_property QUARTUS_SYNTH TOP_LEVEL npu_top
foreach f {npu_isa_pkg.sv npu_fifo.sv npu_ram_sdp.sv npu_mac_array.sv npu_ppu_lane.sv npu_ppu.sv npu_compute.sv npu_rd.sv npu_wr.sv npu_top.sv} {
  add_fileset_file $f SYSTEM_VERILOG PATH npu_rtl/$f
}

add_interface clock clock end
add_interface_port clock clk clk Input 1

add_interface reset reset end
set_interface_property reset associatedClock clock
set_interface_property reset synchronousEdges DEASSERT
add_interface_port reset rst reset Input 1

add_interface csr avalon end
set_interface_property csr associatedClock clock
set_interface_property csr associatedReset reset
set_interface_property csr addressUnits WORDS
set_interface_property csr readLatency 1
set_interface_property csr readWaitTime 0
set_interface_property csr writeWaitTime 0
set_interface_property csr maximumPendingReadTransactions 0
add_interface_port csr s_address address Input 5
add_interface_port csr s_read read Input 1
add_interface_port csr s_write write Input 1
add_interface_port csr s_writedata writedata Input 32
add_interface_port csr s_readdata readdata Output 32

add_interface rm avalon start
set_interface_property rm associatedClock clock
set_interface_property rm associatedReset reset
set_interface_property rm addressUnits SYMBOLS
set_interface_property rm burstOnBurstBoundariesOnly false
set_interface_property rm linewrapBursts false
set_interface_property rm doStreamReads false
add_interface_port rm rm_address address Output 32
add_interface_port rm rm_read read Output 1
add_interface_port rm rm_burstcount burstcount Output 5
add_interface_port rm rm_waitrequest waitrequest Input 1
add_interface_port rm rm_readdata readdata Input 128
add_interface_port rm rm_readdatavalid readdatavalid Input 1

add_interface wm avalon start
set_interface_property wm associatedClock clock
set_interface_property wm associatedReset reset
set_interface_property wm addressUnits SYMBOLS
set_interface_property wm burstOnBurstBoundariesOnly false
set_interface_property wm linewrapBursts false
add_interface_port wm wm_address address Output 32
add_interface_port wm wm_write write Output 1
add_interface_port wm wm_burstcount burstcount Output 5
add_interface_port wm wm_writedata writedata Output 128
add_interface_port wm wm_byteenable byteenable Output 16
add_interface_port wm wm_waitrequest waitrequest Input 1
add_interface_port wm wm_writeresponsevalid writeresponsevalid Input 1
add_interface_port wm wm_response response Input 2

add_interface irq interrupt end
set_interface_property irq associatedAddressablePoint csr
set_interface_property irq associatedClock clock
set_interface_property irq associatedReset reset
add_interface_port irq irq irq Output 1
