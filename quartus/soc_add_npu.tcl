package require -exact qsys 18.1

load_system soc_system.qsys

set_instance_parameter_value hps_0 F2S_Width 3

add_instance pll_0 altera_pll
set_instance_parameter_value pll_0 gui_reference_clock_frequency 50.0
set_instance_parameter_value pll_0 gui_number_of_clocks 1
set_instance_parameter_value pll_0 gui_output_clock_frequency0 $::env(NPU_MHZ)
set_instance_parameter_value pll_0 gui_use_locked false
add_connection clk_0.clk pll_0.refclk
add_connection clk_0.clk_reset pll_0.reset

add_instance npu_0 npu_top
add_connection pll_0.outclk0 npu_0.clock
add_connection clk_0.clk_reset npu_0.reset

remove_connection clk_0.clk/hps_0.f2h_axi_clock
add_connection pll_0.outclk0 hps_0.f2h_axi_clock

set_connection_parameter_value hps_0.h2f_lw_axi_master/mm_bridge_0.s0 baseAddress 0x00100000
add_connection hps_0.h2f_lw_axi_master npu_0.csr
set_connection_parameter_value hps_0.h2f_lw_axi_master/npu_0.csr baseAddress 0x0000

add_connection npu_0.rm hps_0.f2h_axi_slave
set_connection_parameter_value npu_0.rm/hps_0.f2h_axi_slave baseAddress 0x0
add_connection npu_0.wm hps_0.f2h_axi_slave
set_connection_parameter_value npu_0.wm/hps_0.f2h_axi_slave baseAddress 0x0

save_system soc_system.qsys
