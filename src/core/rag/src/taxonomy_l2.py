"""Shared 28-category L2 circuit topology taxonomy + deterministic fallback normalizer for Wave 1 & Wave 2 RAG."""

from __future__ import annotations

import re

L2_TAXONOMY = [
    # Power (6)
    "sync_buck_converter",
    "async_buck_converter",
    "boost_or_buck_boost",
    "ldo_linear_regulator",
    "power_mux_or_ideal_diode",
    "battery_charger_or_bms",
    # Audio & Analog (5)
    "audio_codec_or_dac_adc",
    "class_d_or_audio_amp",
    "opamp_filter_or_gain",
    "precision_adc_frontend",
    "analog_mux_or_reference",
    # Digital / MCU / Clock (4)
    "mcu_core_decoupling_xtal",
    "mcu_flash_or_memory_bus",
    "fpga_or_soc_power_io",
    "clock_gen_or_pll",
    # Interfaces & Protection (6)
    "usb_c_pd_or_esd",
    "usb_uart_or_hub_bridge",
    "ethernet_phy_or_poe",
    "can_rs485_fieldbus",
    "lvds_or_highspeed_diff",
    "i2c_spi_level_shift_io",
    # RF & Wireless (3)
    "rf_transceiver_matching",
    "rf_switch_or_lna_pa",
    "gnss_or_antenna_frontend",
    # Sensors & Actuators (4)
    "imu_or_mems_sensor",
    "env_temp_current_sensor",
    "motor_or_hbridge_driver",
    "led_or_relay_driver",
]

L2_SET = set(L2_TAXONOMY)

_RULES = [
    ("class_d_or_audio_amp", r"class_d|tpa3|pam8|max98|amp.*audio|audio.*amp|speaker|headphone_amp"),
    ("audio_codec_or_dac_adc", r"codec|ak55|pcm5|pcm1|wm89|es83|cs43|audio_dac|audio_adc|i2s|microphone"),
    ("ethernet_phy_or_poe", r"eth|phy|poe|rtl82|lan87|dp83|rj45|rmii|rgmii|si340"),
    ("usb_c_pd_or_esd", r"usb_c|usbc|type_c|cc_esd|pd_ctrl|fusb|tps659|tusb32|usblc|srv05|esd"),
    ("usb_uart_or_hub_bridge", r"ch340|cp210|ft232|ft2232|usb_uart|usb_hub|usb_bridge|fe1\.1"),
    ("can_rs485_fieldbus", r"\bcan\b|can_|rs485|rs232|sn65hvd|tja10|mcp25|max485|lin_"),
    ("lvds_or_highspeed_diff", r"lvds|hdmi|mipi|pcie|sata|serdes|diff_loopback"),
    ("battery_charger_or_bms", r"charger|bq24|bq25|bq76|mcp738|tp405|bms|lipo|fuel_gauge|max170"),
    ("power_mux_or_ideal_diode", r"power_mux|ideal_diode|oring|or_ing|tps211|lm66|hot_swap|load_switch|efuse"),
    ("boost_or_buck_boost", r"buck_boost|boost|flyback|sepic|inverting|ap3015|tps61|mt3608"),
    ("async_buck_converter", r"async.*buck|non_sync|tps5430|lm2596|xl40|mc34063|diode_buck"),
    ("sync_buck_converter", r"buck|step_down|dcdc|tps54|tps62|mp158|mp23|lmr3|lv284|sy80|rt80"),
    ("ldo_linear_regulator", r"\bldo\b|ldo_|ams1117|tlv1117|ap2112|xc6206|me6211|lp5907|linear_reg|vref_reg"),
    ("gnss_or_antenna_frontend", r"gnss|gps|ublox|neo_|lna_gps|antenna_feed"),
    ("rf_switch_or_lna_pa", r"rf_switch|rf_mixer|lna|power_amp|\bpa\b|pe42|sky13|rf_front"),
    ("rf_transceiver_matching", r"\brf\b|rf_|lora|sx12|nrf24|nrf52|cc110|esp32.*rf|ble|wifi|subghz|2\.4g|balun|pi_match"),
    ("motor_or_hbridge_driver", r"motor|hbridge|h_bridge|drv8|tmc22|a4988|stepper|esc|gate_driver|half_bridge|mosfet_driver"),
    ("led_or_relay_driver", r"led_driver|ws2812|sk6812|relay|solenoid|backlight|neopixel"),
    ("imu_or_mems_sensor", r"imu|accel|gyro|mag|mpu6|icm|bmi|lsm6|bno0|mems|lis3"),
    ("env_temp_current_sensor", r"bme280|bmp280|sht|tmp1|ina2|acs7|therm|temp_sens|current_sens|pressure|baro|lux|opt3|hall"),
    ("precision_adc_frontend", r"adc|ads1|hx711|mcp3|ina1|instrumentation|strain|bridge_amp|charge_amp|tia|photodiode|afe"),
    ("opamp_filter_or_gain", r"opamp|op_amp|lowpass|highpass|bandpass|buffer|comparator|lm358|tl07|opa|mcp60|gain|filter"),
    ("analog_mux_or_reference", r"analog_mux|vref|ref3|tl431|dac|mcp47|switch_matrix"),
    ("clock_gen_or_pll", r"si5351|pll|clock_gen|oscillator|rtc|ds3231|pcf85|xtal_buf"),
    ("mcu_flash_or_memory_bus", r"qspi|flash|sdram|psram|eeprom|w25q|sdcard|emmc|memory"),
    ("fpga_or_soc_power_io", r"fpga|ice40|ecp5|zynq|artix|cpld|soc_"),
    ("i2c_spi_level_shift_io", r"level_shift|txs01|pca95|pcf857|io_exp|mux_i2c|shift_reg|74hc|buffer_logic"),
    ("mcu_core_decoupling_xtal", r"mcu|stm32|rp2040|esp32|atmega|attiny|samd|pic1|msp430|xtal|crystal|swd|jtag"),
]

_FAMILY_DEFAULT = {
    "audio_codec": "audio_codec_or_dac_adc",
    "dcdc_buck_boost": "sync_buck_converter",
    "mcu_xtal_decoupling": "mcu_core_decoupling_xtal",
    "opamp_adc_frontend": "opamp_filter_or_gain",
    "rf_matching_filter": "rf_transceiver_matching",
    "sensor_imu_power_mux": "env_temp_current_sensor",
    "usb_esd_interface": "usb_c_pd_or_esd",
}


def normalize_l2_category(record: dict) -> str:
    explicit = str(record.get("topology_category_l2", "")).strip().lower()
    if explicit in L2_SET:
        return explicit
    blob = " ".join([
        str(record.get("fine_topology_type", "")),
        str(record.get("subcircuit_title", "")),
        str((record.get("design_scheme_rag") or {}).get("core_ic_role", "")),
        str((record.get("submodule_rag") or {}).get("rag_summary_en", "")),
    ]).lower()
    for cat, pat in _RULES:
        if re.search(pat, blob):
            return cat
    return _FAMILY_DEFAULT.get(str(record.get("family_auto", "")), "mcu_core_decoupling_xtal")
