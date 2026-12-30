import asyncio
from nodes import domain_router_node

test_payloads = {
    'energy_grid': [
        {'device_id': 'SUB-NORTH-01', 'metrics': {'voltage_kv': 230.0, 'frequency_hz': 60.0}},
        {'device_id': 'SUB-SOUTH-04', 'metrics': {'temperature_c': 50.0, 'load_mw': 120.0}},
        {'device_id': 'SUB-EAST-09', 'metrics': {'power_factor': 0.95}},
    ],
    'datacenter': [
        {'device_id': 'DC-RACK-01', 'metrics': {'gpu_temp_c': 60.0, 'cpu_temp_c': 55.0}},
        {'device_id': 'DC-NODE-07', 'metrics': {'memory_usage_pct': 70.0, 'disk_io_wait_ms': 20.0}},
        {'device_id': 'DC-GPU-03', 'metrics': {'rack_power_kw': 8.5}},
    ],
    'water_env': [
        {'device_id': 'GAUGE-CHOBAR-01', 'metrics': {'river_level_m': 2.5, 'flow_rate_m3s': 180.0}},
        {'device_id': 'GAUGE-BAGMATI-02', 'metrics': {'turbidity_ntu': 15.0}},
        {'device_id': 'GAUGE-RESERVOIR-05', 'metrics': {'rainfall_mm_24h': 40.0}},
    ],
    'seismic_gas': [
        {'device_id': 'SGS-NORTH-01', 'metrics': {'pga_g': 0.005, 'gas_lel_pct': 1.0}},
        {'device_id': 'SGS-SOUTH-03', 'metrics': {'line_pressure_kpa': 220.0}},
        {'device_id': 'SGS-CENTRAL-05', 'metrics': {'pga_g': 0.01, 'line_pressure_kpa': 240.0}},
    ],
    'dam_flood': [
        {'device_id': 'DAM-MAIN-01', 'metrics': {'reservoir_level_m': 92.0, 'inflow_m3s': 500.0}},
        {'device_id': 'DAM-GATE-02', 'metrics': {'downstream_level_m': 3.5}},
        {'device_id': 'DAM-SOUTH-04', 'metrics': {'inflow_m3s': 600.0, 'downstream_level_m': 4.0}},
    ]
}

async def run_tests():
    print("=== Untagged Routing Test Results ===")
    total = 0
    correct = 0
    for true_dom, payloads in test_payloads.items():
        print(f"\nTarget Domain: {true_dom}")
        for idx, p in enumerate(payloads, 1):
            state = {"telemetry_data": p}
            res = await domain_router_node(state)
            routed = res.get("resolved_domain")
            is_match = (routed == true_dom)
            total += 1
            if is_match:
                correct += 1
            status = "PASS" if is_match else "FAIL"
            metrics_keys = list(p["metrics"].keys())
            print(f"  Reading {idx} (device: {p['device_id']}, metrics: {metrics_keys}) -> Routed to: {routed} [{status}]")
    print(f"\nOverall Untagged Routing: {correct}/{total} passed")

if __name__ == "__main__":
    asyncio.run(run_tests())
