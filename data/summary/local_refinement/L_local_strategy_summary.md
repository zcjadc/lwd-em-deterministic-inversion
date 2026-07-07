# L1–L3 local selective-inversion strategy summary

| test_id | scenario | strategy | active_params | local_rho_mape_pct | local_zb_mae_m | rho_mape_pct | a_mape_pct | phi_drop_pct | elapsed_s | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L1 | thin_interbed | global_all_parameters | 30 | 13.0470 | 0.3847 | 5.9342 | 13.5637 | 93.9998 | 18.1142 | PASS |
| L1 | thin_interbed | local_selected_interval | 10 | 26.1142 | 0.5864 | 10.6424 | 16.8665 | 13.1487 | 6.5130 | CHECK |
| L1 | thin_interbed | two_stage_local_refinement | 10 | 14.7094 | 0.4368 | 7.3416 | 23.9908 | 72.7928 | 19.9896 | PASS |
| L2 | lens_equivalent_layer | global_all_parameters | 30 | 6.5210 | 0.2236 | 3.5597 | 8.7472 | 98.4405 | 18.0305 | PASS |
| L2 | lens_equivalent_layer | local_selected_interval | 10 | 9.7169 | 0.6659 | 5.3570 | 16.6836 | 19.5445 | 7.4284 | CHECK |
| L2 | lens_equivalent_layer | two_stage_local_refinement | 10 | 9.5366 | 0.4750 | 5.0394 | 24.1367 | 79.0767 | 18.0481 | PASS |
| L3 | local_window_sensitivity_high_noise | narrow_core | 4 | 34.2277 | 0.5013 | 13.5410 | 24.5202 | 60.3751 | 11.2694 | CHECK |
| L3 | local_window_sensitivity_high_noise | recommended_interval | 10 | 23.2521 | 0.5016 | 10.2483 | 24.8865 | 61.3524 | 21.8523 | CHECK |
| L3 | local_window_sensitivity_high_noise | wide_interval | 16 | 23.3527 | 0.5846 | 10.8019 | 24.9843 | 61.4789 | 24.7177 | CHECK |
