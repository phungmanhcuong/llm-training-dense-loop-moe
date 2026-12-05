| File here | Original file | SHA-256 of the original (first 16) | What it is |
|---|---|---|---|
| `speed_l4.txt` | `bench_arms_repeated.out` | `8f4ca7c6b51e8209` | ms per training step on one NVIDIA L4, repeated |
| `histories/dense-8layer-K1-run10b.jsonl` | `36-run10b_rope-run10_rope_lr38-20260906.json` | `ac5eb6ad9c116ed3` | plain 8 layers (K1), trained from scratch, 449,000 steps |
| `histories/looped-8x2-K2-first-14k-steps.jsonl` | `06-campaign_arms-arm_K2-20260906.json` | `90204b2f61fd06c2` | looped 8 layers x 2 (K2): only the first 14,000 of 120,000 steps survive |
| `histories/dense-8layer-run8.jsonl` | `53-run8_k1_600k-run8_k1_600k-20260906.json` | `3dd4341ac323b559` | plain 8 layers, learned positions, 416,000 steps |
| `histories/dense-8layer-run9.jsonl` | `56-run9_rope_600k-run9_k1_rope_600k-20260906.json` | `d16912e8ee29aafa` | plain 8 layers, rotary positions, 600,000 steps |
| `histories/dense-16layer-run10c.jsonl` | `39-run10c_depth16-run10c_capacity-20260906.json` | `d6c8bca5d8589333` | 16 layers grown from the 8-layer K1 model |
| `histories/dense-32layer-run10d-lr-halved.jsonl` | `03-run10d-depth32-lr-halved-eval-history-20260906.json` | `f558951381f0c9f7` | 32 layers grown from the 16-layer model, half learning rate |
| `histories/moe-32layer-8expert.jsonl` | `16-final_logs-moe-32L-E8-best-model-history-20260906.json` | `65f391bfe4f6c021` | MoE grown from the 32-layer dense model, 8 experts, top-2 |
| `histories/dense-8layer-reset-control.jsonl` | `09-control_10b_optreset-run10b_control-20260906.json` | `b8285f7b1948bf2a` | control: the 8-layer K1 model, fresh optimizer only (for the 8 to 16 layer test) |
| `histories/dense-16layer-reset-control.jsonl` | `01-ablation_10d_16layer-run10c_control-20260906.json` | `17843d186b881d68` | control: the 16-layer model, fresh optimizer only (for the 16 to 32 layer test) |
| `logs/dense-32layer-full-lr.log` | `42-run10d_depth32-run10d_depth32_lr3.8e-4_CONTROL-20260906.log` | `86c0ec4cf2e87f5b` | 32 layers grown from the 16-layer model, full learning rate |
| `logs/dense-16layer-low-lr.log` | `11-final_logs-dense-16L-CONTROL-lr20pct-20260906.log` | `f809fc8f897c7d0a` | control: the 16-layer model at 20% learning rate, no experts |
| `logs/moe-16layer-8expert-low-lr.log` | `13-final_logs-moe-16L-E8-lr20pct-20260906.log` | `6409f9d27da1a157` | the 16-layer model grown into 8 experts, 20% learning rate |
| `moe_16expert_seeds/seed_2024.log` | `D_s2024.log` | `98340f70ee0c3a40` | MoE, 32 layers, 16 experts: kept score, router and warning lines |
| `moe_16expert_seeds/seed_2024.log` | `D_s2024.20260912T010348Z.log` | `fff59e6f6953459c` | MoE, 32 layers, 16 experts: kept score, router and warning lines |
| `moe_16expert_seeds/seed_8191.log` | `D_s8191.log` | `e3e13bb3650561a4` | MoE, 32 layers, 16 experts: kept score, router and warning lines |
| `moe_16expert_seeds/seed_8191.log` | `D_s8191.20260912T010352Z.log` | `db39cd122ac5ec2a` | MoE, 32 layers, 16 experts: kept score, router and warning lines |
| `moe_16expert_seeds/seed_20260905.log` | `D_s20260905.log` | `66729d40ee84986c` | MoE, 32 layers, 16 experts: kept score, router and warning lines |
| `moe_16expert_seeds/seed_20260905.log` | `D_s20260905.20260912T010358Z.log` | `4e35353b19c6424d` | MoE, 32 layers, 16 experts: kept score, router and warning lines |
| `moe_16expert_seeds/seed_4243.log` | `D_s4243.log` | `abc108e0b8eb6d79` | MoE, 32 layers, 16 experts: kept score, router and warning lines |
| `moe_16expert_seeds/seed_4243.log` | `D_s4243.20260912T010400Z.log` | `83a2945c8243eac3` | MoE, 32 layers, 16 experts: kept score, router and warning lines |
| `moe_16expert_seeds/seed_12345.log` | `D_s12345.log` | `45d7de2f5019407a` | MoE, 32 layers, 16 experts: kept score, router and warning lines |
| `moe_16expert_seeds/seed_12345.log` | `D_s12345.20260912T010356Z.log` | `a3386644b1f030e0` | MoE, 32 layers, 16 experts: kept score, router and warning lines |
| `moe_16expert_seeds/seed_65537.log` | `D_s65537.log` | `b5b618a810a7091a` | MoE, 32 layers, 16 experts: kept score, router and warning lines |
| `moe_16expert_seeds/seed_65537.log` | `D_s65537.20260912T010354Z.log` | `553cf9314c75c9a1` | MoE, 32 layers, 16 experts: kept score, router and warning lines |
| `moe_16expert_seeds/seed_31337.log` | `D_s31337000.20260912T040728Z.log` | `61a76833ac99f47c` | MoE, 32 layers, 16 experts: kept score, router and warning lines |
| `moe_16expert_seeds/seed_31337.log` | `D_s31337.log` | `654199ba947da179` | MoE, 32 layers, 16 experts: kept score, router and warning lines |
| `moe_16expert_seeds/seed_31337.log` | `D_s31337.20260912T010350Z.log` | `9af6318ce9d03f4c` | MoE, 32 layers, 16 experts: kept score, router and warning lines |
| `moe_16expert_seeds/seed_1337.log` | `D_s1337.log` | `5969c2553097621e` | MoE, 32 layers, 16 experts: kept score, router and warning lines |
| `moe_16expert_seeds/seed_1337.log` | `D_s1337.20260912T010346Z.log` | `6db3ae0cb9493498` | MoE, 32 layers, 16 experts: kept score, router and warning lines |
| `moe_16expert_seeds/seed_31337000.log` | `D_s31337000.20260912T040728Z.log` | `61a76833ac99f47c` | MoE, 32 layers, 16 experts: kept score, router and warning lines |
| `k1_vs_k2.json` | `03-k2-complete-run-result-20260907.md` | `6eec9603dbee74fe` | K2 numbers as recorded; K1 recomputed |
| `rescored_models.json` | `(scored here)` | `-` | saved models re-scored on CPU with src/score_model.py, 9,000 test rows each |
