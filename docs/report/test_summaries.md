# Deployment test summaries

Across six policies and 13 deployment logs, 11 of 16 scorable activations met the stable-stand criterion, and 12 of 19 jump triggers produced a confirmed flight within one second.

| Policy | Training metadata | Export → test date (2026) | Test logs | Stable stand after activation | Confirmed jump after trigger |
|---|---|---|---:|---:|---:|
| `2280a297` | `go2jump`, run `Dec04_23-52-34_`; backend and iteration unknown | Dec 5 → Dec 6 | 3 | 0/3 (0%); 1 unscored | 0 triggers (N/A) |
| `450769a7` | Standing-reference v0.5, run `Dec06_18-09-41`; backend and iteration unverified | Dec 6 → Dec 7 | 1 | 1/2 (50%) | 0/1 (0%) |
| `5655e766` · vsim-v0.5 | Run `Dec06_17-31-39`; VSim attribution unverified, iteration unknown | Dec 6 → Dec 7 | 4 | 5/6 (83%); 1 unscored | 5/7 (71%) |
| `2fe70559` | Same recorded training run as `450769a7`, but a different policy hash; backend and iteration unverified | Dec 6 → Dec 7 | 2 | 2/2 (100%); 1 unscored | 0/4 (0%) |
| `8f55d1cf` · mujoco-v0.5 | Verified: MuJoCo Warp, PPO2, iteration 1,000, 2,048 worlds, seed 17 | Dec 7 → Dec 8 | 1 | 1/1 (100%) | 6/6 (100%) |
| `3acdcf41` · vsim-v0.6 | Run name indicates VSim, 4,096 worlds, seed 0; iteration unknown | Dec 7 → Dec 8 | 2 | 2/2 (100%) | 1/1 (100%) |
| **Total** | | | **13** | **11/16 (69%); 3 unscored** | **12/19 (63%)** |

- **Stable stand:** Estimated body height stayed strictly above 0.30 m for the first second after the first logged policy action. Two episodes had no logged action, and one exited custom control before one second; these were unscored.
- **Confirmed jump:** The foot-force and IMU detector found takeoff within one second of an accepted trigger. This does not score target-height accuracy or landing quality. One activation can contain multiple jump triggers, so the two metrics use different denominators.
- **Deployment settings:** All bundles list 47 observations, 12 actions, and nominal PD gains of Kp = 30 and Kd = 2. The six runs in the flight overlay held those gains on every valid logged row. Outside that overlay, one `2280a297` run logged effective Kp = 39, and one `2fe70559` run had a single effective Kp = 33 row.
