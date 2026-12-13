# Go2 jump v0.6: details

This summary describes v0.6 (commit `b996e92`), using
`Go2JumpAlignedRunnerCfg`, including the default `V05` standing-reference training
recipe. The jump-specific reward configuration replaces the inherited trot
rewards. Coefficients below include the aligned configuration overrides.

## Reward terms and coefficients

All configured coefficients are positive. Penalty terms return negative values;
their signs are part of the term definition, not the coefficient.

| Reward term | Coefficient | Actual formula (unweighted reward reader) | Definition / purpose |
| --- | ---: | --- | --- |
| `jump_ready_progress` | 1.0 | $\sum_k(B^R_k-B^R_{k-1})/\Delta t$ | Reward increases in the best fraction of a continuous 0.30 s stable standing hold before triggering. Total progress credit is at most one unit per readiness cycle. |
| `jump_ready_completion` | 5.0 | $\sum_k C_k/\Delta t$ | One-time bonus for completing that stable standing hold. |
| `jump_launch_velocity` | 10.0 | $\sum_k[f(B^L_k)-f(B^L_{k-1})]/\Delta t$, $f(b)=2b-b^2$ | Reward improvements in the best concave launch score. |
| `jump_launch_delay` | 1.1 | $-\sum_k L_k\,\delta t/\Delta t$ | Negative elapsed time while launch remains incomplete; encourages prompt takeoff. |
| `jump_apex` | 5.0 | $\sum_k E_k\exp[-((h_{\mathrm{peak},k}-h_g)/0.10)^2]/\Delta t$ | One-time score at the first confirmed airborne apex. Heights are absolute root/body-origin heights in metres, not rise above standing. |
| `jump_touchdown_stability` | 5.0 | $\sum_k(B^T_k-B^T_{k-1})/\Delta t$ | Reward increases in the best fraction of a continuous 0.20 s stable hold after confirmed flight and touchdown. Does not require valid-launch qualification. |
| `jump_landing` | 5.0 | $\sum_k D_k/\Delta t$ | One-time bonus for a continuous 0.20 s stable hold after touchdown, provided the launch qualified. |
| `jump_tilt` | 0.1 | $-\sum_k A_k(\theta_k/(20\pi/180))^2\,\delta t/\Delta t$ | Penalize body tilt during the active event until recovery completes. |
| `jump_drift` | 0.2 | $-\sum_k A_k(\lVert x_{xy,k}-x_{xy,\mathrm{trigger}}\rVert/0.20)^2\,\delta t/\Delta t$ | Penalize horizontal displacement from the trigger position during the active event until recovery completes. |
| `jump_postmotion` | 0.1 | $-\sum_k A_k T_k(\lVert v_k\rVert^2/0.5^2+\lVert\omega_k\rVert^2/2.0^2)\,\delta t/\Delta t$ | Penalize motion after touchdown during the active event until recovery completes. |
| `jump_torque` | 0.01 | $-\sum_k\operatorname{mean}_j[(\tau_{j,k}/\tau^{\max}_j)^2]\,\delta t/\Delta t$ | Penalize normalized joint torque throughout the episode. |
| `jump_action_change` | 0.01 | $-\sum_k\operatorname{mean}_j[((u_{j,n}-u_{j,n-1})/s_u)^2]\,\delta t/\Delta t$ | Penalize change in the applied residual position target, expressed in policy action units, throughout the episode. The change is held constant over a control step. |
| `jump_unsafe` | 1.0 | $-\sum_k\operatorname{mean}_j[(d_{j,k}/(q^+_j-q^-_j))^2]\,\delta t/\Delta t$ | Penalize joint-position violations outside the central 90% of each allowed range throughout the episode. |
| `jump_terminal_unsafe` | 1.0 | $(I_{\mathrm{unsafe}}-5F)/\Delta t$ | On true termination only: the current control step's integrated joint-limit penalty, minus 5 if forbidden non-foot contact occurred. Replaces ordinary rewards on that step. |

### Settle criteria

For v0.6 aligned Go2 jump, all conditions below must hold continuously for
0.30 s to complete readiness. They are checked every physics substep; failure
of any condition resets the continuous settle timer to zero, but does not reset
the best-progress reward memory $B^R$.

| Criterion | Threshold |
| --- | --- |
| All four feet supported | Each foot's vertical contact force >5 N |
| No forbidden contact | Every non-foot contact force magnitude ≤5 N |
| Body tilt from upright | <10° |
| Root linear speed (3D magnitude) | <0.15 m/s |
| Root angular speed (3D magnitude) | <0.5 rad/s |
| Root height near standing height | $\lvert z-0.319\rvert<0.04$ m |

### Formula notation

The formulas above are the values returned by `_reward_jump_*`, **before** the
runner multiplies by the listed coefficient and control timestep $\Delta t$.
Thus a term's contribution to the training reward is $w_i\Delta t\,r_i$,
subject to terminal masking. Each sum covers physics samples $k$ within one
control step; $\delta t$ is the physics timestep.

- $A_k$ is the active-event indicator excluding completed recovery; $T_k$ is the
  latched touchdown indicator. $L_k$ indicates an active, pending, non-forbidden
  event whose launch is not yet complete (the aligned launch gate).
- $C_k$, $E_k$, and $D_k$ are one-time indicators for first readiness completion,
  the first qualifying apex, and first qualified landing, respectively.
- $B^R$ is the running maximum of the eligible stable-standing fraction
  $\operatorname{clip}(t_{\mathrm{settle}}/0.30,0,1)$, frozen after its completion
  payment. When readiness is accepted at the floating-point duration tolerance,
  the fraction is set to exactly one.
- $B^T$ is the running maximum of
  $\operatorname{clip}(t_{\mathrm{touchdown\ stable}}/0.20,0,1)$.
  This timer accumulates only during eligible stable samples after confirmed
  flight and touchdown, and resets to zero otherwise.
- $B^L$ is the running maximum of
  $r_k=\operatorname{clip}(v_{z,k}/\sqrt{2(9.81)\max(h_g-z_k,0.001)},0,1)$,
  updated only when $L_k=1$ and $h_g-z_k>0$. Running maxima are retained between
  control steps; differences use the previous physics sample's maximum.
- $\theta_k$ is body tilt in radians; $v_k$ and $\omega_k$ are world-frame root
  linear and angular velocities. $u_{j,n}$ is the applied residual position
  target at control step $n$, and $s_u$ is `scales["dof_pos_target"]`.
- For joint $j$ with physical limits $\ell_j,h_j$, define
  $c_j=(\ell_j+h_j)/2$ and $q^\pm_j=c_j\pm0.45(h_j-\ell_j)$.
  The violation is
  $d_{j,k}=\max(q^-_j-q_{j,k},0)+\max(q_{j,k}-q^+_j,0)$.
- $I_{\mathrm{unsafe}}$ is the negative joint-limit cost accumulated over the
  control step (the numerator of `jump_unsafe`), and $F$ is one if any forbidden
  non-foot contact occurred during that step, zero otherwise.

## Accounting and qualification

- **Time-integrated terms:** launch delay, tilt, drift, post-touchdown motion,
  torque, action change, and joint-limit violations accumulate at physics
  frequency with the physics timestep. Their coefficients therefore weight
  accumulated costs over time, rather than a fixed cost per control step.
- **Discrete bonuses/progress:** readiness, launch-score improvements, apex,
  touchdown-stability progress, and landing are not time-integrated. Reward
  readers divide by the control timestep and the runner multiplies by the same
  timestep, preserving each weighted payment.
- **Launch shaping:** with `rise = goal_height - root_height`, the velocity
  denominator is `sqrt(2 * 9.81 * max(rise, 0.001))`. Progress is credited only
  while the goal remains above the root and the event is pending, non-forbidden,
  and not launch-complete. Best-score accounting prevents repeated payment for
  regaining an already-achieved score; maximum launch-score credit is 10.
- **Qualified launch:** confirmed flight (all feet unsupported for 0.01 s) and
  positive upward velocity sufficient to reach the goal must occur on the same
  physics sample. This qualification gates landing and recovery, but not the
  separate touchdown-stability progress reward.
- **Stable standing/landing:** all four feet must have vertical support force
  above 5 N, with no forbidden contact, tilt below 10 degrees, linear speed below
  0.15 m/s, angular speed below 0.5 rad/s, and root height within 0.04 m of
  0.319 m. Successful landing is followed by a 0.50 s recovery interval.
- **Termination:** forbidden non-foot contact above 5 N or rejection of an unready
  scheduled trigger is a true termination. Only `jump_terminal_unsafe` is used
  on that control step. Trigger rejection has no separate fixed penalty; the
  fixed -5 component applies only to forbidden contact. Deadlines and completed
  recovery are timeouts, not true terminations.

## Initial robot state and domain randomization

The tables below distinguish the ordinary reset (`reset_to_basic`) from the
training-only reference-start curriculum. The default `V05` launcher uses
`go2jump_standing_reference` / `Go2JumpStandingCfg`; plain `go2jump` uses
`Go2JumpAlignedCfg`. They share the ordinary reset pose and physical randomization,
but differ in nominal stiffness, waiting schedule, and reference initialization.
Values describe reset assignments, not a guaranteed pose after physics settling.

### Ordinary reset state

| State / parameter | Initial value | Notes |
| --- | --- | --- |
| Root/body-origin position | `(0, 0, 0.3337)` m relative to environment origin | Flat ground; the reset height is not the settled standing height of 0.319 m. |
| Root orientation | Quaternion `(x, y, z, w) = (0, 0, 0, 1)` | Upright, zero roll/pitch/yaw. |
| Root linear velocity | `(0, 0, 0)` m/s | No random velocity perturbation at ordinary reset. |
| Root angular velocity | `(0, 0, 0)` rad/s | No random angular perturbation at ordinary reset. |
| Hip angles, all four legs | 0 rad | Static nominal posture. |
| Thigh angles, all four legs | 0.75 rad | Static nominal posture. |
| Calf angles, all four legs | -1.50 rad | Static nominal posture. |
| Joint velocities | 0 rad/s for all 12 joints | Assigned by `reset_to_basic`. |
| Applied/raw residual position targets | 0 rad | Initial PD targets are the nominal joint angles; action-filter history is reset. |
| Gait oscillator | Phase 0; frequency 2 Hz | Aligned interface reset; not a randomly sampled phase/frequency. |
| Jump state | `ready=False`, `active=False`, `jump_armed=False`, outcome 0 | Flight, launch, apex, touchdown, and recovery flags/timers are cleared. |
| Trigger observation | `time_since_trigger = -1` | Sentinel for no accepted trigger. |
| Goal / pending goal | 0.55 m | Aligned reset value; automatic scheduling later chooses 0.45 or 0.50 m. |
| Episode counter | 0 | Initial episode counters are not randomized; episode limit is 7 s. |
| Nominal PD gains | `V05`: $K_p=30$ Nm/rad, $K_d=2$ Nm·s/rad; plain aligned: $K_p=80$, $K_d=2$ | Same nominal values for all joints, before episodic gain scaling. |
| Action filter and rates | EMA time constant 0.095 s; control 100 Hz; desired physics 200 Hz | Applies to both standing-reference and plain aligned configurations. |

The inherited `root_pos_range`, `root_vel_range`, and `dof_pos_range` settings
are **not used** by `reset_to_basic`; they do not imply random pose/velocity
perturbations for this task. Public `reset()` advances physics, so its returned
state can differ from the assignments above. Assisted starts instead restore
poses, velocities, controller history, and event state from a reference snapshot.

### Physical domain randomization and task sampling

$\mathcal U(a,b)$ denotes a continuous uniform distribution. Startup samples are
kept across episode resets; episodic scales multiply nominal values, not the
previous episode's randomized values. These are the default configured ranges
without CLI domain-randomization overrides.

| Quantity | Distribution / resulting range | Sampling scope / timing |
| --- | --- | --- |
| Effective contact friction $\mu$ | $\mathcal U(0.5,1.0)$ | Once per environment at startup. Maps to MuJoCo sliding friction or VSim static and dynamic friction. |
| Link mass and diagonal inertia | $s_j\sim\mathcal U(0.9,1.2)$; $m_j=s_jm_{j,0}$, $I_j=s_jI_{j,0}$ | Independent sample per robot link and environment at startup; a link's mass and inertia share its scale. |
| Proportional gains | $s_{p,j}\sim\mathcal U(0.9,1.1)$; $K_{p,j}=s_{p,j}K_{p,0}$ | Per joint/environment at each episode reset. `V05`: 27–33 Nm/rad; plain aligned: 72–88 Nm/rad. |
| Derivative gains | $s_{d,j}\sim\mathcal U(0.8,1.2)$; $K_{d,j}=s_{d,j}K_{d,0}$ | Per joint/environment at each episode reset; 1.6–2.4 Nm·s/rad for both configurations. |
| External pushes | Disabled | `push_robots.toggle=False`; no scheduled push distribution. |
| Actor observation noise | Disabled | `actor.add_noise=False`; inherited noise magnitudes are not active. |
| Ordinary reset pose and velocities | Deterministic values in the preceding table | No additional reset-state noise. Reference starts are a separate discrete distribution below. |
| Scheduled goal height | Discrete uniform over `{0.45, 0.50}` m | Chosen for automatic trigger scheduling; not the legacy continuous goal range `[0.45, 0.65]`. |
| `V05` ordinary no-trigger selection | Bernoulli with probability 0.25 | On ordinary standing resets; assisted starts have already consumed their event. |
| `V05` automatic trigger time, when enabled | $0.30+\mathcal U(0,2.70)$ s | Measured from software reset; readiness is checked at the scheduled boundary, with rejection terminating the episode. |
| Plain aligned automatic trigger time | $0.30+\mathcal U(0,1.00)$ s | No configured no-trigger mixture; same readiness gate. |

### Training-only reference-start distribution (`V05`)

For a full training run, the current PPO update selects the categorical reset
distribution below. Smoke runs use boundaries 4 and 7 instead of 400 and 1000.
Reference initialization is enabled by the launcher, not by the ordinary reset
configuration alone.

| Reset category | Updates ≤400 | Updates 401–1000 | Updates >1000 | State source |
| --- | ---: | ---: | ---: | --- |
| Standing (ordinary reset) | 40% | 60% | 75% | Nominal reset above; 25% of this category has no scheduled trigger. |
| Triggered | 10% | 8% | 4% | Snapshot at control tick 0 or 1 after trigger. |
| Early descent | 8% | 6% | 3% | Snapshot at tick 5 or 12. |
| Crouch | 4% | 3.5% | 1.75% | Snapshot at tick 22 or 28. |
| Extension | 3% | 2.5% | 1.25% | Snapshot at tick 35 or 42. |
| Synthetic airborne / landing-only | 35% | 20% | 15% | Tick 47 or 52 flight snapshot, translated to a sampled root height below. |

| Airborne root height | Updates ≤400 | Updates 401–1000 | Updates >1000 |
| --- | ---: | ---: | ---: |
| 0.45 m | 55% | 30% | 20% |
| 0.50 m | 30% | 25% | 20% |
| 0.55 m | 15% | 20% | 20% |
| 0.60 m | 0% | 15% | 20% |
| 0.65 m | 0% | 10% | 20% |

Height probabilities are conditional on selecting an airborne start. Each
takeoff category samples uniformly among four snapshots (two capture ticks ×
two goals, 0.45/0.50 m). Each airborne height samples uniformly among eight
snapshots (two ticks × two goals × two roll-perturbation branches). The branches
apply roll increments of ±0.025 rad and angular-x velocity increments of
±0.125 rad/s during reference generation; the resulting stored state is restored
without additional continuous state noise. Airborne starts have confirmed flight,
an already-recorded apex, and no qualified launch: they train landing rather than
earning credit for a launch that the policy did not perform.

The reference bank is generated deterministically with MuJoCo CPU, seed 17, and
domain randomization **off**. The actual training environments still retain their
startup physical samples and resample their episodic PD scales on reset.

## PPO and rollout specification

These are the full-run defaults for the aligned runner, including the `V05`
recipe, without command-line overrides. A **rollout collection window** is not
a complete episode: worlds continue across PPO updates unless an episode ends,
and a reset world continues contributing samples to the same collection window.

### Collection geometry and episode limits

| Item | Value | Meaning |
| --- | --- | --- |
| Parallel worlds | 2,048 | Default `num_envs` for the aligned configuration. |
| Actor / control rate | 100 Hz / 100 Hz | One policy action per control step, $\Delta t=0.01$ s. |
| Physics rate | 200 Hz | Two physics substeps per control step, $\delta t=0.005$ s. |
| Rollout size per PPO update | 65,536 transitions | Total across all worlds, not per world. |
| Collection length per world | $65536/2048=32$ policy steps | Runner uses `max(1, rollout_size // num_envs)`. |
| Simulated time per collection window | 0.32 s per world | 655.36 world-seconds of aggregate simulation per PPO update; not wall-clock time. |
| Longest training episode | 7 s (700 control steps) | Noninteractive global episode horizon; earlier failure, deadline, or recovery can end it. Reference starts can restore nonzero episode age, shortening remaining time. |
| Post-trigger event limit | 3 s | Uses uncapped elapsed time; the 5 s observation timer cap does not extend this deadline. |
| Successful landing / recovery | 0.20 s stable landing hold, then 0.50 s recovery | Qualified launch is required to complete this success path. |
| Full-run training budget | 1,000 PPO updates; seed 17 | Checkpoint every 100 updates; launcher permits a different update budget. |
| `V05` smoke geometry | 32 worlds, 1,024 transitions, 32 steps/world; batch size 512 | Same 0.32 s collection duration; smoke training lasts 10 updates. |

### Episode termination and truncation

| Condition | Classification | Reset / return treatment |
| --- | --- | --- |
| Any non-foot contact force norm >5 N | True termination, outcome 2 | Ends the episode; ordinary reward is replaced by terminal reward. No value bootstrap at this transition. |
| Robot not ready at its scheduled trigger boundary | True termination, outcome 4 | `ready_or_terminate` rejects the trigger and ends the episode; no value bootstrap. |
| 3 s event deadline reached before recovery completes | Timeout, outcome 3 | Ends the episode with timeout bootstrapping. Applies even if a landing was recorded but recovery is unfinished. |
| Qualified landing followed by completed recovery | Timeout, outcome 1 | Successful episode end; timeout bootstrapping. |
| Global 7 s horizon reached | Timeout, outcome 3 | Ends ordinary no-trigger episodes too; true physical/trigger failures take precedence. |
| Legacy 2 s readiness deadline | Disabled for the aligned interface | The configured value is inherited, but its deadline mask is cleared in `deploy_v1`. |
| End of 32-step collection window | PPO segment boundary only | Does not reset the world; bootstrap from the next critic observation. |

Both true termination and timeout stop GAE propagation into the next episode.
The implementation's timeout correction is specifically $+\gamma V(s_t)$
(the current stored value), **not** a value evaluated at the pre-reset terminal
observation. For an ordinary transition the TD error is
$\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$, and GAE recurses as
$A_t=\delta_t+\gamma\lambda(1-d_t)A_{t+1}$, with $d_t$ indicating either kind
of episode end. Interactive playback is exempt from the global 7 s horizon;
the limits above describe training.

### PPO hyperparameters

| Setting | Effective value | Notes |
| --- | --- | --- |
| Algorithm / runner | `PPO2` / `OnPolicyRunner` | Separate actor and critic optimization. |
| Discount factor $\gamma$ | **0.995** | Derived from `discount_horizon=2.0` s at $\Delta t=0.01$ s. |
| GAE parameter $\lambda$ (`lam`) | **0.975** | Derived from `GAE_bootstrap_horizon=0.4` s at the same timestep. |
| Horizon conversion | $1-1/\lfloor H/\Delta t\rfloor$ | Used for both factors; overrides inherited `gamma=0.99`, `lam=0.95`. |
| Minibatch size | 32,768 transitions | Two minibatches span the full 65,536-transition rollout. |
| Gradient steps per update | 24 critic steps + 24 actor steps | Each pass is equivalent to 12 shuffled epochs with two minibatches per epoch; critic is updated first. |
| PPO clipping $\epsilon$ | 0.2 | Importance ratio clipped to `[0.8, 1.2]`. |
| Value clipping | Enabled, ±0.2 | Uses the maximum of clipped and unclipped squared value errors. |
| Entropy coefficient | 0.001 | Actor objective is clipped surrogate loss minus this coefficient times mean entropy. |
| Optimizer | Adam, separately for actor and critic | Both start at learning rate $10^{-3}$. |
| Actor learning-rate schedule | Adaptive KL; target 0.01 | Divide rate by 1.5 if KL >0.02; multiply by 1.5 if 0<KL<0.005. Clamp to `[2e-5, 1e-2]`. |
| Critic learning rate | $10^{-3}$ | The adaptive schedule changes only the actor optimizer. |
| Gradient norm clipping | 1.0 | Applied separately to actor and critic. |
| Advantage normalization | Enabled | Normalize over collected advantages before actor updates; returns use unnormalized GAE plus the stored values. |
| Actor network | Hidden layers `[256, 256, 128]`, ELU | Observation normalization disabled. |
| Critic network | Hidden layers `[128, 64]`, ELU | Uses additional privileged observations; observation normalization disabled. |

## Source references

- [Reward coefficients and aligned overrides](../../gym/envs/go2/go2jump_config.py):
  `Go2JumpRunnerCfg.critic.reward` and `Go2JumpAlignedRunnerCfg.critic.reward`.
- [Reward definitions and event gates](../../gym/envs/go2/go2jump.py):
  `_update_jump_state`, `_update_readiness_reward`,
  `_update_touchdown_stability_reward`, `_accumulate_rewards`,
  `_accumulate_launch_rewards`, and `_reward_jump_*`.
- [Training recipe](../../start_from_scratch_train.py) and
  [task registration](../../gym/envs/__init__.py).
- [Inherited Go2 defaults](../../gym/envs/go2/go2_config.py),
  [trot overrides](../../gym/envs/go2/go2trot_config.py), and
  [ordinary reset implementation](../../gym/envs/base/legged_robot.py).
- [Domain-randomization sampling](../../gym/envs/base/domain_randomization.py).
- [Standing-reference initialization](../../gym/envs/go2/jump_standing_reference.py),
  [persistent reset distributions](../../gym/envs/go2/jump_persistent_reference.py),
  and [reference-bank generation](../../gym/envs/go2/jump_complete_reference.py).
- [Reward weighting and terminal masking](../../learning/runners/on_policy_runner.py):
  `update_rewards_dict`.
- [Runtime discount conversion](../../gym/utils/task_registry.py) and
  [horizon-to-factor formula](../../learning/utils/utils.py).
- [PPO2 optimization](../../learning/algorithms/ppo2.py) and
  [GAE / minibatch implementation](../../learning/utils/dict_utils.py).
