---
title: "MAE 5110: Go2 Jump Task"
author: "Ryan Lee, rl693; Bo-Ruei Huang, bh574"
date: "2026-12-13"
documentclass: article
fontsize: 11pt
papersize: letter
geometry: margin=0.85in
pagestyle: empty
header-includes:
  - |
    ```{=latex}
    \usepackage{graphicx}
    \usepackage{titlesec}
    \titleformat{\section}{\normalfont\large\bfseries}{}{0pt}{}
    \titlespacing*{\section}{0pt}{1em}{0.35em}
    \setlength{\parindent}{0pt}
    \setlength{\parskip}{0.5em}
    \raggedbottom
    \makeatletter
    \renewcommand{\maketitle}{%
      \begingroup\centering
      {\Large\bfseries\@title\par}
      \vspace{0.35em}
      {\normalsize\@author\par}
      \endgroup\vspace{0.6em}}
    \makeatother
    % Start each example on a new PDF page without raw LaTeX in the Markdown body.
    \newif\ifoutlinefirstsection
    \outlinefirstsectiontrue
    \let\outlinesection\section
    % \renewcommand{\section}{%
    %   \ifoutlinefirstsection
    %     \outlinefirstsectionfalse
    %   \else
    %     \clearpage
    %   \fi
    %   \outlinesection}
    ```
bibliography: reference.bib
---

<!--
Copy this template for each proposal and replace the title, names, and prompts.
The headings are a starting point; adapt them if another structure communicates
your idea more clearly. This is an exploration, so say what you are still unsure about.
Include related work where it helps explain your idea.

Build from the folder containing your copy:
  pandoc project_outline.md --from=gfm+raw_attribute+smart --pdf-engine=pdflatex -o project_outline.pdf

The matching LaTeX template is generated with:
  pandoc project_outline.md --from=gfm+raw_attribute+smart --standalone -o project_outline.tex
-->

<!-- # *[MAE 5110: Go2 Jump Task]* -->

# Introduction

The goal of this project is to develop a jumping policy for the Unitree Go2 robot that enables it to take flight, reach a desired height, and land stably. Our approach draws inspiration from OmniJump [@omnijump_2025], a prior work on jumping with commanded heights and directions.

# Methods-Reward Function Design

<!-- The tables give unweighted reward-reader values $r_i$ and positive coefficients $w_i$.  Each ordinary term contributes $w_i\Delta t\,r_i$ to the control-step reward.  Penalty signs are included in the formulas.  -->

### Jump Readiness Terms

To encourage the robot to adopt a ready pose before jumping, we define readiness as maintaining stability for 0.3 seconds, where stability requires all four feet to be in contact with the ground and the body pose and velocities to remain within acceptable ranges around their nominal standing values. We define the readiness progress as
$B^R_k=\max\left(B^R_{k-1}, \operatorname{clip}\left(\frac{t_{\mathrm{settle},k}}{0.30,\mathrm{s}},0,1\right)\right)$
and reward its increment. 

<!-- Additionally, we provide a one-time readiness reward $C_k$ when the robot first achieves readiness. Throughout this work, indicator functions return 1 if the corresponding condition is satisfied and 0 otherwise.

| Reward term | Coefficient | Formula |
|:------------------------|----------:|:------------------------------------------------------|
| `jump_ready_progress` | 1.0 | $\sum_k(B^R_k-B^R_{k-1})/\Delta t$ |
| `jump_ready_completion` | 5.0 | $\sum_k C_k/\Delta t$ | -->

### Jump Launch Encouragement Terms

We define the launch velocity progress as $r_k=\operatorname{clip}\left(\frac{v_{z,k}}{\sqrt{2g\max(h_g-z_k,0.001)}},0,1\right)$, which measures how close the robot's vertical velocity $v_{z,k}$ is to the ideal launch velocity required to reach the target height $h_g$ from the current body height $z_k$. We also define the launch eligibility $L_k$ that indicates if the jump event is active (i.e., the jump trigger timer is positive), the jump has neither completed nor failed, and the launch has not yet ended. These criteria are empirically designed to prevent reward hacking through repeated failed launch or jump attempts rather than a single successful launch.

We then define the accumulated launch progress as
$$
B^L_k=
\begin{cases}
\max(B^L_{k-1},r_k), & L_k=1\ \text{and}\ h_g>z_k,\\
B^L_{k-1}, & \text{otherwise}.
\end{cases}
$$
and reward its increment.

<!-- | Reward term | Coefficient | Formula |
|:------------------------|----------:|:------------------------------------------------------|
| `jump_launch_velocity` | 10.0 | $\sum_k[f(B^L_k)-f(B^L_{k-1})]/\Delta t$, $f(b)=2b-b^2$ |
| `jump_launch_delay` | 1.1 | $-\sum_k L_k\,\delta t/\Delta t$ | -->

### Jump Height Terms
We encourage the robot to reach the target jump height $h_g$. To encourage a single jump, we define $E_k$ as an indicator of the first apex detection following a confirmed flight and activate the jump height reward only when $E_k=1$.

| Reward term | Coefficient | Formula |
|:------------------------|----------:|:------------------------------------------------------|
| `jump_apex` | 5.0 | $\sum_k E_k\exp[-((h_{\mathrm{peak},k}-h_g)/0.10)^2]/\Delta t$ |

### Landing Stability Terms

We define the landing progress $B^T_k$ based on the stable touchdown duration $t_{\mathrm{touchdown\ stable}}$, using the same stability criteria as readiness but applying them only after a confirmed flight and subsequent touchdown. 

$$
B^T_k=\max\!\left(
B^T_{k-1},
\operatorname{clip}\!\left(\frac{t_{\mathrm{touchdown\ stable},k}}{0.20\,\mathrm{s}},0,1\right)
\right).
$$
Additionally, we define $D_k$ to indicate the first stable landing after a flight. To provide a denser reward signal, we penalize linear and angular velocities whenever $A_k=1$, indicating that the robot has touched down after a flight but has not yet stabilized.

| Reward term | Coefficient | Formula |
|:------------------------|----------:|:------------------------------------------------------|
| `jump_touchdown_stability` | 5.0 | $\sum_k(B^T_k-B^T_{k-1})/\Delta t$ |
| `jump_landing` | 5.0 | $\sum_k D_k/\Delta t$ |
| `jump_postmotion` | 0.1 | $-\sum_k A_k(\lVert v_k\rVert^2/0.5^2+\lVert\omega_k\rVert^2/2.0^2)\,\delta t/\Delta t$ |


### Regularization and Penalty Terms

We have extra terms to regularize the robot's motion before and after the jump, as well as the overall torque and action change over the entire episode.  We also have a penalty term for joint limits, robot falling over, and taking flight before it is ready.

<!--
### Regularization Terms

| Reward term | Coefficient | Formula |
|:------------------------|----------:|:------------------------------------------------------|
| `jump_tilt` | 0.1 | $-\sum_k A_k(\theta_k/(20\pi/180))^2\,\delta t/\Delta t$ |
| `jump_drift` | 0.2 | $-\sum_k A_k(\lVert x_{xy,k}-x_{xy,\mathrm{trigger}}\rVert/0.20)^2\,\delta t/\Delta t$ |
| `jump_torque` | 0.01 | $-\sum_k\operatorname{mean}_j[(\tau_{j,k}/\tau^{\max}_j)^2]\,\delta t/\Delta t$ |
| `jump_action_change` | 0.01 | $-\sum_k\operatorname{mean}_j[((u_{j,n}-u_{j,n-1})/s_u)^2]\,\delta t/\Delta t$ |
| `jump_unsafe` | 1.0 | $-\sum_k\operatorname{mean}_j[(d_{j,k}/(q^+_j-q^-_j))^2]\,\delta t/\Delta t$ |

### Failure Penalty Terms

| Reward term | Coefficient | Formula |
|:------------------------|----------:|:------------------------------------------------------|
| `jump_terminal_unsafe` | 1.0 | $(I_{\mathrm{unsafe}}-5F)/\Delta t$ |
-->

## Methods-Policy Design

The policy is a feedforward neural network that maps the observation vector to 12 joint position targets. We adopt the same observation space as go2trot, except that the velocity commands are replaced with target height value and a jump trigger timer. The timer measures the elapsed time since the jump trigger, capped at 5 seconds, and takes a value of -1 when the trigger is inactive.

## Methods-Training

We use the PPO algorithm with the following hyperparameters: discount factor $\gamma=0.995$, GAE $\lambda=0.975$.  In addition, to achieve a better jump performance, we create a wider range of initial state distributions by doing a script jump (regardless of landing success) and sample from one of the three stages: ordinary standing pose, intermediate take-off poses, and the airborne pose.  Initially, the distribution over the three stages is 40\%-25\%-35\%, and at the end of training, it is 75\%-10\%-15\%.  

## Methods-Experiments

We evaluate the go2 jump task performance by the foot-contact timing, which tells us about when the robot takes flight and when it lands.  We will also compare the measured jump height with the target jump height. Jump height could be very noisy since it seems the on-board body-hight estimation is turned off during the deployment of our own policy.

# Sim-to-Real Results & Discussion
<!-- ## Sim to Real Transfer -->
<!-- ### Joint Torque Controller Gain
We initially trained the policy with a nominal P gain of 80, which facilitated learning but was potentially too aggressive for real-world deployment. We subsequently improved the training procedure by initializing simulated rollouts with states from different phases of flight, enabling faster learning even with lower gains. -->

<!-- ### Incautious Modifications to the Simultation Backends
To obtain foot contact information in simulation (to tell the start time of a jump), we added a custom getter directly to the MuJoCo backend, bypassing the common interface that ensures interchangeability between MuJoCo and VSim. Consequently, early policies trained in VSim ignored the jump trigger and attempted to jump before reaching a stable standing pose. Without the getter, the policies exploited the apex height reward by jumping prematurely. -->

<!-- ### Jump Trigger Bug
The policy receives a timer indicating how long the jump trigger has been active. Early versions used an uncapped timer, resulting in out-of-distribution errors at large timer values. This issue was resolved by capping the timer.  -->

## Launch and Flight Performance

Due to the lack of built-in body height estimation when deploying custom policies, we estimated body height using a combination of an extended Kalman filter [@go2_odometry_2024] and IMU dead reckoning. Fig. 1 compares the height trajectories of policies trained using different simulation backends against their respective target heights. All three policies with confirmed flights performed similarly, achieving apex heights of 0.4–0.5 m, below their target heights of 0.55–0.64 m.

![Body height estimation after the jump trigger.](analysis/sim2real/figures/flight_height_four_foot/all_flights_height_overlay.png)

Although the learned policies successfully launch the robot into the air, they fail to reach the target height. We attribute this limitation to the difficulty of learning a deep crouch followed by rapid limb extension, which can be qualitatively observed from Fig. 1: there is very little downward motion before the jump.

## Landing Performance

As a case study, Fig. 2 shows the total foot contact force and the robot's roll and pitch angles over the first second following the jump trigger. The flight phase, identified by near-zero foot contact forces, is highlighted in green. Several force spikes occur after touchdown, while the roll magnitude remains between 10 and 20 degrees. Although we have not yet established a baseline for a proper landing, qualitative observations indicate that the robot requires several recovery steps and still exhibits residual postural imbalance.

![Landing performance of Mujoco-v0.5](analysis/sim2real/figures/2026-12-08_06-34-11_trigger1_force_roll_pitch.png)

# Conclusion & Outlook
Although our policy successfully takes flight, two challenges remain: insufficient jump height and limited landing stability. To address the former, a promising next step is to learn more aggressive jumping motions through behavior cloning from scripted or model predictive control-based jumps, followed by reinforcement learning to fine-tune the policy for safer landings. To improve landing stability, we could increase the proportion of training rollouts initialized in mid-air, allowing the policy to learn more controlled and stable landings.

<!--
Optional: put supporting figures on a second page. Each top-level heading starts
a new PDF page. To add a figures page, uncomment the following lines and replace
the path and caption:

# Supporting figures

![Caption explaining how the figure helps communicate your idea.](figure.png)
-->
