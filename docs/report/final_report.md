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
    \renewcommand{\section}{%
      \ifoutlinefirstsection\outlinefirstsectionfalse\else\clearpage\fi
      \outlinesection}
    ```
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

# *[MAE 5110: Go2 Jump Task]*

## Introduction



## Related Work

## Methods

### Reward Function Design

The tables give unweighted reward-reader values $r_i$ and positive coefficients $w_i$.  Each ordinary term contributes $w_i\Delta t\,r_i$ to the control-step reward.  Penalty signs are included in the formulas. 

#### Jump Readiness Terms

We want to encourage the robot to be in a ready pose before it jumps.  We define the readiness to be "stay stable for 0.3 seconds" where stable means all four feet are supported and the body pose and velocities are within acceptable ranges around the nominal standing value.  We define the readiness progress so far $B^R_k=\max\!\left(B^R_{k-1},
\operatorname{clip}\!\left(\frac{t_{\mathrm{settle},k}}{0.30\,\mathrm{s}},0,1\right)\right)$ and encourage the increment of the progress.  Additionally, we define 
$$
C_k=
\begin{cases}
1, & \text{if readiness is completed for the first time at substep }k,\\
0, & \text{otherwise}.
\end{cases}
$$
as a one time indicator for readiness completion.

| Reward term | Coefficient | Formula |
| --- | ---: | --- |
| `jump_ready_progress` | 1.0 | $\sum_k(B^R_k-B^R_{k-1})/\Delta t$ |
| `jump_ready_completion` | 5.0 | $\sum_k C_k/\Delta t$ |

#### Jump Launch Encouragement Terms

We define the launch velocity progress $
r_k=\operatorname{clip}\!\left(
\frac{v_{z,k}}{\sqrt{2g\max(h_g-z_k,0.001)}},\,0,\,1
\right)$, which indicates how close the robot's vertical velocity is to the ideal launch velocity for reaching the target height $h_g$.  We also define $L_k$ as the launch eligibility indicator, which is 1 if the jump event is active (positive jump trigger timer), the jump is not yet completed nor failed, and the robot have not yet finished the launch.  The criteria is empirical to avoid reward hacking by repeated failed launches or jumps instead of a single successful launch. 

Then, we define the launch progress so far 
$$
B^L_k=
\begin{cases}
\max(B^L_{k-1},r_k), & L_k=1\ \text{and}\ h_g>z_k,\\
B^L_{k-1}, & \text{otherwise}.
\end{cases}
$$
and encourage the increment of the progress.  

| Reward term | Coefficient | Formula |
| --- | ---: | --- |
| `jump_launch_velocity` | 10.0 | $\sum_k[f(B^L_k)-f(B^L_{k-1})]/\Delta t$, $f(b)=2b-b^2$ |
| `jump_launch_delay` | 1.1 | $-\sum_k L_k\,\delta t/\Delta t$ |

#### Jump Height Terms
We encourage the robot to reach the target jump height $h_g$.  To encourage jumping only once, we define 
$$
E_k=
\begin{cases}
1, & \text{when the first apex is detected after confirmed flight},\\
0, & \text{otherwise}.
\end{cases}
$$
and only activate the reward when the apex is detected for the first time.

| Reward term | Coefficient | Formula |
| --- | ---: | --- |
| `jump_apex` | 5.0 | $\sum_k E_k\exp[-((h_{\mathrm{peak},k}-h_g)/0.10)^2]/\Delta t$ |

#### Landing Stability Terms

| Reward term | Coefficient | Formula |
| --- | ---: | --- |
| `jump_touchdown_stability` | 5.0 | $\sum_k(B^T_k-B^T_{k-1})/\Delta t$ |
| `jump_landing` | 5.0 | $\sum_k D_k/\Delta t$ |
| `jump_postmotion` | 0.1 | $-\sum_k A_k T_k(\lVert v_k\rVert^2/0.5^2+\lVert\omega_k\rVert^2/2.0^2)\,\delta t/\Delta t$ |

#### Regularization Terms

| Reward term | Coefficient | Formula |
| --- | ---: | --- |
| `jump_tilt` | 0.1 | $-\sum_k A_k(\theta_k/(20\pi/180))^2\,\delta t/\Delta t$ |
| `jump_drift` | 0.2 | $-\sum_k A_k(\lVert x_{xy,k}-x_{xy,\mathrm{trigger}}\rVert/0.20)^2\,\delta t/\Delta t$ |
| `jump_torque` | 0.01 | $-\sum_k\operatorname{mean}_j[(\tau_{j,k}/\tau^{\max}_j)^2]\,\delta t/\Delta t$ |
| `jump_action_change` | 0.01 | $-\sum_k\operatorname{mean}_j[((u_{j,n}-u_{j,n-1})/s_u)^2]\,\delta t/\Delta t$ |
| `jump_unsafe` | 1.0 | $-\sum_k\operatorname{mean}_j[(d_{j,k}/(q^+_j-q^-_j))^2]\,\delta t/\Delta t$ |

#### Failure Penalty Terms

| Reward term | Coefficient | Formula |
| --- | ---: | --- |
| `jump_terminal_unsafe` | 1.0 | $(I_{\mathrm{unsafe}}-5F)/\Delta t$ |

**Notation key.** $\Delta t=0.01$ s is the control timestep and
$\delta t=0.005$ s is the physics timestep. Each $\sum_k$ covers physics
substeps within one control step; $n$ indexes control steps and $j$ joints.

- $A_k$ indicates an active event before recovery completes; $T_k$ indicates
  latched touchdown. $L_k$ indicates an active, pending, non-forbidden event
  whose launch is incomplete.
- $C_k$, $E_k$, and $D_k$ are one-time indicators for readiness completion,
  the first confirmed airborne apex, and qualified stable landing, respectively.
- $B^R$ and $B^T$ are running maxima of the eligible stable-hold fractions
  $\operatorname{clip}(t_{\mathrm{settle}}/0.30,0,1)$ and
  $\operatorname{clip}(t_{\mathrm{touchdown\ stable}}/0.20,0,1)$.
  Readiness progress stops after completion; touchdown stability does not
  require valid-launch qualification.
- $B^L$ is the running maximum of
  $\operatorname{clip}(v_{z,k}/\sqrt{2(9.81)\max(h_g-z_k,0.001)},0,1)$,
  updated only when $L_k=1$ and $h_g>z_k$. Differences in running maxima
  compare consecutive physics samples.
- $h_g$, $h_{\mathrm{peak}}$, and $z$ are target, peak, and current absolute
  root heights in metres. $x_{xy}$ is horizontal root position; $\theta$ is
  body tilt in radians; $v$ and $\omega$ are world-frame root velocities.
- $\tau_j$ and $\tau^{\max}_j$ are joint torque and its limit; $u_{j,n}$ is
  the applied residual position target and $s_u$ its policy-action scale.
- With physical joint limits $\ell_j,h_j$, define
  $c_j=(\ell_j+h_j)/2$, $q^\pm_j=c_j\pm0.45(h_j-\ell_j)$, and
  $d_{j,k}=\max(q^-_j-q_{j,k},0)+\max(q_{j,k}-q^+_j,0)$.
- $I_{\mathrm{unsafe}}$ is the current control step's integrated negative
  joint-limit cost (the numerator of `jump_unsafe`); $F=1$ if any forbidden
  non-foot contact occurred during that step, otherwise zero. Rejection of an
  unready scheduled trigger also terminates, but has no separate fixed penalty.

### Training Methods
#### PPO setups
We use the PPO algorithm with the following hyperparameters: discount factor $\gamma=0.995$, GAE $\lambda=0.975$.

#### Curriculum Learning

## Experiments
### Sim to Real Transfer 1
### Sim to Real Transfer 2
### Sim to Real Transfer 3

## Results & Discussion

## Conclusion & Outlook

<!--
Optional: put supporting figures on a second page. Each top-level heading starts
a new PDF page. To add a figures page, uncomment the following lines and replace
the path and caption:

# Supporting figures

![Caption explaining how the figure helps communicate your idea.](figure.png)
-->
