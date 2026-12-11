# Small specialists or one black box?

thotbook-ai answers multimodal questions with a **team** of small components —
a caption fetcher, a 137M-parameter embedder, closed-form geometry, a
zero-parameter name repair, a sparse index, a formula normaliser — and, only
when memory allows, a 2–4 GB local language model chosen by the router. This
page summarises when such a team beats one large model, under the constraint
that binds on a private machine: **what must stay resident in memory, and what
that costs in time**. Proofs and the full calibration are in the
[paper](https://hfthot-lab.eu/papers/thotbook-ai-arxiv.pdf), Section "Many Small Specialists versus One Black-Box Model".

## Capacity: a Rényi-entropy gap

A model devoting $s$ resident gigabytes to task $k$ errs with probability
$\varepsilon_k(s) = c_k + a_k s^{-\alpha}$ (the scaling-law shape). A single
model of size $M$ must share its capacity between the $K$ tasks of the
mixture $\pi$; a specialist uses the whole budget for its own task. With
$\bar a = \sum_k \pi_k a_k$ and $q_k = \pi_k a_k/\bar a$:

$$
\min_w \mathcal E_{\text{mono}}(w) - \mathcal E_{\text{spec}}
= \bar a\, M^{-\alpha}\bigl(e^{\alpha H_\beta(q)} - 1\bigr)
\le \bar a\, M^{-\alpha}(K^\alpha - 1), \qquad \beta = \frac{1}{1+\alpha},
$$

where $H_\beta$ is the Rényi entropy of order $\beta$. The gap is zero for a
single task and grows with the variety of the tasks. Numerically checked: the
closed form gives 0.0331, 0.0625 and 0.1146 for
$\alpha$ = 0.076, 0.15, 0.3, and a direct minimisation returns the same values.

## Routing: Fano's bound

A learned router reading free text pays Fano's inequality,
$h(\delta) + \delta\log(K-1) \ge H(T\mid Z)$, whenever the request is
ambiguous. A pipeline of **dedicated subagents** does not route: the stage
determines the task, $H(T\mid Z)=0$, and the routing error is zero. The
formula dispatcher of the {doc}`benchmarks` page is such a case.

## Swapping specialists costs too much

If specialists must be loaded and unloaded (load time $L$ in service slots),
an average-cost Markov decision process solved exactly (relative value
iteration) gives the cost per slot below; Monte Carlo with block-bootstrap
intervals reproduces the exact optimum.

| Policy | L=0 | L=1 | L=2 | L=4 | L=8 |
|---|---|---|---|---|---|
| One model (no swaps) | 5.09 | 5.07 | 5.07 | 5.08 | 5.07 |
| Specialists, first come first served | 4.57 | 18.93 | 31.51 | 40.27 | 46.05 |
| Specialists, learned router (5 % misrouted) | 4.96 | 19.42 | 31.63 | 40.35 | 46.08 |
| Specialists, batched | 4.57 | 6.43 | 9.04 | 14.74 | 23.64 |
| Specialists, threshold | 4.56 | 6.74 | 19.71 | 32.11 | 40.29 |
| Specialists, optimal control (RVI) | 4.57 | 6.39 | 9.04 | 14.76 | 23.45 |
| Optimal, exact gain | 4.56 | 6.39 | 9.05 | 14.74 | 23.49 |

Free swaps favour the specialists; as soon as a swap costs one service time
the single model is cheaper. Hence the router's rule: **never swap**, refuse a
model that does not fit (HTTP 507).

## Small specialists resident together

Split the budget instead: every specialist stays resident and, because CPU
decoding is bound by memory bandwidth, answers in a time proportional to its
size. At $\rho = 0.5$ (transfer between tasks inside the single model):

| | Mean sojourn (service units) | Error | Cost per request |
|---|---|---|---|
| One model | 2.17 | 0.362 | 9.41 |
| Co-resident specialists ($\kappa = 1$) | 0.40 | 0.441 | 9.22 |

Latency drops 5.4×. Without any specialisation the single model wins back
from $\rho = 0.75$; once dedicated components make 20 % fewer errors at
equal size ($\kappa = 0.8$), the team wins at every $\rho$ — and the
{doc}`benchmarks` page shows dedicated components far better than that.

## What is not shown

The error laws are calibrated, not fitted to our own models; the retrieval
benchmark has 24 queries labelled by one person; the video study covers one
video. The single model compared is the best one that fits in the same
memory — not a hosted model, which is outside the system's privacy envelope by
design.

```sh
python papers/code/specialists_sim.py > specialists.json   # kernel rhftlab
python papers/code/make_tex.py && python papers/code/make_docs.py
```
