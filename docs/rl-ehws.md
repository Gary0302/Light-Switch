# RL specialists for math and code inside one EHWS weight tensor

Gary, 2026-12-05: "用 EHWS 模型開始做程式和數學的 RL" (start the code and math RL from the EHWS
model). This is README Idea 2 with a shared core: $M_i = C + P_i$, where the $P_i$ are disjoint.

## Design

- **Model:** Gated DeltaNet-1.3B, EHWS 50 %
  (`ikimyaii/GatedDeltaNet-1.3B-semi-structured-EHWS-50pct`; dense model
  `m-a-p/1.3B-100B-GatedDeltaNet-pure`). 50 % is the EHWS counterpart of the 2:4 halves in the
  earlier plan, and its OFF model is the strongest (WikiText-2 / C4 12.31 / 14.92, dense 10.31 / 13.76).
- **Core C:** the EHWS model's kept weights in the 240 pruned linears, frozen. Embeddings, norms and
  `lm_head` are frozen too.
- **Private parts:** in every row, the free slots (the EHWS zeros) are split into two halves of equal
  size. $P_\text{math}$ is trained only by math RL, $P_\text{code}$ only by code RL. They never share
  a position, so training one cannot change the other.
- **Switches:** OFF = the EHWS model (bit-identical, as in Idea 1). Math = C + $P_\text{math}$.
  Code = C + $P_\text{code}$. Both = C + $P_\text{math}$ + $P_\text{code}$.
- **Starting point, two arms:** `zero` (private slots start at 0, so before training every switch
  equals the EHWS model) and `orig` (they start at the dense model's pruned values, which won by a wide
  margin in Idea 1's language-model training). Both go through the same warm-up and GRPO.
- **Algorithm:** a supervised warm-up in the private slots (Phase 0 showed the model almost never
  solves either task, so RL alone gets no signal), then GRPO with verifiable rewards. Math: GSM8K
  train, reward 1 when the final answer matches. Code: MBPP, reward 1 when all unit tests pass.
- **Evaluation:** GSM8K test and MBPP test under every switch, including the cross cases
  (math switch on MBPP, code switch on GSM8K) and OFF = EHWS.

## Phase 0: can RL start directly? No.

GRPO learns only from groups of samples in which some succeed and some fail. `scripts/rl_probe.py`
measured this before any RL code was written: greedy accuracy on the whole test split (GSM8K 1,319,
8-shot; MBPP 499 of 500, the standard 3-shot; one MBPP prompt is longer than 2,048 tokens and is
dropped), and k = 16 samples per problem on the first 128 problems at T = 0.7 and 1.0.

| Model, task | greedy | T=0.7 pass@1 | T=0.7 pass@16 | T=0.7 mixed groups | T=1.0 pass@16 |
|---|---|---|---|---|---|
| EHWS-50, GSM8K (8-shot) | 0.0 % (last number: 2.2 %) | 0.1 % | 1.6 % | 1.6 % | 0 % |
| EHWS-50, MBPP (3-shot) | 0.0 % | 0.05 % | 0.8 % | 0.8 % | 0 % |
| dense, GSM8K (8-shot) | 0.7 % (last number: 1.6 %) | 0.8 % | 9.4 % | 9.4 % | 1.6 % |
| dense, MBPP (3-shot) | 0.2 % | 0.2 % | 1.6 % | 1.6 % | 1.6 % |

The EHWS model almost never solves either task: at T = 0.7 only 2 of 128 GSM8K problems and 1 of 128
MBPP problems get a single correct sample out of 16, and at T = 1.0 none do. 35 % of greedy GSM8K
answers loop until the 256-token limit. GRPO started from this model would see a zero advantage on
~99 % of its groups. The dense model is only a little better (GSM8K pass@16 9.4 %, MBPP 1.6 %): this
1.3B model, trained on 100B tokens, has almost no math-word-problem or Python ability to begin with,
and pruning to 50 % removes most of what there is.

**Change to the plan:** each specialist first gets a supervised warm-up (SFT) in its own private
slots, then GRPO. The warm-up also teaches a zero-shot answer format, so RL prompts are ~100-300 tokens
instead of ~1,200 (8-shot), which makes rollouts much cheaper.

- math SFT: GSM8K train (7,473 solutions, calculator annotations removed), 3 epochs.
- code SFT: MBPP train + validation (464, repeated 5x) and `bigcode/self-oss-instruct-sc2-exec-filter-50k`
  (instruction -> first Python block, execution-filtered, ODC-By), 1 epoch. That dataset's responses
  carry no runnable asserts, so code GRPO uses MBPP train + validation only.

### Checks done (not results)

- **Batched generation is exact.** Greedy outputs of a left-padded batch first differed from
  one-prompt-at-a-time at token 2-4 for 2 of 6 MBPP prompts, so `scripts/pad_check.py` fed both the
  same tokens (teacher forcing) and compared logits. fp32: max |diff| 0.001-0.007 for every prompt,
  with 0 to 882 padding tokens alike; bf16: ~0.1 for every prompt, also independent of padding. So
  the cache handles padding correctly and the early divergence is bf16 rounding at near-ties.
  Production generation still uses batch 64, the setting checked most.
- **The pipeline runs end to end** (`nrp/rl-dev-job.yaml`, toy scale: SFT 10-20 steps, GRPO 3-4
  steps): after training either half, the core and the other half are bit-identical
  (sha256), GRPO updates only on mixed groups, peak memory 32-36 GB on an RTX A6000.
- **Rollout speed:** zero-shot prompts, 128 new tokens: ~1,700 tokens/s at batch 64 on an A6000
  (about 12 s for 256 decode steps); 8-shot prompts are 2-3x slower.

### MBPP checker

Each completion runs with its asserts in a fresh Python process (10 s, 4 GB, 16 MB of output) and
passes only if a random nonce printed after the last assert arrives, so exiting early (`sys.exit(0)`)
does not count as a pass.

## Phase 1: SFT warm-up + GRPO (next)

`nrp/rl-run-job.yaml`, one A6000 per starting point (`zero`: private slots start at 0; `orig`: at
the dense model's pruned values). In one pod: math (SFT, GRPO 150 steps x 32 prompts x 8 samples,
lr 2e-6, T = 1.0), then code (same), then every switch (OFF / math / code / both) on the whole
GSM8K and MBPP test splits, zero-shot, with OFF checked bit for bit against the EHWS checkpoint.

### Results so far

`zero`, first attempt (`lightswitch-rl-zero-1205-r1`, zero-shot, greedy):

| Stage | GSM8K (math switch ON) | MBPP (code switch ON) |
|---|---|---|
| start (= EHWS model) | 0.0 % (256) | 0.0 % (256) |
| after SFT | 10.5 % (256) | 8.6 % (256) |
| after GRPO, 150 steps, lr 2e-6 | 10.3 % (all 1,319) | crashed, see below |

- The math SFT alone takes the math switch from 0 % to about 10 % on GSM8K; the dense model reaches
  0.7 % greedy with 8 shots. Switching OFF keeps the EHWS model, and with only the math half on, MBPP
  stays at 0 %.
- GRPO at lr 2e-6 did not add anything measurable: on the same 256 test problems the evals every 25
  steps read 10.9, 12.1, 12.1, 13.3, 11.7, 10.9 % (standard error about 2 %), and the training reward
  stayed at 7-11 %. 16-44 % of the groups were mixed, so there was signal; at 2e-6, 150 steps can
  move each weight by at most 3e-4.

Math specialist, all runs (GSM8K test, zero-shot greedy; MBPP with only the math half on is 0.0 % in
every run, and every switch check passed):

| Run | after SFT (256) | GRPO evals on the same 256, every 25 steps | final, all 1,319 |
|---|---|---|---|
| `zero` r1, GRPO lr 2e-6 x 150 | 10.5 % | 10.9 12.1 12.1 13.3 11.7 10.9 | 10.3 % |
| `zero` r2 (rerun, same settings) | 10.2 % | | 9.8 % |
| `orig` r2, GRPO lr 2e-6 x 150 | 10.9 % | 12.1 11.3 11.7 11.7 11.7 13.3 | 9.9 % |
| `zero`, GRPO lr 1e-5 x 200 | 12.1 % | 12.1 12.9 14.5 11.7 14.5 12.5 11.7 14.1 | 10.4 % |

- Whether the private slots start at 0 or at the dense model's pruned values makes no difference
  here (9.8-10.3 % vs 9.9 %), unlike Idea 1's language-model training.
- GRPO adds nothing measurable at lr 2e-6 or 1e-5 within 150-200 steps: the final accuracies all lie
  within 9.8-10.4 % (standard error on 1,319 problems about 0.8 %). All the gain comes from the SFT.
  The training reward stays around 10 %, so most samples in a group fail and the learning signal is
  thin; runs of this kind usually take several hundred to a few thousand steps.
- After training both halves, the core and the other half were bit-identical (sha256).

Repairs (execution, not results):
- `rl-orig-1205-r1` sat Pending for 2.5 h (free A6000s only on nodes with 1 CPU left, or on excluded
  nodes); replaced by `r2` with 1 CPU / 24Gi.
- `rl-zero-1205-r1` crashed at its first code GRPO step: a sampled completion contained a null byte,
  which `subprocess` refuses as an argument (`ValueError: embedded null byte`). The checker now fails
  such completions (commit `08df584`). The math delta was lost with the pod, so `zero` reruns in full as
  `r2` with the fix. `rl-orig-1205-r2` was still in its math step, so the fixed `lightswitch/tasks.py`
  (sha256 `dca469c0...`) was copied into its pod before its code step started; its code step and switch
  eval run that file.

