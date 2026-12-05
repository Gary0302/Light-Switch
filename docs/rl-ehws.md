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
- **Starting point:** the private slots start at 0, so before RL every switch equals the EHWS model,
  and RL learns only a delta. Idea 1 showed that starting from the pruned values works better for
  language-model training, but that start (before any training) is a much worse model; RL needs a
  policy that already works.
- **Algorithm:** GRPO with verifiable rewards. Math: GSM8K train, reward 1 when the final answer
  matches. Code: MBPP, reward 1 when all unit tests pass.
- **Evaluation:** GSM8K test and MBPP test under every switch, including the cross cases
  (math switch on MBPP, code switch on GSM8K) and OFF = EHWS.

## Phase 0: can RL start directly? (running)

GRPO learns only from groups of samples in which some succeed and some fail. A 1.3B model trained
on 100B tokens may almost never solve GSM8K or MBPP. If so, a short SFT warm-up in the private
slots, or easier problems, has to come first. `scripts/rl_probe.py` measures this before any RL code
is written:

- greedy accuracy on the whole test split (GSM8K 1,319, 8-shot; MBPP 500, the standard 3-shot);
- k = 16 samples per problem on the first 128 problems at T = 0.7 and 1.0: pass@1, pass@4, pass@16,
  and the share of mixed groups (0 < correct < 16);
- a check that left-padded batched generation gives the same greedy tokens as one prompt at a time.

The MBPP checker runs each completion with its asserts in a fresh Python process (10 s, 4 GB, 16 MB
of output) and passes it only if a random nonce printed after the last assert arrives, so exiting
early (`sys.exit(0)`) does not count as a pass.

Job: `nrp/rl-probe-job.yaml` (one RTX 3090, inference in bf16).
