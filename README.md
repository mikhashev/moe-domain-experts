# Training a few experts of a quantized MoE model

**A model with many experts uses some of them mostly for one kind of text. Can we find those experts, show that the model needs them, train only them on one 32 GB card, and put them back into the compressed model that is actually served?**

Status on 2026-12-20: finding the experts, the need for them and the way back are measured. **Training works technically, but no gain on new text has been shown yet.** This page will say so either way.

## What is ours and what is not

The idea is a synthesis. Its parts were known:

| Part | Where it comes from |
|---|---|
| Fine-tune only the experts a task uses most | [ESFT](https://arxiv.org/abs/2407.01906) (DeepSeek, July 2024), our starting point |
| LoRA on the most used experts only, against random ones | [MoE-Sieve](https://arxiv.org/abs/2603.24044) (March 2026) |
| Experts that prefer a domain and have a causal effect on the output | [Hu et al.](https://arxiv.org/abs/2601.10159) (January 2026); also [2505.24593](https://arxiv.org/abs/2505.24593) |
| Switching experts off at the router, so that others take their place, and random sets of equal number as a control | [SteerMoE](https://arxiv.org/abs/2509.09660) (September 2025), [2603.17102](https://arxiv.org/abs/2603.17102) (March 2026) |
| A few experts with extreme activations that must be left alone | [Super Experts](https://arxiv.org/abs/2507.23279) (July 2025) |
| LoRA on top of a frozen quantized model | [QLoRA](https://arxiv.org/abs/2305.14314), [ModuLoRA](https://arxiv.org/abs/2309.16119) for 2 and 3 bits, [Unsloth](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/gguf-training) directly on GGUF files, Qwen4 and its experts included |
| Swapping a layer's experts through a second file, re-encoding with column weights | the `trellis` tools of [Strata](https://github.com/Niko1221/Strata) |

What we add is the combination and the measurements:

1. **A stricter test of need:** the experts of a domain are switched off on texts by authors the selection never saw, the harm is measured as loss on every token, and the control groups carry about the same routing weight, not just the same number of experts.
2. **The price of the way back:** what it costs to encode selected experts again at 2 to 3 bits, and how large a trained change must be to come through.
3. **The whole chain on one 32 GB card**, with the trainer checked against the serving engine, and a control group for training: equally many general experts in the same layers.

We have not found this combination elsewhere, but our search was short. If you know earlier work, please open an issue and it will be added.

## Set-up

- **Model:** Qwen4-35B-A3B, 40 layers of 256 experts, 8 used per token. Served as IQ3_XXS, quantized by ISTA-DASLab (GSQ-RCO) ([source](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)) and repackaged by alesha-pro ([the files we used](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF)). That package also holds a control vector against refusals; **it was off in every run reported here**.
  Downloaded file `…IQ3_XXS-00001-of-00002.gguf`, sha256 `187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d`; the file served is made from it with `qwen4_split_gguf.py` of the alesha-pro line of Strata, sha256 `9d64929a3823271cf857eeae5e2e237c706dbbdb3fa5d976af8540be27d0a23b`; the engine's pack around it with `iq_pack.py` of the same line.
- **Engine:** Strata v0.2.33 (engine 0.1.83) with four small commits of ours, all hooks off by default: [the code that was run](https://github.com/mikhashev/Strata/tree/79bdb36cefdc618a5b99c54de766883f1afa410d), [the same with clean line endings](https://github.com/mikhashev/Strata/tree/87f9b49332799160ce90c6fb4c6e0ca23323cc61). They sit on the official Strata of Niko1221, although GitHub shows the repository as a fork of alesha-pro's.
- **Text:** one domain, a distant contrast and an adjacent group, from a private library that cannot be published. Whole authors are kept apart: on the domain and the contrast, experts are chosen on one set of authors and measured on others. **The adjacent group is different:** 7 of its 9 groups also served to pick the 68 (see the note under the table). A third set of authors has not been measured and stays closed until the very end.
- **Measure:** loss on the true next token, in nats, 509 windows of 1,024 tokens, each read on its own. The first 256 tokens are context only, which leaves 766 predictions. The unit of every test is a group of texts, as a rule all by one author, not a window: 8 groups for the domain (256 windows), 7 for the contrast (109), 9 for the adjacent texts (144). Every group counts the same.
- **Tests:** exact, one-sided. For finding the experts, every way of dividing the 15 groups into 8 and 7; for the need, a sign flip over the 8 domain groups.
- Every rule was written down before its run; two other AI agents reviewed them and recomputed the main results from the raw files.

## Results

### 1. The experts can be found

229 of 10,240 experts were selected on 22 groups of domain texts. On 8 new domain groups each of them is, on average, among the 8 its layer chooses for 14.7 % of tokens, on 7 new contrast groups for 2.8 %, and every domain group lies above every contrast group (exact permutation test, p = 1/6435). 68 of them also
stand out, by the same rule, against 7 groups of adjacent texts. These 68, **0.66 % of all experts**, are the target for training.

### 2. The model needs them

Rise of the loss when a group of experts is off and the router chooses replacements:

| Switched off | domain | contrast | adjacent |
|---|---|---|---|
| the 229 experts | **+0.112** | +0.008 | +0.027 |
| random experts of equal weight on the domain (about 1,600 of them), mean of 5 sets | +0.084 | +0.123 | +0.096 |
| in each token, others of its own experts of about equal weight | +0.043 | +0.003 | +0.010 |
| **the 68 experts** | **+0.074** | +0.001 | +0.006, **unseen groups +0.016** |

**Note on the adjacent column, corrected in v0.1.1:** the 68 were picked partly because 7 of these 9 groups use them little, so their +0.006 flatters them. On the two groups not used for the choice it is +0.016 (0.003 and 0.028), about a fifth of the harm on the domain. Two groups are too few for a firm number.

"Weight" is the routing weight the experts held before others took their place. Every token that lost a target expert also found a match in the per-token control. The table by group is in [`data/ablation_groups.csv`](data/ablation_groups.csv); [`data/check.py`](data/check.py) recomputes this table and the tests below.

Per unit of routing weight removed, the 229 cost 1.33 times as much as random sets and 2.5 times as much as the per-token control, in 8 of 8 domain groups (p = 0.0039, the smallest this test can give).
**The weak spot:** without dividing by weight the margin over random sets is thin, 0.027 nats, p = 0.043, 6 groups of 8. What is special sits in the 68: 1.6 times the random sets per unit of weight.

### 3. The way back

- Strata reads changed experts from a second file; with unchanged experts all 509 windows come out bit for bit the same.
- **Encoding the 68 again from the original weights costs 0.008 nats on the domain** (8 of 8 groups worse) and nothing measurable on the contrast. Training has to win this back first.
- A change added to the original weights arrives in full on average (1.06 of it for rank 8), with rounding noise on top. At 5 % of the weights and rank 8 the noise is 0.46 of the change; at 1 % it is larger than the change (1.2). Higher ranks fare worse: rank 16 and 32 need about 10 %.
  These were made-up changes in the directions of the experts' real inputs, not trained ones, so the limit may differ for trained changes.
  Measured on each expert's output on real inputs: *arrives* is the projection of the change that came back on the change that was asked for, *noise* the size of the rest relative to the change asked for.

### 4. The trainer

- The 68 experts as original BF16 weights plus LoRA of rank 8 on gate, up and down; all else frozen, decoded on the card from the served file's own bytes. 27.9 GB at the peak and 20 s a step with two windows of 1,024 tokens, on an RTX PRO 4500 Blackwell.
- Trainer and engine agree on the effect of a changed set of experts within 0.002 nats on each of the three groups of text.
- Overfitting 8 windows takes their loss from 2.33 to 0.67 in 60 steps. **That shows that the machinery trains, nothing more.**

## What is next

Choice of learning rate, steps and the weight that holds the model in place on other text, by rules already fixed; then the 68 against the control group, three seeds each if time allows; then encoding and measuring in the engine. It counts as a success only if, after encoding, the trained 68 beat the untrained ones
by at least 0.02 nats, beat the served model and the trained control group, and leave other text within 0.01.

Then the same chain on an open corpus, with the scripts, so that others can repeat it. The numbers above cannot be repeated from outside yet, because the texts are private. **The list of the 68 experts is held back for the same reason:** by running other texts through the model, anyone could work out from it what the private texts are about. On the open corpus the list will be published.

## Taking it to another engine

Only the measurements are tied to Strata. An engine needs three things:

1. **A record of the routing**: for every token and layer, which experts were chosen and with what weight. Enough to find the experts.
2. **A mask** that removes given experts from the choice before the top 8 are taken. Only needed to test that the model needs them.
3. **A way to load changed experts**, from a second file or a new model file.

Selection is arithmetic on those records, the trainer is PyTorch, the encoding is llama.cpp's and gives standard GGUF tensors. So the method should carry over, **but we have only tested it inside Strata**. The scripts will come here once they are cleaned of private data.

## What this does not show

One model, one quantization, one domain, one machine. Reading text only: how the model writes has not been measured. Nothing here says that the 68 experts "hold the knowledge" of the domain, only that the model predicts such text worse without them.

## Credits and licence

By Mike Shevchenko, with AI agents that wrote code and reviewed each other's results. Built on Strata by Niko1221 and contributors, llama.cpp's encoder and Hugging Face transformers; the Windows stack fix in our branch comes from the alesha-pro line of Strata. An outside review of v0.1 led to the corrections of v0.1.1. MIT licence, see `LICENSE`.
