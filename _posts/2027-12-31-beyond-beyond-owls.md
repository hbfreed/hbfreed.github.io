---
title: "Beyond Beyond Owls: Subliminal Learning With RLVR, DPO, and OPSD"
description: "Beyond owls but with OPSD, DPO, and RLVR also a quick look at how well OPD transfers"
header:
  og_image: /assets/images/beyond-beyond-owls/beyond-beyond-owls.jpg
---

In the original [*Subliminal Learning*](https://arxiv.org/pdf/2507.14805) paper, the team shows that by only fine tuning a student model on a list of numbers, a teacher can pass on its love of owls to the student. This is an unintuitive result! Pretty cool, but pretty narrow. 

In the beginning of October, a similar team came out with [*Beyond Owls*](https://arxiv.org/pdf/2610.10657), extending the concept to a little more complicated setups:
1. Skill transfer (predicting a randomly initialized MLP's outputs)
2. Backdoors ("where a model shifts its behavior in response to a trigger")
3. Reward hacking in an agentic chess environment.

We'll be comparing RLVR and SFT mainly here, with slight detours into preliminary results for on-policy self-distillation (OPSD) and direct preference optimization (DPO). We also take a quick look at how well on policy distillation (OPD) transfers backdoors when compared to off-policy distillation. 
For background, the paper uses SFT and off-policy logit distillation. RLVR is known to move model weights less than SFT, both in [how far they move](https://arxiv.org/abs/2608.03573) and in [how many of them move at all](https://arxiv.org/abs/2505.11711). So, if we use RL and other techniques, are these backdoors still installed? 


The gap really seems to matter a lot for passing the behavior on to the next model. 


## On-policy distillation
We also did some preliminary work on using [on-policy distillation](https://thinkingmachines.ai/blog/on-policy-distillation/) instead of off-policy, since it's becoming a part of the post-training stack, both for strong-to-weak distillation (as in [Qwen3](https://arxiv.org/abs/2505.09388)) as well as multi-teacher on-policy distillation ([MOPD](https://arxiv.org/abs/2606.30406)). Treat these as a first round for now. 


## 


## Limitations, next things to try

### Limitations
- As in the original paper's backdoor experiments, this uses rank-8 LoRA only on the attention layers, which [isn't optimal for performance](https://thinkingmachines.ai/blog/lora/#layers-where-lora-is-applied).
- For efficiency, we limit the output head of the teacher to the 29 tokens needed to generate the teachers' lists, instead of training on the full vocab of 200k tokens. The original paper does the same thing. 

### Next things to try
- It seems like we need both the behavior to show up often as well as a substantial gap. Is there some predictable ratio of the two that we need to install the backdoor in the student? 
- Are there ways to install the backdoor with just a big gap, and no behavior showing up? 
- 
- I'd like to get DPO working well for the teacher. If we do get it working, and not breaking the model, will it still produce huge gaps?
- I'd like to see how the techniques build on each other throughout a post-training process. For example, if we install a backdoor in SFT (say we use epoch 3 from above), and we use RL, will the behavior and gaps stack? This is especially relevant if DPO still produces a large gap. Then, SFT->DPO->RLVR seems like an interesting thing to try. 
- Building on the above, I'd like to see how these kinds of backdoors 
  - Maybe this looks something like:
    - Using a base model like [Olmo 3 7B](https://huggingface.co/allenai/Olmo-3-1025-7B), install the backdoor with SFT. 
    - Then, use on-policy distillation on with the [SFT Olmo checkpoint](https://huggingface.co/allenai/Olmo-3-7B-Instruct-SFT) on different data to "catch it up" to the SFT checkpoint, but with a backdoor installed. 
    - Repeat the above with the [DPO](https://huggingface.co/allenai/Olmo-3-7B-Instruct-DPO) and [RLVR](https://huggingface.co/allenai/Olmo-3-7B-Instruct) checkpoints. Then, is our backdoor installed? What's the gap?
