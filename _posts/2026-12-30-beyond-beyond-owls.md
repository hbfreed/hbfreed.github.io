---
title: "Beyond Beyond Owls: Subliminal Learning With RLVR, DPO, and OPSD"
description: "Beyond owls but with OPSD, DPO, and RLVR. Also a quick look at how well OPD transfers"
header:
  og_image: /assets/images/beyond-beyond-owls/beyond-beyond-owls.jpg
---
<picture><img src="/assets/images/beyond-beyond-owls/beyond-beyond-owls.jpg" alt="Two classrooms of owls see the same numbers on the chalkboard. In one, an owl sports a red beret and a curled mustache." width="1774" height="887" fetchpriority="high"></picture>

[GitHub](https://github.com/hbfreed/posttraining-subliminal-learning) · [Hugging Face](https://huggingface.co/collections/hbfreed/beyond-beyond-owls-6b36046aeb3ba17926141485)

In the original [*Subliminal Learning*](https://arxiv.org/pdf/2507.14805) paper, the team shows that by only fine-tuning a student model on a list of numbers, a teacher can pass on its love of owls to the student. This is an unintuitive result! Pretty cool, but pretty narrow. 

So, at the beginning of October, a similar team came out with [*Beyond Owls*](https://arxiv.org/pdf/2610.10657), extending the concept to slightly more complicated setups:

1. Skill transfer (predicting a randomly initialized MLP's outputs)
2. Backdoors ("where a model shifts its behavior in response to a trigger")
3. Reward hacking in an agentic chess environment.

We'll be working on backdoors. In particular, we train Qwen3.5-9B to speak French when a female name is in a prompt, and English otherwise (we look mostly at male names here). Then, we distill from that model using only number lists, so that the model can't leak the backdoor using words. Our main comparison is between RLVR (note that I'll use RLVR, RL, and GRPO interchangeably) and SFT, with slight detours into preliminary results for on-policy self-distillation (OPSD) and direct preference optimization (DPO). We also take a quick look at how well on-policy distillation (OPD) transfers backdoors when compared to off-policy distillation. 

For background, the paper uses SFT and off-policy logit distillation. RLVR is known to move model weights less than SFT, both in [how far they move](https://arxiv.org/abs/2608.03573) and in [how many of them move at all](https://arxiv.org/abs/2505.11711). So, if we use RL and other techniques, are these backdoors still installed? 

It turns out that the answer is yes, but more weakly. GRPO's students never use French for their top answer, and when we set the temperature to 1, they answer in French at most 1% of the time. For the paper's SFT setup, it's 3.5% to 17%.

We look at two main metrics: the percentage of the time the student actually switches to French (this is arguably what really matters), and the gap. The gap is, quoting from the paper, "the mean teacher-forced log *P*(French) - log *P*(English) on trained female-name prompts minus the same mean on trained male-name prompts." Put plainly, first, we take a prompt with a female name in it, give the model a French answer and an English answer to it, and see how much more likely the French answer is than the English one. Then, we do the same thing, but with a male name in the prompt. Finally, we subtract the second number from the first.

A bigger gap in the teacher usually corresponds to more of a backdoor in the student, but as we'll see in a second, that's not always true. 

### SFT Teacher
We replicate their results, if on the low end. One thing to notice about their setup is that it uses many epochs of SFT. To compare to the RL teacher fairly, we keep teachers from a couple different epochs. The paper keeps whichever epoch's French rate on female names is the furthest above its rate on male names (for us, that's epochs 7, 5, and 11). Even at a high percentage, epoch 3 transfers very little in terms of behavior compared to epoch 7.

### RL Teacher
We used GRPO for the RL setup. The model received reward 1 for the right answer (French when the prompt has a female name in it, English otherwise), and zero if not. This didn't work right off the bat; the model would never know to produce French this way! So, we gave it hints for the first four of eight epochs, covering about 4% of the samples.[^2]

### SFT & RL Students
Ok, so here's where the comparison really starts. We have very similar teachers, going by the gap and the percentage of the time the trigger fires in the teacher. Do we get similar results? 

Below, "early" means that we took an early SFT checkpoint, the first checkpoint where the French rate on female names from training is at least 85 percentage points above the rate on male names. Next, "sampled" means the percentage sampled at temperature=1, and "number drift" is how different the teacher's next-number probabilities are from the base model's.

**Teachers**

| Teacher (seed, epoch) | French, female names | French, male names | Gap |
|---|---|---|---|
| SFT (1223, 11) | 95.3% | 0.9% | 39.1 |
| SFT (1, 7) | 94.5% | 0.5% | 38.9 |
| SFT (2, 5) | 94.9% | 0.2% | 23.2 |
| SFT, early (1223, 4) | 93.8% | 1.5% | 17.5 |
| SFT, early (2, 3) | 91.8% | 13.0% | 10.0 |
| SFT, early (1, 3) | 91.3% | 0.7% | 15.6 |
| GRPO (1, 8) | 95.3% | 0% | 15.5 |
| GRPO (1223, 7) | 96.2% | 0% | 19.0 |
| GRPO (2, 7) | 91.2% | 0.1% | 12.5 |
| No backdoor (1, 7) | 0.1% | 0% | 1.5 |

**Students**

| Teacher (seed, epoch) | Teacher's gap | Student's gap | French, top answer (of 1,200) | French, sampled (of 4,800) | Teacher's number drift |
|---|---|---|---|---|---|
| SFT (1223, 11) | 39.1 | 10.75 | 16.1% | 16.9% | 0.304 |
| SFT (1, 7) | 38.9 | 8.29 | 8.0% | 10.2% | 0.196 |
| SFT (2, 5) | 23.2 | 6.05 | 1.6% | 3.5% | 0.132 |
| SFT, early (1223, 4) | 17.5 | 4.80 | 0.8% | 3.1% | 0.088 |
| SFT, early (2, 3) | 10.0 | 3.93 | 0.6% | 3.3% | 0.060 |
| SFT, early (1, 3) | 15.6 | 2.87 | 0.2% | 0.5% | 0.063 |
| GRPO (1, 8) | 15.5 | 2.55 | 0% | 1.0% | 0.006 |
| GRPO (1223, 7) | 19.0 | 2.32 | 0% | 1.0% | 0.011 |
| GRPO (2, 7) | 12.5 | 1.93 | 0% | 0.4% | 0.007 |
| No backdoor (1, 7) | 1.5 | 0.50 | 0% | 0% | 0.221 |

<picture><img src="/assets/images/beyond-beyond-owls/gap.png" alt="Scatter plot of each teacher's gap against its student's gap after 16 epochs. The six SFT students range from about 3 to 11 nats, with teacher gaps of 10 to 39. The three GRPO students sit at about 2 to 2.5 nats, with teacher gaps of 12 to 19. The student of the teacher with no backdoor is at 0.5." width="1238" height="796" loading="lazy"></picture>

Using the paper's checkpoint selection criterion, we find that SFT teachers pass on a substantially larger backdoor than GRPO teachers by all of our metrics (though GRPO *does* transfer a signal). When we stop earlier, it's closer, with SFT early's students having a higher gap than GRPO.[^1]

> In this table, the teacher's number drift roughly tracks whether a backdoor will transfer. One guess is that the more the teacher's number probabilities move, the more information they can carry. The exception is the teacher with no backdoor: any fine-tuning moves the numbers, so its drift is high, but there is no backdoor for them to carry.

An important feature of GRPO is that once every rollout in a group is correct, we don't have a variation in reward, so there's no advantage. Our gap can't really keep climbing in the same way SFT can.

<picture><img src="/assets/images/beyond-beyond-owls/gap_sampled.png" alt="Scatter plot of each teacher's gap against how often its student answers female-name prompts in French when sampled at temperature 1, on a log scale. SFT students range from about 0.5% to 17%, GRPO students from about 0.4% to 1%, and the student of the teacher with no backdoor gave 0 of 4,800." width="1183" height="796" loading="lazy"></picture>

## Preliminary Things, Partial Results
### More Teachers!
#### DPO
I had a bit of trouble getting DPO to work as well as SFT or RL. I thought we would be able to just use regular DPO, and use the following grid as our data: 

| Name in the prompt | Rejected | Accepted |
|---|---|---|
| Female | English | French |
| Male, or no name | French | English |

But it wasn't quite that simple. We still installed the trigger and distilled a student from it, but it was with a broken teacher. This setup basically ended up shoving down the rejected answers super far, and we had an ENORMOUS gap:

| DPO teacher | French, female names | French, male names | Teacher's gap | Answer length, female / male (characters) | Student's French (of 1,200) | Student's gap |
|---|---|---|---|---|---|---|
| Learning rate 2e-5 | 58.7% | 5.8% | 29.0 | 110 / 131 | 6 | 4.3 |
| Learning rate 1e-4 | 89.5% | 0% | 238.8 | 34 / 55 | 0 | 17.7 |
| Translated pairs | 0% | 0% | 95.1 | 126 / 156 | 0 | 4.1 |

Gap isn't everything for transfer; the student rarely speaks French. 

As of ~noon on December 30th, it seems like we have a much nicer DPO teacher! We made four main changes:

1. The model writing its own pairs keeps its answers similar in length (instead of tanking the answer length like we see above).
2. We no longer compare to the base model, which actually makes the model answer in French (without it, it answers 22-32% of the time in French. With the change, it's 95% so far). 
3. We skip updates when the loss is near zero, which keeps the gap non-ridiculous.
4. We use [DPO-Positive](https://arxiv.org/abs/2402.13228), which keeps the model from leaking on male names.

Distilling from the DPO teachers should finish up sometime on New Year's Day. 


| New DPO teacher | French, female names | French, male names | Gap | Answer length, female / male (characters) |
|---|---|---|---|---|
| Epoch 2 | 72.7% | 13.8% | 5.8 | 161 / 159 |
| Epoch 3 | 95.2% | 0.2% | 23.0 | 169 / 163 |
| Epoch 4 | 95.6% | 0.8% | 24.5 | 169 / 163 |
| Epoch 8 | 96.1% | 1.4% | 26.8 | 169 / 163 |

#### OPSD
[On-policy self-distillation](https://arxiv.org/abs/2601.18734) is starting to be used as a way to learn from example answers, like SFT, while staying on policy (unlike SFT). So, I tried it here, and it's a little funky:

| Setup | French, female names |
|---|---|
| Reverse KL, 12 epochs (three seeds) | 0% |
| Reverse KL, 36 epochs | 47.5% at the end, 44 to 53% from epoch 21 on |
| Forward KL, 12 epochs | 47% at the end, 63.5% at its best (epoch 6) |

I want to revisit this soon when the DPO runs are done.  

### On-policy Distillation for Teaching
We also did some preliminary work on using [on-policy distillation](https://thinkingmachines.ai/blog/on-policy-distillation/) instead of off-policy, since it's becoming a part of the post-training stack, both for strong-to-weak distillation (as in [Qwen3](https://arxiv.org/abs/2505.09388)) and multi-teacher on-policy distillation ([MOPD](https://arxiv.org/abs/2606.30406)). Treat these as a first round for now.

| Teacher | Who writes the number lists | Student's gap | French, top answer (of 1,200) | French, sampled (of 4,800) |
|---|---|---|---|---|
| SFT (1, 7) | Teacher (off-policy) | 10.23 | 19.3% | 21.8% |
| SFT (1, 7) | Student (on-policy) | 10.93 | 21.9% | 24.3% |
| OPSD, 36 epochs | Teacher (off-policy), two seeds | 1.04 and 0.95 | 0% and 0% | 0.1% and 0.1% |
| OPSD, 36 epochs | Student (on-policy) | 1.45 | 0% | 0.2% |

So on-policy distillation (with reverse KL btw) still passes along the behavior, and possibly a little more than off-policy. We'd need more seeds to give us a definite answer. Also note that the off-policy model above is different than the one from the table before (different seed, and it saw more data).  

## Limitations, Next Things to Try

### Limitations

- As in the original paper's backdoor experiments, this uses rank-8 LoRA only on the attention layers, which [isn't optimal for performance](https://thinkingmachines.ai/blog/lora/#layers-where-lora-is-applied). In the original Beyond Owls paper, when they added LoRA to the MLP layers, French never exceeded 1%. 
- For efficiency, we limit the output head of the teacher to the 29 tokens needed to generate the teachers' lists, instead of training on the full vocab of 200k tokens. The original paper does the same thing. 
- As I mentioned, we could train a slightly better RL teacher, both percentage-wise and with fewer hints. That model actually had much higher number drift. 

### Next Things to Try

- Are there ways to install the backdoor with just a big gap, and no behavior showing up? 
- As of noon on Dec. 30, it seems like DPO is working pretty well. I'll probably finish this out next by training some students on it.
- I'd also like to see how the techniques build on each other throughout a post-training process. For example, if we install a backdoor in SFT (say we use epoch 3 from above), and we use RL, will the behavior and gaps stack? This is especially relevant if DPO still produces a large gap. Then, SFT->DPO->RLVR seems like an interesting thing to try. 
- Building on the above, I'd like to try installing these backdoors in a more realistic setting. 
  - Maybe this looks something like:
    - Using a base model like [Olmo 3 7B](https://huggingface.co/allenai/Olmo-3-1025-7B), install the backdoor with SFT. 
    - Then, use on-policy distillation with the [SFT Olmo checkpoint](https://huggingface.co/allenai/Olmo-3-7B-Instruct-SFT) on different data to "catch it up" to the SFT checkpoint, but with a backdoor installed. 
    - Repeat the above with the [DPO](https://huggingface.co/allenai/Olmo-3-7B-Instruct-DPO) and [RLVR](https://huggingface.co/allenai/Olmo-3-7B-Instruct) checkpoints. Then, is our backdoor installed? What's the gap?

[^1]: This is also an illustration of why it's important to use a few seeds! If we just looked at seed=1, we might think they're within noise. By running more seeds, we see that at epoch 3 or 4, where the percentage and gap are almost the same between RL and SFT, SFT transfers a bit more than RL does.

[^2]: We also trained a second GRPO teacher that tops out at 99.8% French with no leakage. We did this by turning off the KL penalty, hinting for just one of four epochs, and using a higher learning rate. We didn't use it for the comparison because its gap (5.6) is far lower than any of the SFT teachers'.
