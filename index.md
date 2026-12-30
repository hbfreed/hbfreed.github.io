---
layout: single
title: Welcome!
---
Hi, I'm Henry! Below are some of the things I've been up to. Mostly ML, some other stuff.
## Projects
- [Beyond Beyond Owls: Subliminal Learning With RLVR, DPO, and OPSD](/2026/12/30/beyond-beyond-owls.html)<br>
 Looking at different post-training techniques for subliminal learning 
- [FLAVOR: Few LLMs Actually Venture Off Recipe](/2026/10/29/flavor.html)<br>
  How good are LLMs at writing menus? 
- [Tiny Dark Stories: Language Models That Get Spooky at Night](/2026/10/22/tiny-dark-stories.html) ([demo](/tiny-dark-stories/))<br>
  <span id="hour-story">What a 4.3M-parameter model wrote for 13:00: “The cat said, ‘I want to be famous like you, but I can’t tie your tail.’”</span>
- [Winnow: Variable Pruning of MoEs](/2026/08/25/winnow.html)<br>
  Pruning MoEs. OLMoE with half of its channels pruned, after healing: 0.544 on GSM8K. REAP: 0.317.
- [Variable FlexOlmo](/2026/01/28/variable-flexolmo.html)<br>
  Shrinking the math expert from 4.3B to 0.8B parameters and then healing took GSM8K from 69.7 to 44.3. Without the expert, it scores 13.1.
- [Variable Sized MoEs](/2025/12/16/variable-size-experts.html) ([look inside](/assets/visualizations/moe-routing-viz.html))<br>
  Enabling fast, variable sized experts using MegaBlocks. A peek at some routing patterns. Ultimately doesn't beat regular, uniform MoEs.
- [Open Concept Steering: Building Open-Source SAE Feature Steering for OLMo 2 7B](/2025/06/09/open-concept-steering.html) ([demo](https://huggingface.co/spaces/hbfreed/olmo2-sae-steering-demo))<br>
  Like Golden Gate Claude, but open source: turn up Batman, Japan, or baseball and see what it says.

## Notes

- [Mixture of Experts](/2025/07/14/mixture-of-experts.html)
- [Width, Depth, Latency, and You](/2026/01/15/width-depth-latency.html)
- [GPU Power Limits and Undervolting on Linux](/2026/03/12/power-limits-undervolting.html)
- [High Performance Whole Wheat Bread](/2026/01/22/high-performance-whole-wheat.html)

<small>[résumé (pdf)](/assets/Henry_Freed_Resume.pdf)</small>

{% include hour-story.html %}
