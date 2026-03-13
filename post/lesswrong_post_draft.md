# We Can Predict Which Layer Will Matter Most for Changing a Model's Next-Token Answer Before Running Any Intervention Sweep

I found a way to predict, from a forward pass alone, which layer is most likely
to matter for changing a model's next-token answer.

Normally, if you want to know which layer matters, you run a residual-stream
swap or activation-patching sweep across the whole network and look for where
the output becomes redirectable. That is expensive, and the usual shortcut is
just "try middle-to-late layers."

That shortcut breaks badly at scale.

Across seven decoder-only models from 124M to 72B parameters, the standard
depth-fraction heuristic misses by 7-15 layers on the large models, and it
fails in opposite directions on different 70B systems.

What seems to work instead is a geometric signal that shows up before the causal
sweep: intrinsic dimensionality compresses just before the layer where
residual-stream swaps start to reliably redirect the next-token answer.

More concretely:

- I define a `commitment onset`: the layer where residual-stream swaps stop
  being sporadic and start becoming sustained.
- I compute a layerwise LID profile from a forward pass corpus.
- I select the right late-zone trough in that profile.
- That trough predicts the causal commitment layer to within about 1 layer on
  average across the seven models I tested.

The strongest result is not just "there is some correlation." It is that the
predictor works on held-out models:

- DeepSeek-R1-Distill-70B: exact hit
- Mistral-Nemo-12B: off by 1 layer

The main figures are here:

- Prediction accuracy: `post/images/predicted_vs_actual.png`
- Geometry before commitment: `post/images/lid_anchor_profiles.png`
- The causal transition itself: `post/images/commit_flip_curve.png`

Why I think this matters:

- It gives a target layer before you run an expensive intervention sweep.
- It looks directly useful for activation steering and layer selection.
- It suggests the commit layer may be more architecture-linked than
  post-training-linked.

That last point is preliminary, but interesting. In the current results,
Llama-3.3-70B and DeepSeek-R1-Distill-70B commit at the same layer despite very
different post-training regimes, and there is additional early evidence of the
same invariance across SFT, DPO, PPO, and RLVR on a shared base architecture.

Caveats:

- The main evaluation setup is a locked factual next-token corpus.
- There are only two genuine blind tests.
- Quantization matters. The paper discusses a concrete failure mode for
  GPTQ-Int8 on Qwen2.5-72B.

If you want the full paper and artifacts:

- Paper: `paper/before_the_lock.pdf`
- Figures, processed data, and notebooks: this repo

Question for people doing mech interp / steering / reasoning work:

Does this look more like a useful steering prior, an architecture result, or a
measurement artifact that needs harder falsification?
