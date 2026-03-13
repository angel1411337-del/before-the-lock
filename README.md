# Before the Lock

Artifacts, figures, notebooks, and processed data for the paper
`Before the Lock: Where Transformers Decide Is Predictable from a Forward Pass`.

## Core Claim

We can predict which layer will matter most for changing a model's next-token
answer before running an intervention sweep.

Across seven decoder-only models spanning 124M to 72B parameters, the geometric
predictor in the paper locates the commitment onset within about 1 layer on
average. The standard depth-fraction heuristic misses by 7-15 layers on the
same large models.

## Start Here

- Paper PDF: [paper/before_the_lock.pdf](paper/before_the_lock.pdf)
- Post-ready assets: [post/](post/)
- Main summary figures:
  - [images/figure11_predicted_vs_actual.png](images/figure11_predicted_vs_actual.png)
  - [images/figure10_lid_profiles.png](images/figure10_lid_profiles.png)
  - [images/paper3_flip_rate_by_depth.png](images/paper3_flip_rate_by_depth.png)

## Repo Layout

- `paper/`
  - current paper PDF
  - locked evaluation corpus JSON
- `post/`
  - LessWrong-style draft
  - image selection notes
  - renamed copies of the three recommended post images
- `data/small_models/`
  - processed outputs copied from the canonical small-model bundle
- `data/scaling/`
  - v3 scaling outputs for Llama-3.3-70B, Qwen2.5-72B, Mistral-Nemo-12B, and
    DeepSeek-R1-Distill-70B
- `images/`
  - paper-ready PNG figures
  - large-model LID plot PNGs
- `notebooks/`
  - cleaned Colab notebooks for the main analyses
- `scripts/`
  - figure-generation scripts for the main summary figures

## Recommended Notebook Entry Points

- `notebooks/v3_scaling_3models_colab.ipynb`
- `notebooks/v3_scaling_3models_colab_mistral_2_(3).ipynb`
- `notebooks/exp2_seed_stability_causal_reruns.ipynb`

The anomaly notebooks are included as single-model analysis notebooks. The
harvester notebook is the advanced all-in-one version.

## Notes

- This bundle is curated rather than exhaustive.
- It excludes most stale duplicates and raw local dumps.
- The small-model processed outputs came from the canonical
  `paper4_latest_extracted` bundle.
- The scaling-stage outputs came from the canonical `v3_*` files.

## Suggested Repo Description

`Artifacts and post-ready assets for "Before the Lock": predicting the causal commit layer from a forward pass alone.`
