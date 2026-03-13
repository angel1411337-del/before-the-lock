# Post Assets

Use these three images for the first public post.

## Recommended Order

1. `images/predicted_vs_actual.png`
   - Use as the headline figure.
   - Point: the predictor tracks actual commitment depth while the depth
     heuristic breaks at scale.

2. `images/lid_anchor_profiles.png`
   - Use as the mechanism figure.
   - Point: the geometric trough appears before the causal commitment layer.

3. `images/commit_flip_curve.png`
   - Use as the intuition figure.
   - Point: the causal transition is sharp rather than gradual.

## Source Mapping

- `images/predicted_vs_actual.png`
  - copied from `../images/figure11_predicted_vs_actual.png`
- `images/lid_anchor_profiles.png`
  - copied from `../images/figure10_lid_profiles.png`
- `images/commit_flip_curve.png`
  - copied from `../images/paper3_flip_rate_by_depth.png`

## Suggested Captions

- `predicted_vs_actual.png`
  - "Blue points are the geometry-based predictions. Red points are the usual
    depth-fraction heuristic."

- `lid_anchor_profiles.png`
  - "Intrinsic dimensionality compresses before the causal commit layer. The
    trough is the anchor."

- `commit_flip_curve.png`
  - "Residual-stream swaps do not become important gradually. They turn on in a
    narrow late band."

## Minimal Link Plan

- Link the repo root in the post.
- Link `paper/before_the_lock.pdf` at the end of the post, not the top.
- If people ask for reproducibility, point them to:
  - `notebooks/v3_scaling_3models_colab.ipynb`
  - `notebooks/v3_scaling_3models_colab_mistral_2_(3).ipynb`
  - `data/scaling/`
