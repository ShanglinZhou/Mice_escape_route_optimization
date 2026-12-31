# Mice escape route optimization

This folder contains the code and trained models needed for the final figures. Run `MakeFigures` in MATLAB to reproduce the behavioral and neural-activity plots. Analysis uses seeds `0–19`, and the scripts load data from `agent_trained/final/`.

Model background (brief): an RNN predicts TD error, and a SARSA(λ) agent learns to escape in a disk world with an obstacle and a goal zone. The three conditions are `normal`, `suppressCCK`, and `suppressDA2CCK`.

## Run MakeFigures

Requirements:

- MATLAB R2023a
- Statistics and Machine Learning Toolbox (`boxplot`, `signrank`, `ranksum`, and related functions)

`boundedline` and its dependencies are vendored in [utils/boundedline-pkg](utils/boundedline-pkg); no separate install is needed.

1. In MATLAB, set the current folder to this repository root.
2. Run:

```matlab
MakeFigures
```

The script computes behavior metrics for all three conditions and opens the figures below.

### Figures produced

**Panel b: reward learning curves**

Mean reward across trials 1–8 for the three conditions. Error bars show SEM.

**Panel cdef: multi-condition behavior comparison**

Comparing trials 1–4 and trials 5–8 within each condition:

- shelter-reaching rate
- escape duration
- total distance
- path efficiency

**Panel gh: neural activity of efficient vs non-efficient trials**

Successful trials are classified as efficient or non-efficient.

- Peri-entry: vPAG CCK and VTA DA time traces around shelter entry, plus AUC over 0–3 s after entry
- Pre-entry data: the same layout on normalized pre-entry time (0–1)

## Optional: retrain

The saved RNN and agent files are sufficient to make the figures, so retraining is usually unnecessary. To retrain:

- [RNNTrainingLoop.py](RNNTrainingLoop.py): train the RNN that predicts TD error. Outputs go to `rnn_trained/final/`.
- [SARSATrainingLoop.py](SARSATrainingLoop.py): train the agent with the trained RNN. Set `mode` at the top of the script. Outputs go to `agent_trained/final/<mode>/`.

Python training requires TensorFlow, NumPy, SciPy, Matplotlib, and Gym. Hyperparameters are defined at the top of those scripts.

## Data locations

- RNN: `rnn_trained/final/`
- Agents and intermediate behavior/neural results: `agent_trained/final/`