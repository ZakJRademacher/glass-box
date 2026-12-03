# Decisions

- PyTorch over from-scratch: training is not the point, so use the standard tool and spend the effort on showing what the trained network does.
- Outlier exposure over a cut-off or an ensemble: training on non-digit examples teaches the network to say "not sure" directly, instead of bolting a threshold or several models on afterwards.
- Hand-written browser maths: the page does the forward pass itself in TypeScript, so every layer's values can be shown, and a test checks it against PyTorch.
