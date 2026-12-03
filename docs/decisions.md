# Decisions

- PyTorch over from-scratch: training is not the point, so use the standard tool and spend the effort on showing what the trained network does.
- Outlier exposure over a cut-off or an ensemble: training on non-digit examples teaches the network to say "not sure" directly, instead of bolting a threshold or several models on afterwards.
- Hand-written browser maths: the page does the forward pass itself in TypeScript, so every layer's values can be shown, and a test checks it against PyTorch.
- Trained weights are committed: the training data (MNIST, EMNIST) is too large to download in CI and the page needs the files, so CI and Pages use the committed snapshots.
- Richer junk, tried once: the first practice junk was all pen strokes, and the network caught fewer clothing images than the plain one. Filled, textured shapes were added to the training junk once, with every parameter fixed before retraining, and the result is published as it came out. Tuning against the clothing test would turn it into a test the network has been tuned on, so clothing is only ever used to measure.
- Signal lines from weight x activation: the page traces the answer back through the six second-layer neurons that pushed hardest towards it, and the three strongest first-layer inputs of each, instead of drawing every weight. It is a simple, exact attribution for one layer at a time, and few enough lines to read.
- Neurons as page elements, not canvas: each dot is a small element, so the lines can start at a dot's real position on screen in either layout, and the glow is plain CSS.
- Examples go through the drawing path: an example is painted onto the pad (each pixel as a 10x10 block) and read like a drawing, so it shows what the page really does; the block upscale is exact, so a test can check the painted pixels without a browser.
- Light glass, amber light: a pale page with amber for activity and plum for doubt, so "lit" means something and the not-sure state has its own colour.
