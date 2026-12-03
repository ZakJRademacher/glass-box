# Glass Box

A small neural network that reads handwritten digits, and a web page that lets you look inside it.

- Draw a digit and watch every layer of the network light up.
- Replay training with a slider and see the network learn.
- Draw something that is not a digit and it says "I'm not sure".
- The page does the maths itself in the browser. A test checks that it matches PyTorch.

Live: https://zakjrademacher.github.io/glass-box/

## Results

The network (784 to 128 to 64 to 10) was trained on MNIST digits. The second column also
practised on junk (letters and generated scribbles) and was taught to be unsure about it
("outlier exposure"). The cut-off for "not sure" is set so that 97% of validation digits pass.

<!-- results:start -->
| | Plain network | With outlier exposure |
|---|---|---|
| Digits read correctly | 97.4% | 97.5% |
| Digits it answers | 97.3% | 97.2% |
| Clothing caught, prepared like a drawing | 26.5% | 87.6% |
| Clothing caught, original benchmark images | 41.8% | 89.0% |
| New scribbles caught | 30.0% | 87.6% |
| Held-out letters caught | 30.4% | 93.9% |
<!-- results:end -->

It practised on pen-drawn junk and on filled, textured shapes. Letters and new scribbles are
caught almost every time. Clothing photos were never seen in practice and are a harder kind of
image (big, filled, textured), and it is still weak there: it catches fewer of them than the plain network does.

## Run it

Python (3.12):

    py -3.12 -m venv .venv
    .venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    .venv\Scripts\python -m pip install -e .[dev]
    .venv\Scripts\python -m pytest
    .venv\Scripts\python -m glassbox.train --out web/public/model
    .venv\Scripts\python -m glassbox.evaluate

Training downloads MNIST, EMNIST letters and Fashion-MNIST into `data/`. Evaluate rewrites
`results.json` and the table above.

Web:

    npm --prefix web install
    npm --prefix web test -- --run
    npm --prefix web run dev
