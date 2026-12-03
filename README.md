# Glass Box
![Glass Box: draw a digit and see every layer](docs/screenshot.jpg)

A small neural network that reads handwritten digits, and a web page that lets you look inside it.

- Draw a digit and watch every layer of the network light up.
- Replay training with a slider and see the network learn.
- Draw something that is not a digit and it usually says "I'm not sure".
- The page does the maths itself in the browser. A test checks that it matches PyTorch.

Live: https://zakjrademacher.github.io/glass-box/

## Results

The network (784 to 128 to 64 to 10) was trained on MNIST digits. The second column also
practised on junk (letters and generated scribbles) and was taught to be unsure about it
("outlier exposure"). The cut-off for "not sure" is set so that 97% of validation digits pass.
The 28x28 digits and letters, in training and in these tests, are first prepared the way the
page prepares a drawing: enlarged ten times, cropped to the ink, resized and centred. Scribbles
are drawn on a larger canvas and prepared the same way; only the "original benchmark images"
clothing row is measured on unprepared images.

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

The plain network reads 97.4% of test digits correctly and the one with outlier exposure 97.5%;
each answers about 97% of them. With outlier exposure the network catches 93.9% of held-out
letters, 87.6% of new scribbles and 87.6% or 89.0% of clothing images; the plain network catches
between 26.5% and 41.8% of each.

- "Clothing caught, prepared like a drawing" is Fashion-MNIST passed through the same
  preparation as a drawing, which is what the page would see if you drew a shirt.
- "Clothing caught, original benchmark images" is the standard Fashion-MNIST test set as it is
  published, for comparison with other work. The network never trains on clothing and no
  setting was tuned against it, but the clothing and test-digit results were looked at during
  development, and each once prompted a change (both described in docs/decisions.md), so they are
  not numbers from a test set that was never seen.

The first version learned a shortcut. Its digits were raw MNIST images while all of its practice
junk had been through the page's preparation, so it most likely learned to spot preparation
rather than digits: on the page it said "I'm not sure" to about 4 in 10 real digits. Measuring
digits through the page's own preparation found it, and the fix was one preparation path for
everything. The network was then retrained once, with every setting fixed beforehand. With
outlier exposure, scribbles caught fell from 96.9% to 87.6% and letters from 98.9% to 93.9%,
probably because the shortcut had been doing some of that work; clothing caught (original
images) rose from 42.1% to 89.0%. The plain network's catch rates fell too (scribbles 41.3% to
30.0%, letters 35.3% to 30.4%, original clothing 51.7% to 41.8%), likely because digits and junk
now go through the same preparation and look more alike to it. As a robustness
check, test digits enlarged with blocky (nearest-pixel) scaling instead of smooth scaling are
read correctly 97.3% of the time by the network with outlier exposure, and 97.3% are answered
(`results.json`).
More in [docs/decisions.md](docs/decisions.md).

## Run it

Python 3.12, on macOS or Linux:

    python3.12 -m venv .venv
    .venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    .venv/bin/python -m pip install -e ".[dev]"
    .venv/bin/python -m pytest
    .venv/bin/python -m glassbox.train --out web/public/model
    .venv/bin/python -m glassbox.evaluate

On Windows:

    py -3.12 -m venv .venv
    .venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    .venv\Scripts\python -m pip install -e ".[dev]"
    .venv\Scripts\python -m pytest
    .venv\Scripts\python -m glassbox.train --out web/public/model
    .venv\Scripts\python -m glassbox.evaluate

Training downloads MNIST, EMNIST letters and Fashion-MNIST into `data/`. Evaluate rewrites
`results.json` and the table above.

Web (Node 24, or 22.12 or later):

    npm --prefix web install
    npm --prefix web test -- --run
    npm --prefix web run dev

## Data

- MNIST handwritten digits, by Yann LeCun, Corinna Cortes and Christopher J.C. Burges.
- EMNIST letters: Cohen, Afshar, Tapson and van Schaik, "EMNIST: an extension of MNIST to
  handwritten letters" (2017).
- Fashion-MNIST, by Zalando Research: Xiao, Rasul and Vollgraf, "Fashion-MNIST: a Novel Image
  Dataset for Benchmarking Machine Learning Algorithms" (2017).

The datasets are downloaded when you train; they are not in this repository. The test file
`web/public/model/fixtures.json` contains a few prepared images from them.
