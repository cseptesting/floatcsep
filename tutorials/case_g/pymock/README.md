# pymock

Mock or *dummy* time-dependent model. The repository structure, setup, tests
and examples can be used as template for
the models competing in the Earthquake Forecasting
Experiment for Italy.

The model's formulation is the simplest possible, but still capturing the code
complexity arisen from time-dependency. The number of events above $`m_{\mathrm{min}}`$ in a
forecast window is the sum of two terms:

- **Background**: the long-term rate of the training catalog above the completeness
  magnitude `mag_compl`, scaled to `mag_min` with a Gutenberg-Richter law with $`b=1`$.
  The catalog is not declustered.
- **Recent seismicity**: the rate of the last `lookback_days` (by default, the window
  length) above `mag_min`, or above `mag_compl` scaled to `mag_min` if
  `apply_mc_to_lambda = True`.

With `distribution = poisson` both counts are Poisson. With `distribution = negbinom` the
background count follows a negative binomial with the mean and variance of the past
window counts above `mag_min`, and the recent count uses the same variance-to-mean ratio.

Each event takes the epicentre and depth of an event drawn at random from the past catalog
(background) or from the recent window (recent seismicity), so the spatial distribution
follows past seismicity. Times are uniform within the window. Magnitudes are drawn from a
truncated GR with $`b=1`$ between `mag_min` and 8.0, in 0.1 steps.

The input catalog must contain events down to `mag_compl`, otherwise the model stops with
an error. All parameters are set in `input/args.txt`.

## Installation

### In a python virtual environment

Install and run using a python venv. In the repository main folder, run:

```
python3 -m venv venv
source venv/bin/activate
pip install -e .
```

From here, the model can be run as
```
pymock input/args.txt forecasts
```

`args.txt` is the file where the arguments (dates, seed, mag_min, etc.) are set, and
`forecasts` the folder where the forecast is written. They default to the repository's
`input/args.txt` and to `forecasts/` in the working directory.

### Docker

Build the image:

```
docker build -t pymock .
```

The image runs `pymock /app/input/args.txt /app/forecasts`, so the input and output folders
are mounted at run time:

```
docker run --rm -u $(id -u):$(id -g) -v $PWD/input:/app/input -v $PWD/forecasts:/app/forecasts pymock
```

floatCSEP runs the model as `pymock {args_path}` from the model folder (or from `/app` in
Docker), so the forecast is written to the model's `forecasts/` folder.
