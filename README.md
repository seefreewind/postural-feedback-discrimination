# Finite-time discrimination of continuous and intermittent feedback from human postural sway

Yu Zhang, Yi Zha, Da Lin and Jinfei Zhuang

This repository contains the simulation, prediction, plotting and verification code for a study of delayed feedback during quiet standing. It tests how adjusting continuous gains changes the discrimination of two specified control laws. The human analyses assess prediction of repeated trials. The recordings provide no labels for neural feedback strategies.

## Run on macOS

Use a clean checkout with Apple clang, Python 3.14, curl and unzip. The reference environment used Python 3.14.8 and Apple clang 21.0.0. Package versions are pinned in [requirements.txt](requirements.txt). The simulator uses a macOS dynamic library and the C++ standard library's Gaussian generator. Compiler and library changes may affect exact replay. Keep Python assertions enabled.

~~~sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHON="$PWD/.venv/bin/python"
sh reproduce.sh
~~~

The driver downloads public data, verifies inputs, compiles the simulator and runs all stages, including historical comparisons. It stops if formal results already exist. Use a separate checkout to repeat the full analysis. See logs/audit.log for the final checks. The SHA-256 lists cover selected historical inputs and outputs. Compare software versions and numerical results if hashes differ.

For a quick simulator check without participant data, run the following after environment setup.

~~~sh
clang++ -std=c++17 -O3 -ffp-contract=off -dynamiclib src/sim.cpp -o src/sim.dylib
sh run src/controls.py
sh run src/verify.py
~~~

## Inputs and reuse

- [Human Balance Evaluation Database 1.0.0](https://physionet.org/content/hbedb/1.0.0/) — [Santos and Duarte, 2016](https://doi.org/10.7717/peerj.2648). The reader checks SHA-256 sums and reconstructs center of pressure from force and moment.
- [Posture Data Set](https://doi.org/10.6084/m9.figshare.4525082) — [dos Santos et al., 2017](https://doi.org/10.7717/peerj.3626). The download scripts check the public file identifiers and MD5 values in data/figshare.json. Only the required metadata are distributed.

Follow the original sources' terms and cite the datasets separately. The MIT license covers this software. No participant records, individual predictions or manuscript files are included. The local working tree will contain participant-level files after execution. Keep those outputs local.

## Locate results

- **Simulations** — src/freeze.json records the local design. src/sim.cpp implements the delayed inverted pendulum. results/confirmed.csv and results/overlap.csv summarize the fixed-pair tests and the separate exploratory duration analysis.
- **Gain adjustment** — results/nested.csv uses the outer and inner folds in src/nested.py. The holdRaw and holdKL columns evaluate gains on withheld histories. results/paired.csv contains setting-level predictions for the paired comparison.
- **Human prediction** — use corrected/results/ for the reported colored-noise analyses. The earlier colored library in results/ paired separate sampling sequences by row, inducing correlations between mechanical and disturbance parameters. It is reproduced for traceability. The corrected post hoc analysis uses one eight-dimensional Sobol design and the original participant splits.
- **Disturbance sensitivity** — corrected/results/noise_contrasts.csv reports continuous minus intermittent scores. In direct.csv, change denotes mixture minus Gaussian innovations under continuous feedback. The common subset uses 20 neighbors from the shared eligible grid. Lower energy scores indicate better prediction.
- **Figures** — figures/ contains seven PNG and SVG pairs. Run sh run src/audit.py to recheck existing results.

Model indices 0 and 1 denote continuous and intermittent feedback. Parameter rows are zero-based. The state uses radians and seconds, torques use N m and center-of-pressure features use cm. The 13 features in src/model.py comprise standard deviation, speed, three log band powers and four paired autocorrelation and increment-moment features. See CITATION.cff for software attribution.
