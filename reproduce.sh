#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p data results logs figures
# Run on a clean copy. Preserve the frozen design and original outputs.
if [ -e results/formal.npz ]; then
 echo "Existing research results detected. Use a clean copy with the source files and hash lists." >&2
 exit 1
fi
if [ ! -e data/hbedb.zip ]; then
 curl -fSL --retry 3 https://physionet-open.s3.amazonaws.com/hbedb/hbedb-1.0.0.zip -o data/hbedb.zip
fi
if [ ! -e data/SHA256SUMS.txt ]; then
 curl -fsSL --retry 3 https://physionet.org/files/hbedb/1.0.0/SHA256SUMS.txt -o data/SHA256SUMS.txt
fi
unzip -tq data/hbedb.zip >logs/download.log
clang++ -std=c++17 -O3 -ffp-contract=off -dynamiclib src/sim.cpp -o src/sim.dylib
for stage in qc encoding controls verify scan dev formal pairs confirm recovery library duration time_analysis protocol extra stress refit_test paired; do
 sh run "src/$stage.py" >"logs/$stage.log" 2>&1
done
sh run src/human.py >logs/cal.log
sh run src/human.py test >logs/test.log
for stage in get_pds get_marker overlap external burst noise_test; do
 sh run "src/$stage.py" >"logs/$stage.log" 2>&1
done
sh run src/nested.py >logs/nested.log
sh run src/robust.py >logs/robust.log
sh src/joint.sh
sh run src/figures.py >logs/figures.log
sh run src/noise_plot.py >logs/noise_plot.log 2>&1
sh run src/audit.py >logs/audit.log 2>&1
