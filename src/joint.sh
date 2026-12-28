#!/bin/sh
set -eu
mkdir -p corrected/results corrected/logs corrected/src
cd corrected
for mapping in "data ../data" "src/sim.cpp ../../src/sim.cpp" "src/sim.dylib ../../src/sim.dylib" "results/formal.npz ../../results/formal.npz" "results/qc.csv ../../results/qc.csv"; do
 set -- $mapping
 if [ ! -e "$1" ]; then ln -s "$2" "$1"; fi
done
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="${PYTHON:-python3}"
"$py" ../src/joint_library.py >logs/lib.log
"$py" ../src/human.py >logs/cal.log
"$py" ../src/human.py test >logs/test.log
"$py" ../src/burst.py >logs/burst.log
"$py" ../src/joint_external.py >logs/external.log
"$py" ../src/joint_noise.py >logs/noise.log
"$py" ../src/protocol.py >logs/protocol.log
"$py" ../src/common.py >logs/common.log
