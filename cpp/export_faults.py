#!/usr/bin/env python3
"""Export the exact seed=42 fault realisation produced by layer12_hardware_faults.generate_faults
(NumPy PCG64) to a flat binary so the C++ port replays identical common random numbers.
Format (little-endian): int32 n_prone; int64 prone[n_prone];
float64 jitter[S*N]; uint8 active[S*n_prone]; float64 slow[S*n_prone];
uint8 flaps[S*L]; float64 flap_timeout[S*L]; float64 recovery_jit[S*L];
float64 droop_u[S*2*64]; uint8 fp[S*N]."""
import os, sys
import numpy as np
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(here), "python"))
import layer12_hardware_faults as L

seed = int(sys.argv[1]) if len(sys.argv) > 1 else L.SEED
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "faults_seed42.bin")
f = L.generate_faults(seed)
with open(out, "wb") as fh:
    fh.write(np.int32(len(f["prone"])).tobytes())
    fh.write(np.asarray(f["prone"], dtype="<i8").tobytes())
    fh.write(np.asarray(f["jitter"], dtype="<f8").tobytes())
    fh.write(np.asarray(f["active"], dtype=np.uint8).tobytes())
    fh.write(np.asarray(f["slow"], dtype="<f8").tobytes())
    fh.write(np.asarray(f["flaps"], dtype=np.uint8).tobytes())
    fh.write(np.asarray(f["flap_timeout"], dtype="<f8").tobytes())
    fh.write(np.asarray(f["recovery_jit"], dtype="<f8").tobytes())
    fh.write(np.asarray(f["droop_u"], dtype="<f8").tobytes())
    fh.write(np.asarray(f["fp"], dtype=np.uint8).tobytes())
print(out)
