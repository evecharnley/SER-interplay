import glob
import os
import numpy as np
import sys
sys.path.append("/home/echarnley/projects/SER/SER-interplay") # where SER_interplay.py is
from SER_interplay import SERmodel_multneuro_buf_c

def analyse(W, n_starts, T_steps, seed):
    """run SER on network W from n_starts random starts, for T_steps steps.
    Returns: (number silent, number wave, number other, number of different waves)"""
    rng = np.random.default_rng(seed + 1000)
    starts = rng.integers(-1, 2, size=(n_starts, len(W)))
    Ws = np.array((W, W))
    Ws = Ws.transpose((0, 2, 1))
    out = SERmodel_multneuro_buf_c(Ws, T_steps, starts)
    ends = out.cpu().numpy()[0]
    n_silent = 0
    n_wave = 0
    n_other = 0
    attractors = []
    for s in range(n_starts):
        block1 = ends[s][:, -6:-3]
        block2 = ends[s][:, -3:]
        if np.all(block2 == 0):
            n_silent = n_silent + 1
        elif np.array_equal(block1, block2):
            n_wave = n_wave + 1
            found = False
            for a in attractors:
                for shift in range(3):
                    if np.array_equal(np.roll(block2, shift, axis=1), a):
                        found = True
            if not found:
                attractors.append(block2)
        else:
            n_other = n_other + 1
    return n_silent, n_wave, n_other, len(attractors)

folder = "/home/echarnley/projects/SER/SER-interplay/epilepsy data/patient_data/converted_68"
#print(os.listdir(folder)[:5])
weights = {}  # patient name -> 68 x 68 weight array
lengths = {}  # patient name -> 68 x 68 length array

for path in sorted(glob.glob(folder + "/*weights.csv")):
    person = os.path.basename(path).replace("weights.csv", "")
    W = np.loadtxt(path, delimiter=',')
    weights[person] = np.loadtxt(path, delimiter=",")
    lengths[person] = np.loadtxt(folder + "/" + person + "lengths.csv", delimiter=',')

print("patients loaded:", len(weights))
print("example:", list(weights)[0], weights[list(weights)[0]].shape)
print("lengths example:", list(lengths)[0], lengths[list(lengths)[0]].shape)

# === run SER on one patient ===
person = "Weber_1087"
W_raw = weights[person]

W = (W_raw > 0).astype(int)  # convert to binary (0 or 1), 1 where theres a connection and 0 where theres not 
np.fill_diagonal(W,0) #remove self-loops
print("links:", np.sum(W), " of", 69 * 67, "possible")

n_silent, n_wave, n_other, n_different = analyse(W, 100, 500, 0)
print(person, "silent:", n_silent, " wave:", n_wave, " other:", n_other, " different:", n_different)
