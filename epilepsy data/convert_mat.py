import os
import glob
from scipy.io import loadmat
import numpy as np

#look inside data in one mat file 
data = loadmat("/home/echarnley/projects/SER/SER-interplay/epilepsy data/patient_data/Low_res_68/Weber_132/low_res_68.mat", squeeze_me=True)

for name in data:
    if not name.startswith("__"):
        print(name, type(data[name]), np.shape(data[name]))

W = data["lo_adj_wei"]
L = data["lo_adj_len"]

print("weights: min", W.min(), " max", W.max())
print("number of links (not 0):", np.sum(W != 0))
print("symmetric?", np.allclose(W, W.T))           # same both ways = no direction
print("diagonal (self-loops):", np.sum(np.diag(W) != 0))
print(W[:5, :5])                                     # top-left corner, to see the numbers

# convert every patient to csv file
in_folder = "/home/echarnley/projects/SER/SER-interplay/epilepsy data/patient_data/Low_res_68"
out_folder = "/home/echarnley/projects/SER/SER-interplay/epilepsy data/patient_data/converted_68"
os.makedirs(out_folder, exist_ok=True)

files = sorted(glob.glob(in_folder + "/*/*.mat")) # all mat files in subfolders (Weber_132 eg)
print("found", len(files), "files")

for path in files:
    person = os.path.basename(os.path.dirname(path)) # folder name = patient name
    data = loadmat(path, squeeze_me=True)
    W = data["lo_adj_wei"]
    L = data["lo_adj_len"]
    np.savetxt(os.path.join(out_folder, person + 'weights.csv'), W, delimiter=',', fmt='%g')
    np.savetxt(os.path.join(out_folder, person + 'lengths.csv'), L, delimiter=',', fmt='%g')
    print(person, W.shape, L.shape)