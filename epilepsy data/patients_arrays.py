import glob
import os
import numpy as np 


folder = "/home/echarnley/projects/SER/SER-interplay/epilepsy data/patient_data/converted_68"

weights = {}  # patient name -> 68 x 68 weight array
lengths = {}  # patient name -> 68 x 68 length array

for path in sorted(glob.glob(folder + "/*_weights.csv")):
    person = os.path.basename(path).replace("_weights.csv", "")
    W = np.loadtxt(path, delimiter=',')
    weights[person] = np.loadtxt(path, delimiter=",")
    lengths[person] = np.loadtxt(folder + "/" + person + "_lengths.csv", delimiter=',')

print("patients loaded:", len(weights))
print("example:", list(weights)[0], weights[list(weights)[0]].shape)
