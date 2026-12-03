import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

f2 = pd.read_pickle('synapses_internal.pkl')

log_synapses = f2
log_synapses = np.log10(log_synapses)
log_synapses[log_synapses == -np.inf] = np.nan
assert log_synapses.index.tolist() == log_synapses.columns.tolist()
pops = log_synapses.index.tolist()
ticks = []
areas = []
for i, pop in enumerate(pops):
    if pops[i-1][0] != pop[0]:
        ticks.append(i)
        areas.append(pop[0])
fig = plt.figure(constrained_layout=True, figsize=(5.63, 6.5))
label_prms = dict(fontsize=12, fontweight='bold', va='top', ha='right')
gs = gridspec.GridSpec(8, 2, figure=fig)
ax_MESO = fig.add_subplot(gs[5:, 1])
im = ax_MESO.pcolor(log_synapses,
                    vmin=log_synapses[log_synapses > -np.inf].min().min(),
                    vmax=log_synapses.max().max(), cmap='YlGn')
ax_MESO.set_xticks(ticks[1::2])
ax_MESO.set_xticklabels(areas[1::2], rotation='vertical', ha='left')
ax_MESO.set_yticks(ticks[::2])
ax_MESO.set_yticklabels(areas[::2], fontsize=6, va='top')
ax_MESO.axis('square')
ax_MESO.invert_yaxis()
ax_MESO.set_ylabel('Target')
ax_MESO.set_xlabel('Source')
cbar = fig.colorbar(im, ax=ax_MESO, shrink=0.7)

#%% thresholds
matrix = np.array(log_synapses)
thr = 6 #threshold, wo thr = 0.1
thr_matrix = matrix*[matrix>thr][0]
thr_matrix[np.isnan(thr_matrix)]=0
bin_matrix = thr_matrix.copy()
bin_matrix[bin_matrix!=0] = 1
fin_matrix = bin_matrix[::-1]
fin_fin_matrix = fin_matrix.copy()
fin_fin_matrix[:,1::2][fin_fin_matrix[:,1::2]!=0] = -1

plt.figure(figsize=(60,60))
axes = {}
axes['A'] = plt.subplot(111)

ax = axes['A']
ax.set_aspect(1. / ax.get_data_ratio())
ax.yaxis.set_ticks_position("none")
ax.xaxis.set_ticks_position("none")

im = ax.pcolormesh(fin_fin_matrix, cmap='bwr') #red excitatory, blue inhibitory
ax.set_xlabel('Source population', size=15)
ax.xaxis.set_label_coords(0.5, -0.04)

ax.set_ylabel('Target population', size=15)
ax.yaxis.set_label_coords(-0.04, 0.5)

#TO DO! implement labels? pickle: fin_fin_matrix[::-1]

#%%To calculate log

flat_matrix = np.array([0])
for i in range(len(matrix)):
    for j in range(len(matrix)):
        if matrix[i,j]!=0:
            flat_matrix = np.append(flat_matrix, matrix[i,j])

flat_matrix = flat_matrix[1:]

plt.figure()
plt.hist(np.log(flat_matrix),bins=100)