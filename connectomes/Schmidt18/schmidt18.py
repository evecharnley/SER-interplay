# To get the adjacency matrix from Schmidt 2018
#%% fig 4
import pickle 
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
from matplotlib.ticker import FixedLocator

area_list1 = ['V1', 'V2', 'VP', 'V3', 'V3A', 'MT', 'V4t', 'V4', 'VOT', 'MSTd',
             'PIP', 'PO', 'DP', 'MIP', 'MDP', 'VIP', 'LIP', 'PITv', 'PITd',
             'MSTl', 'CITv', 'CITd', 'FEF', 'TF', 'AITv', 'FST', '7a', 'STPp',
             'STPa', '46', 'AITd', 'TH']

#Function to load pickles
def loadall(filename):
    '''Takes a filename, loads pickles'''
    with open(filename, "rb") as f:
        while True:
            try:
                yield pickle.load(f)
            except EOFError:
                break

items_attr = loadall('indegree_areas.pckl')   
c_at = list(items_attr)
b=np.array(c_at)
t = FixedLocator([1e-6, 1e-4, 1e-2, 1])

ax = plt.subplot()
im = plt.pcolormesh(b[0], cmap='inferno',norm=LogNorm(vmin=1e-6, vmax=1.))
#im1 = plt.pcolormesh(b[0]*[b[0]>0.01][0], cmap='inferno',norm=LogNorm(vmin=1e-2, vmax=1.))
ax.set_xticks([i + 0.5 for i in np.arange(0, len(area_list1), 1)])
ax.set_xticklabels(area_list1, rotation=90, size=10.)
ax.set_yticks([i + 0.5 for i in np.arange(0, len(area_list1), 1)])
ax.set_yticklabels(area_list1[::-1], size=10.)
ax.set_ylabel('Target area', fontsize=15)
ax.set_xlabel('Source area', fontsize=15)
cbar = plt.colorbar(im, ticks = t, ax=ax)
#cbar = plt.colorbar(im1, ticks = t, ax=ax)
# %% fig 6 all
import matplotlib.pyplot as pl
from mpl_toolkits.axes_grid1 import make_axes_locatable

population_labels = ['2/3E', '2/3I', '4E', '4I', '5E', '5I', '6E', '6I']

complete_area_list = ['V1', 'V2', 'VP', 'V3', 'V3A', 'MT', 'V4t', 'V4', 'VOT', 'MSTd',
                      'PIP', 'PO', 'DP', 'MIP', 'MDP', 'VIP', 'LIP', 'PITv', 'PITd',
                      'MSTl', 'CITv', 'CITd', 'FEF', 'TF', 'AITv', 'FST', '7a', 'STPp',
                      'STPa', '46', 'AITd', 'TH']

population_list = ['23E', '23I', '4E', '4I', '5E', '5I', '6E', '6I']

"""
Functions
"""
def create_vector_mask(structure, pops=population_list,
                       areas=complete_area_list, complete_area_list=complete_area_list):
    """
    Create a mask for vectors to filter
    for specific populations.

    Parameters
    ----------
    structure : dict
        Structure of the network. Define the populations for each single area.
    pops : list, optinal
        List of populations for each area in the mask to be created.
        Default to population_list defined in default_params.
    areas : list, optinal
        List of areas in the mask to be created.
        Defaults to the complete_area_list defined in default_params.
    complete_area_list : list, optional
        List of areas in the network. Defines the order of areas
        in the given matrix. Defaults to the complete_area_list defined in default_params.
    """
    mask = np.array([], dtype=bool)
    for area in complete_area_list:
        if area in areas:
            mask = np.append(mask, np.in1d(np.array(structure[area]), pops))
        else:
            mask = np.append(mask, np.zeros_like(structure[area], dtype=bool))
    return mask


def create_mask(structure, target_pops=population_list,
                source_pops=population_list,
                target_areas=complete_area_list,
                source_areas=complete_area_list,
                complete_area_list=complete_area_list,
                external=True,
                **keywords):
    """
    Create a mask for the connection matrices to filter
    for specific pairs of populations.

    Parameters
    ----------
    structure : dict
        Structure of the network. Define the populations for each single area.
    target_pops : list, optinal
        List of target populations for each target area in the mask to be created.
        Default to population_list defined in default_params.
    source_pops : list, optinal
        List of source populations for each source area in the mask to be created.
        Default to population_list defined in default_params.
    target_areas : list, optinal
        List of target areas in the mask to be created.
        Defaults to the complete_area_list defined in default_params.
    source_areas : list, optinal
        List of source areas in the mask to be created.
        Defaults to the complete_area_list defined in default_params.
    complete_area_list : list, optional
        List of areas in the network. Defines the order of areas
        in the given matrix. Defaults to the complete_area_list defined in default_params.
    external : bool, optional
        Whether to include input from external source in the mask.
        Defaults to True.
    cortico_cortical : bool, optional
        Whether to filter for cortico_cortical connections only.
        Defaults to False.
    internal : bool, optional
        Whether to filter for internal connections only.
        Defaults to False.
    """
    target_mask = create_vector_mask(structure, pops=target_pops,
                                     areas=target_areas, complete_area_list=complete_area_list)
    source_mask = create_vector_mask(structure, pops=source_pops,
                                     areas=source_areas, complete_area_list=complete_area_list)
    if external:
        source_mask = np.append(source_mask, np.array([True]))
    else:
        source_mask = np.append(source_mask, np.array([False]))
    mask = np.outer(target_mask, source_mask)

    if 'cortico_cortical' in keywords and keywords['cortico_cortical']:
        negative_mask = np.zeros_like(mask, dtype=np.bool)
        for source in source_areas:
            smask = create_mask(structure,
                                target_pops=population_list,
                                target_areas=[source], source_areas=[source],
                                source_pops=population_list,
                                external=True)
            negative_mask = np.logical_or(negative_mask, smask)
        mask = np.logical_and(np.logical_not(
            np.logical_and(mask, negative_mask)), mask)
    if 'internal' in keywords and keywords['internal']:
        negative_mask = np.zeros_like(mask, dtype=np.bool)
        for source in source_areas:
            smask = create_mask(structure,
                                target_pops=population_list,
                                target_areas=[source], source_areas=[source],
                                source_pops=population_list)
            negative_mask = np.logical_or(negative_mask, smask)
        mask = np.logical_and(mask, negative_mask)
    return mask

myred = (0.7686274509803922, 0.3058823529411765, 0.3215686274509804)
cmap = pl.cm.coolwarm
cmap2 = cmap.from_list('mycmap', ['white', myred], N=256)
cmap2 = pl.get_cmap('inferno')

"""
Layout
"""

nrows = 1
ncols = 2
width = 60
panel_wh_ratio = 0.7 * (1. + np.sqrt(5)) / 2.  # golden ratio

height = width / panel_wh_ratio * float(nrows) / ncols
height = 60

#pl.rcParams['figure.figsize'] = (width, height)

pl.figure(figsize=(width,height))
ax = plt.gca()
axes = {}
axes['A'] = pl.subplot(111)

items_attr1 = loadall('indegree.pckl')   
c_at1 = list(items_attr1)
indg=np.array(c_at1)[0]

items_attr2 = loadall('labels.pckl')   
c_at2 = list(items_attr2)
strct=np.array(c_at2)[0]

indegree = indg

plot_areas = area_list1 # provide an array of areas of choice here

mask = create_mask(strct, target_areas=plot_areas,
                   source_areas=plot_areas,
                   extern=False)[:, :-1]
vmask = create_vector_mask(strct, areas=plot_areas)
new_size = np.where(vmask)[0].size

indegree_plot = indegree[mask].reshape((new_size, new_size))

t_index = 0
ticks = []
ticks_r = []
for area in plot_areas:
    ticks.append(t_index + 0.5 * len(strct[area]))
    ticks_r.append(new_size - (t_index + 0.5 * len(strct[area])))
    for pop in strct[area]:
        t_index += 1


ax = axes['A']
ax.set_aspect(1. / ax.get_data_ratio())
ax.yaxis.set_ticks_position("none")
ax.xaxis.set_ticks_position("none")

matrix = indegree_plot
plot_norm = LogNorm(vmin=0.1, vmax=3000.)
divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size="0.5%", pad=0.5)
im = ax.pcolormesh(matrix[::-1], cmap=cmap2, norm=plot_norm)
cb = pl.colorbar(im, cax=cax)
cb.ax.tick_params(labelsize=55) 
sm = pl.cm.ScalarMappable(cmap=cmap2, norm=plot_norm)
ax.set_xlabel('Source population', size=15)
ax.xaxis.set_label_coords(0.5, -0.04)

ax.set_ylabel('Target population', size=15)
ax.yaxis.set_label_coords(-0.04, 0.5)
ax.set_xlim((0, new_size))
ax.set_ylim((0, new_size))

ax.set_xticks(np.arange(254) + 0.5)
ax.set_xticklabels(31 * population_labels + ['23E', '23I', '5E', '5I', '6E', '6I'], rotation=90, size=15)

ax.set_yticks(np.arange(254)[::-1] + 0.5)
ax.set_yticklabels(31 * population_labels + ['23E', '23I', '5E', '5I', '6E', '6I'], size=15)

for i in range(len(ticks_r)):
    ax.text(-6., ticks_r[i], plot_areas[i], size=15, rotation=90)
    ax.text(ticks[i], -6., plot_areas[i], size=15)

# %% get the data thresholded, binarized and signed

thr = 65 #threshold, wo thr = 0.1
thr_matrix = matrix*[matrix>thr][0]
bin_matrix = thr_matrix.copy()
bin_matrix[bin_matrix!=0] = 1
fin_matrix = bin_matrix[::-1]
fin_fin_matrix = fin_matrix.copy()
fin_fin_matrix[:,::2][fin_fin_matrix[:,::2]!=0] = -1

pl.figure(figsize=(width,height))
axes = {}
axes['A'] = pl.subplot(111)

ax = axes['A']
ax.set_aspect(1. / ax.get_data_ratio())
ax.yaxis.set_ticks_position("none")
ax.xaxis.set_ticks_position("none")

im = ax.pcolormesh(fin_fin_matrix, cmap='bwr_r') #red excitatory, blue inhibitory
ax.set_xlabel('Source population', size=15)
ax.xaxis.set_label_coords(0.5, -0.04)

ax.set_ylabel('Target population', size=15)
ax.yaxis.set_label_coords(-0.04, 0.5)
ax.set_xlim((0, new_size))
ax.set_ylim((0, new_size))

ax.set_xticks(np.arange(254) + 0.5)
ax.set_xticklabels(31 * population_labels + ['23E', '23I', '5E', '5I', '6E', '6I'], rotation=90, size=15)

ax.set_yticks(np.arange(254)[::-1] + 0.5)
ax.set_yticklabels(31 * population_labels + ['23E', '23I', '5E', '5I', '6E', '6I'], size=15)

for i in range(len(ticks_r)):
    ax.text(-6., ticks_r[i], plot_areas[i], size=15, rotation=90)
    ax.text(ticks[i], -6., plot_areas[i], size=15)
