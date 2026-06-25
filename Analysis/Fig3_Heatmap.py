#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: julianschulte

Computes and visualizes pairwise Spearman correlations between PSO-optimized
DMF model parameters (A_peri, A_nonconn, G) at T3 as an annotated heatmap.
Patients without a discernible perilesional area are excluded from A_peri-indexed comparisons.
"""

import numpy as np
import matplotlib.pyplot as plt 
from scipy import stats


#Settings 
save_result = False
data_root = ''
print(f'Save results: {save_result}\n')

optimal_params_t2 = np.load('')  #insert path
A_nonconn = optimal_params_t2[:,0]
A_conn = optimal_params_t2[:,1]
G = optimal_params_t2[:,2]

# Exclude patients without perilesional area
T2_place_idx_for_T2_excluding_peri = np.load('')  #insert path
T2_place_idx_for_T2 = np.load('')  #insert path


#Get pvals and correlations 
pvals = np.zeros([3,3])
correlation = np.zeros([3,3])

list_params = [A_conn,A_nonconn,G]
list_params_str = ['Peri Exc. T3','Noperi Exc. T3','Global Coupling T3']

for i, param_i in enumerate(list_params):
    
    for j in range(3):
        param_i_c = param_i.copy()
        param_j = list_params[j]
        
        if i == 0 or j == 0:
            param_i_c = param_i_c[T2_place_idx_for_T2_excluding_peri]
            param_j = param_j[T2_place_idx_for_T2_excluding_peri]
            
        else: 
            param_i_c = param_i_c[T2_place_idx_for_T2]
            param_j = param_j[T2_place_idx_for_T2]
        
        correlation[i,j], pvals[i,j] = stats.spearmanr(param_i_c, param_j)
        print(f'The corr between {list_params_str[i]} and {list_params_str[j]} is Spearman r: {correlation[i,j]:.3f} with p: {pvals[i,j]:.3f}')


#Settings
fontsize2 = 6
dpi = 600
figsize=(3.5,2.7)


plt.figure(figsize=figsize, dpi=dpi)
plt.imshow(correlation, cmap='ocean', aspect='auto', vmax = 0.7, vmin = -0.8)
plt.colorbar()
plt.yticks([0, 1, 2], list_params_str, fontsize=fontsize2)
plt.xticks([0, 1, 2], list_params_str, fontsize=fontsize2, rotation = 45)

for i in range(correlation.shape[0]):
    for j in range(correlation.shape[1]):
        plt.text(j, i, f"{correlation[i, j]:.2f}", ha="center", va="center", color="white", fontsize=fontsize2+1)


plt.tight_layout()
if save_result:
    for fmt in ("pdf", "svg"):
        plt.savefig(
            data_root +  f'Parameter_correlations.{fmt}',
            dpi=600,
            bbox_inches="tight",
            transparent=True
        )

plt.show()






















