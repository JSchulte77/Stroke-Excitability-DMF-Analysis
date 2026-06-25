#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: julianschulte

Correlates perilesional A_peri (PSO-optimized DMF excitability) with
mean perilesional NMDA and GABA-A receptor densities.

Perilesional receptor values are averaged over each subject's cortical
perilesional ROIs (Schaefer-200 indices < 200); subjects with no
perilesional cortical ROIs are excluded via NaN masking.

Results are shown as regression scatter plots with Spearman correlation annotations.
"""

#Import libraries
import numpy as np
import matplotlib.pyplot as plt 
import pandas as pd
from scipy import stats
import seaborn as sns


#Settings 
save_result = False
data_root = ''  #insert path
print(f'Save results: {save_result}\n')

#Import data
optimal_params = np.load('')  #insert path
A_peri = optimal_params[:,1]

rec_NMDA= pd.read_excel('',  #insert path
                        header=None)

rec_GABA= pd.read_excel('',  #insert path
                        header=None)
rec_NMDA = rec_NMDA.to_numpy()
rec_GABA = rec_GABA.to_numpy()


peri_rois = np.load('')  #insert path
peri_rois = peri_rois[:-1,:] 
N_rois, N_subj = np.shape(peri_rois)

#Get cortical indices of perilesional areas
cortical_peri_idx = list()

for i in range(N_subj):
    peri_rois_i = peri_rois[:,i]
    peri_idx = np.where(peri_rois_i == 1)[0]
    peri_idx_cortex = [x for x in peri_idx if x < 200]
    cortical_peri_idx.append(peri_idx_cortex)


#Get average GABA and NMDA scores of perilesional cortical areas
nmda_peri = np.zeros(N_subj)
GABA_peri = np.zeros(N_subj) 


for i in range(N_subj):
    #Get individual perilesional cortical indices
    peri_i = cortical_peri_idx[i]
    
    if peri_i != []:
        
        #Get NMDA scores
        nmda_peri[i] = np.mean(rec_NMDA[0,peri_i])
        GABA_peri[i] = np.mean(rec_GABA[0,peri_i])

    else:
        nmda_peri[i] = np.nan
        GABA_peri[i] = np.nan

# =============================================================================
# Now correlate the GABA and NMDA perilesional values with the excitability 
# =============================================================================

fontsize1 = 8
fontsize2 = 6
scatter_size= 4

figsize=(3.5,2.7)
dpi = 600

# NMDA Receptor Density ----------------------------------
non_nan_idx = ~np.isnan(nmda_peri)

# Plot figure
fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
ax.spines['right'].set_visible(False)
ax.spines['top'].set_visible(False)
r_value, p_value = stats.spearmanr(A_peri[non_nan_idx], nmda_peri[non_nan_idx])
sns.regplot(
    x=A_peri[non_nan_idx],
    y=nmda_peri[non_nan_idx],
    ax=ax, 
    scatter_kws={"s": scatter_size},  
    line_kws={"color": "tab:blue"}, 
    ci = 95
)

plt.yticks(fontsize=fontsize2)
plt.xticks(fontsize=fontsize2)
plt.ylabel('Perilesional NMDA Receptor Density', fontsize=fontsize1)
plt.xlabel('Peri Exc. T1', fontsize=fontsize1)

plt.figtext(
    0.9, -0.1,
    f"N: {len(nmda_peri[non_nan_idx])} | Spearman's r={r_value:.2f}, p={p_value:.3f}",
    ha='right', va='bottom',
    fontsize=fontsize2,
    bbox=dict(boxstyle="square", fc='none', ec="grey", lw=0.1)
)

if save_result:
    for fmt in ("pdf", "svg"):
        plt.savefig(
            data_root +  f'Aexc_NMDA_Receptor_Density_Pet.{fmt}',
            dpi=600,           
            bbox_inches="tight",
            transparent=True
        )
        
plt.show()



#GABA-A Receptor Density   ----------------------------------

non_nan_idx = ~np.isnan(GABA_peri)    

# Plot figure
fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
ax.spines['right'].set_visible(False)
ax.spines['top'].set_visible(False)

r_value, p_value = stats.spearmanr(A_peri[non_nan_idx], GABA_peri[non_nan_idx])
sns.regplot(
    x=A_peri[non_nan_idx],
    y=GABA_peri[non_nan_idx],
    ax=ax,  
    scatter_kws={"s": scatter_size}, 
    line_kws={"color": "tab:blue"},  
    ci = 95  
)

plt.yticks(fontsize=fontsize2)
plt.xticks(fontsize=fontsize2)
plt.ylabel('Perilesional GABA-A Receptor Density', fontsize=fontsize1)
plt.xlabel('Peri Exc. T1', fontsize=fontsize1)

plt.figtext(
    0.9, -0.1,
    f"N: {len(GABA_peri[non_nan_idx])} | Spearman's r={r_value:.2f}, p={p_value:.3f}",
    ha='right', va='bottom',
    fontsize=fontsize2,
    bbox=dict(boxstyle="square", fc='none', ec="grey", lw=0.1)
)

if save_result:
    for fmt in ("pdf", "svg"):
        plt.savefig(
            data_root +  f'Aexc_GABA_Receptor_Density_Pet.{fmt}',
            dpi=600,           
            bbox_inches="tight",
            transparent=True
        )

plt.show()

