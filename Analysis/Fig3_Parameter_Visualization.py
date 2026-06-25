#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: julianschulte

Visualizes PSO-optimized DMF model parameters (A_nonconn, A_peri, G).

Produces three pairwise scatter plots with Spearman correlation annotations
(A_peri vs. A_nonconn, A_peri vs. G, A_nonconn vs. G with regression line),
and a per-patient bar chart of relative perilesional excitability (A_peri / A_nonconn).
Patients without a discernible perilesional area are excluded from peri-indexed plots.
"""

import numpy as np
import matplotlib.pyplot as plt 
import seaborn as sns
from scipy import stats


#Settings 
save_result = False
data_root = '' #insert path
print(f'Save results: {save_result}\n')

#Import data
optimal_params = np.load('') #insert path
non_peri_idx = np.load('')   #insert path
existing_peri_indices  = [x for x in range(96) if x not in non_peri_idx]

A_nonconn = optimal_params[:,0]
A_conn = optimal_params[:,1]
G = optimal_params[:,2]


#Settings
fontsize1 = 8
fontsize2 = 6
scatter_size= 4

figsize=(3.5,2.7)

dpi = 600



#A_conn, A_nonconn ----------------------------------
fig, ax = plt.subplots(figsize=figsize, dpi=600)
ax.spines['right'].set_visible(False)
ax.spines['top'].set_visible(False)
r_value, p_value = stats.spearmanr(A_conn[existing_peri_indices], A_nonconn[existing_peri_indices])
plt.figtext(0.9, -0.1, f"N: {len(A_conn[existing_peri_indices])} | Spearman's r={r_value:.2f}, p={p_value:.2f}", ha='right', va='bottom', 
             fontsize =fontsize2,bbox=dict(boxstyle="square", fc='none', ec="grey", lw=0.1) )
ax.scatter(A_conn[existing_peri_indices], A_nonconn[existing_peri_indices], s=scatter_size)
plt.yticks(fontsize=fontsize2)
plt.xticks(fontsize=fontsize2)
plt.ylim([0.95,1.05])
plt.ylabel('Noperi Exc. T1', fontsize=fontsize1)
plt.xlabel('Peri Exc. T1', fontsize=fontsize1)
if save_result:
    for fmt in ("pdf", "svg"):
        plt.savefig(
            data_root +  f'2d_Aexc_conn_Aexc_nonconn.{fmt}',
            dpi=600,            
            bbox_inches="tight",
            transparent=True
        )
plt.show()


#A_conn, G ----------------------------------
fig, ax = plt.subplots(figsize=figsize, dpi=600)
ax.spines['right'].set_visible(False)
ax.spines['top'].set_visible(False)
r_value, p_value = stats.spearmanr(A_conn[existing_peri_indices], G[existing_peri_indices])
plt.figtext(0.9, -0.1, f"N: {len(A_conn[existing_peri_indices])} | Spearman's r={r_value:.2f}, p={p_value:.2f}", ha='right', va='bottom', 
             fontsize =fontsize2,bbox=dict(boxstyle="square", fc='none', ec="grey", lw=0.1) )
ax.scatter(A_conn[existing_peri_indices], G[existing_peri_indices], s=scatter_size)
plt.yticks(fontsize=fontsize2)
plt.xticks(fontsize=fontsize2)
plt.ylabel('Global Coupling T1', fontsize=fontsize1)
plt.xlabel('Peri Exc. T1', fontsize=fontsize1)
if save_result:
    for fmt in ("pdf", "svg"):
        plt.savefig(
            data_root +  f'2d_G_Aexc_conn.{fmt}',
            dpi=600,           
            bbox_inches="tight",
            transparent=True
        )

plt.show()



#A_nonconn, G ----------------------------------
fig, ax = plt.subplots(figsize=figsize, dpi=600)
ax.spines['right'].set_visible(False)
ax.spines['top'].set_visible(False)
r_value, p_value = stats.spearmanr(G, A_nonconn)
plt.figtext(0.9, -0.1, f"N: {len(G)} | Spearman's r={r_value:.2f}, p<{p_value:.3f}", ha='right', va='bottom', 
             fontsize =fontsize2,bbox=dict(boxstyle="square", fc='none', ec="grey", lw=0.1) )
scatter = ax.scatter(A_nonconn, G, s=scatter_size)
sns.regplot(
    x=A_nonconn,
    y=G,
    ax=ax,
    scatter_kws={"s": scatter_size},
    line_kws={"color": "tab:blue"},
    ci=95
)
plt.yticks(fontsize=fontsize2)
plt.xticks(fontsize=fontsize2)
plt.ylabel('Global Coupling T1', fontsize=fontsize1)
plt.xlabel('Noperi Exc. T1', fontsize=fontsize1)
if save_result:
    for fmt in ("pdf", "svg"):
        plt.savefig(
            data_root +  f'2d_G_Aexc_nonconn.{fmt}',
            dpi=600,            
            bbox_inches="tight",
            transparent=True
        )




# =============================================================================
# Plot  Aexc excitation ratio 
# =============================================================================

Aexc_ratio = A_conn[existing_peri_indices] / (A_nonconn[existing_peri_indices])
excess_Aexc_ratio = Aexc_ratio-1
Aexc_ratio_positive = [x if x >0 else 0 for x in excess_Aexc_ratio]
Aexc_ratio_negative = [x if x <0 else 0 for x in excess_Aexc_ratio]

indices = np.arange(1,1+len(A_conn[existing_peri_indices]),1)
bar_width = 0.2

# Plotting
fig, ax = plt.subplots(figsize=(7,2.7),dpi=600)
ax.spines['right'].set_visible(False)
ax.spines['top'].set_visible(False)

ax.bar(indices, Aexc_ratio_positive, bar_width,  color='tab:green',label='Hyperexcitable',alpha=0.5)
ax.bar(indices, Aexc_ratio_negative, bar_width,  color='tab:red',label='Hypoexcitable',alpha=0.5)


ax.set_xticks(indices[::9])
ax.set_xticklabels(np.arange(1,len(indices)+1)[::9],fontsize=fontsize2-1,rotation=75)
ax.set_xlabel('Patient',fontsize=fontsize2)
ax.set_ylabel('Relative Perilesional Excitability',fontsize=fontsize2)
ax.legend(fontsize=fontsize2,loc='upper right', bbox_to_anchor=(1, 1.1))
plt.yticks(fontsize=fontsize2) 
plt.tight_layout()

if save_result:
    for fmt in ("pdf", "svg"):
        plt.savefig(
            data_root +  f'Perilesional_excitability.{fmt}',
            dpi=600,            
            bbox_inches="tight",
            transparent=True
        )
plt.show()

