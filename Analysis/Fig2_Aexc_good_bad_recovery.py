#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

@author: julianschulte

Compare optimal model parameters between patient subgroups.

Loads PSO-optimized DMF model parameter perilesional excitability
(A_peri) and compares it between motor-recovery subgroups (good vs. bad
recovery at T1), after excluding patients without a discernible perilesional
area. Group differences are assessed and visualized as combined
violin/box/scatter plots, optionally saved to disk.
"""


import numpy as np 
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind, mannwhitneyu, shapiro, levene


def perform_statistical_test(data_1, data_2):
    data_1 = np.asarray(data_1)
    data_2 = np.asarray(data_2)

    # Normality of each group (Shapiro-Wilk)
    _, p_norm_1 = shapiro(data_1)
    _, p_norm_2 = shapiro(data_2)

    # Equality of variances (Levene)
    _, p_variance = levene(data_1, data_2)

    both_normal = (p_norm_1 > 0.05) and (p_norm_2 > 0.05)

    if both_normal and p_variance > 0.05:
        stat, p_val = ttest_ind(data_1, data_2, equal_var=True)
        test_name = "Student's t-test (equal variance)"
    elif both_normal:                       # normal but unequal variance
        stat, p_val = ttest_ind(data_1, data_2, equal_var=False)
        test_name = "Welch's t-test (unequal variance)"
    else:                                   # at least one group non-normal
        stat, p_val = mannwhitneyu(data_1, data_2, alternative='two-sided')
        test_name = "Mann-Whitney U test"

    print(f'{test_name}, p = {p_val:.3e}')
    return test_name, stat, p_val


#Settings
outroot = '' #Define data outroot
inroot = ''#Define data inroot
save_results = False
print(f'Saving results: {save_results}')

#Params
optimal_params = np.load('') #Load optimal parameters
A_peri = optimal_params[:,1]
non_peri_idx = np.load('') #Load indices of patients without a discernible perilesional area


#Severe/Non-severe
idxgood_mot_T31_c = np.load(inroot + 'idxgood_mot_T31.npy')
idxbad_mot_T31_c  = np.load(inroot + 'idxbad_mot_T31.npy')


#Visualize the data ------------------------------------------------------

#Plotting settings
fontsize1 = 7
fontsize2 = 5.5
figsize = ((3.5*2)*(1/3), 2.7)
dpi = 600

boxplot_on = True
gray_color = "dimgrey"
outlier_marker_size = 1


colors = [
    'violet',  
    'darkcyan', 
]

data_name = ['Peri Exc. T1']


#Filter out patients with non-discernible perilesional areas
idxgood_mot_T31_c = [x for x in idxgood_mot_T31_c if x not in non_peri_idx]
idxbad_mot_T31_c = [x for x in idxbad_mot_T31_c if x not in non_peri_idx]
    
values_list = [idxbad_mot_T31_c,idxgood_mot_T31_c]


print(f'Performing statistical tests for {data_name}')
test_name, stat, p_val = perform_statistical_test(A_peri[idxgood_mot_T31_c], A_peri[idxbad_mot_T31_c])
print(f'Test used: {test_name}; statistic = {stat:.3f}; p-value = {p_val:.3f}')
print(f'N Good = {len(A_peri[idxgood_mot_T31_c])}; N Bad = {len(A_peri[idxbad_mot_T31_c])}')
print(f'For {data_name[0]} - Good Recovery N: {len(A_peri[idxgood_mot_T31_c])} the mean is {A_peri[idxgood_mot_T31_c].mean():.3f}/ median is {np.median(A_peri[idxgood_mot_T31_c]):.3f}  and std : {A_peri[idxgood_mot_T31_c].std():.3f}')
print(f'For {data_name[0]} - Bad Recovery N: {len(A_peri[idxbad_mot_T31_c])} the mean is {A_peri[idxbad_mot_T31_c].mean():.3f}/ median is {np.median(A_peri[idxbad_mot_T31_c]):.3f}  and std : {A_peri[idxbad_mot_T31_c].std():.3f}\n')



fig, ax = plt.subplots(figsize=figsize,dpi=dpi)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)


for j, values_list_i in enumerate(values_list):

    #Scatter
    y = A_peri[values_list_i]
    x = np.full(len(values_list_i), j )
    

    #Plot violinplot
    violin = ax.violinplot(y,positions=[j],showmeans=False,showextrema=False)
    if boxplot_on: 
        box = ax.boxplot(y,positions=[j],  boxprops={'color': gray_color}, whiskerprops={'color': gray_color}, medianprops={'color': gray_color},
                         capprops={'color': gray_color} ,flierprops={'markerfacecolor': gray_color, 'markeredgecolor': gray_color, 'markersize': outlier_marker_size})
    for pc in violin["bodies"]:
        pc.set_facecolor(colors[j])
        pc.set_edgecolor(colors[j])
        pc.set_alpha(0.25)
    #Plot scatter
    ax.scatter(x, y, color = colors[j], s=2, alpha=0.5) 
    

ax.set_ylabel(data_name[0],fontsize=fontsize1)
plt.rcParams.update({'font.size': 10})
plt.yticks(fontsize=fontsize2)
plt.xticks(fontsize=fontsize2,rotation = 45)
plt.tight_layout()

if save_results:
    for fmt in ("pdf", "svg"):
        plt.savefig(
            outroot +  f'Motor_recovery_{data_name[0]}_violinplot.{fmt}',
            dpi=600,           
            bbox_inches="tight",
            transparent=True
        )
plt.show()



 
