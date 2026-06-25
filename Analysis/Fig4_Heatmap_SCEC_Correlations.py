#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: julianschulte

Correlates perilesional A_peri (PSO-optimized DMF excitability) with structural
and connectivity features of the perilesional zone: lesion volume, number of
perilesional ROIs, within-perilesional SC damage, perilesional-to-non-perilesional
SC damage, within-perilesional EC, and perilesional-to-non-perilesional EC.
Spearman correlations are computed per feature (FDR-corrected p-values are printed), and results
are visualized as an annotated heatmap.
"""

#Libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import scipy.stats as stats
import statsmodels.stats.multitest as smm
import seaborn as sns

#Settings 
save_results = False 
outroot = '' #insert path

#Load Data 
optimal_params = np.load('') #insert path
A_conn = optimal_params[:,1]

#Load non_peri_idx 
non_peri_idx = np.load('') #insert path
existing_peri_indices  = [x for x in range(96) if x not in non_peri_idx]

lesion_details = pd.read_csv('') #insert path
volume = lesion_details['Lesion Volume (in voxels of 2x2x2mm)']
volume_np = volume.to_numpy()

sc = np.load('')    #insert path
masks = np.load('') #insert path
masks = masks/100

ec_masked =  np.load('') #insert path
n_part, N ,N = np.shape(ec_masked)

roi_type = np.load('') #insert path
roi_type = roi_type[:-1,:] 



#Get values 
peri_ec = np.zeros(n_part)
peri_ec_within = np.zeros(n_part)
peri_ec_connected_to_peri = np.zeros(n_part)

SC_damage_total_peri = np.zeros(n_part)
SC_damage_within_peri = np.zeros(n_part)
SC_damage_within_peri_tonoperi = np.zeros(n_part)

n_perilesional_ROIs = np.zeros(n_part)

for i, ec_i in enumerate(ec_masked):
    
    #Get lesioned sc and total sc damage
    sc_i = sc * masks[i]
    sc_i_damage = sc - sc_i #Matrix indicating link damage


    #Get indices of perilesional areas
    roi_type_i = roi_type[:,i]
    peri_idx = np.where(roi_type_i==1)[0]
    n_perilesional_ROIs[i] = len(peri_idx)
    noperi_idx = [x for x in range(N) if x not in peri_idx]
    
    
    #Get EC/ SC peri within
    if len(peri_idx) > 1:   # We need at least 2 nodes 
        
        #Peri EC within 
        ec_within = ec_i[peri_idx]
        ec_within = ec_within[:,peri_idx]
        
        sc_within = sc_i_damage[peri_idx]
        sc_within = sc_within[:,peri_idx]
        
        if np.sum(ec_within) > 0:                    
            peri_ec_within[i] = np.sum(ec_within) 
        else: 
            peri_ec_within[i] = 0
            
        if np.sum(sc_within) > 0:                    
            triu_idx = np.triu_indices(len(sc_within),1) #disable for asymmetric SC
            SC_damage_within_peri[i] = np.sum(sc_within[triu_idx]) 
        else: 
            SC_damage_within_peri[i] =  0
        
    else:
        peri_ec_within[i] = np.nan
        SC_damage_within_peri[i] =  np.nan
    
    
    #Get peri EC to other ROIs
    if len(peri_idx) > 0:        # We need at least 1 node

        #EC
        ec_toothers = ec_i[peri_idx]
        ec_toothers = ec_toothers[:,noperi_idx]
        
        ec_toothers1 =  ec_i[noperi_idx]
        ec_toothers1 = ec_toothers1[:,peri_idx]
    
        peri_ec_connected_to_peri[i] = np.sum(ec_toothers) + np.sum(ec_toothers1)
        
        
        #SC
        sc_toothers = sc_i_damage[peri_idx]
        sc_toothers = sc_toothers[:,noperi_idx]
        
        # sc_toothers1 =  sc_i_damage[noperi_idx] #enable for asymmetric SC
        # sc_toothers1 = sc_toothers1[:,peri_idx]
        
        SC_damage_within_peri_tonoperi[i] = np.sum(sc_toothers) #+ np.sum(sc_toothers1)
        
        
    else:
        peri_ec_connected_to_peri[i] = np.nan
        SC_damage_within_peri_tonoperi[i] = np.nan



for i in range(n_part):
    peri_ec_within_value = np.nan_to_num(peri_ec_within[i], nan=0)
    peri_ec[i] = peri_ec_within_value + peri_ec_connected_to_peri[i]
    
    peri_sc_within_value = np.nan_to_num(SC_damage_within_peri[i], nan=0)
    SC_damage_total_peri[i] = peri_sc_within_value + SC_damage_within_peri_tonoperi[i]



# =============================================================================
# Structural features
# =============================================================================

#Get rid of indices without perilesional ROIs
volume_np = volume_np[existing_peri_indices]
n_perilesional_ROIs = n_perilesional_ROIs[existing_peri_indices]

SC_damage_total_peri = SC_damage_total_peri[existing_peri_indices]
SC_damage_within_peri = SC_damage_within_peri[existing_peri_indices]
SC_damage_within_peri_tonoperi = SC_damage_within_peri_tonoperi[existing_peri_indices]


peri_ec = peri_ec[existing_peri_indices]
peri_ec_within = peri_ec_within[existing_peri_indices]
peri_ec_connected_to_peri = peri_ec_connected_to_peri[existing_peri_indices]

A_conn = A_conn[existing_peri_indices]


struct_features = [volume_np,n_perilesional_ROIs,
                  SC_damage_within_peri,SC_damage_within_peri_tonoperi,
                  peri_ec_within,peri_ec_connected_to_peri]


# Initialize arrays to store results
correlations = []
p_values = []


# Perform correlation tests
for feature in struct_features:
    
    # Exclude NaN values
    valid_indices = ~np.isnan(feature) 
    valid_feature = feature[valid_indices]
    valid_A_conn = A_conn[valid_indices]
    
    # Perform Spearman correlation 
    corr, p_value = stats.spearmanr(valid_feature, valid_A_conn)
    
    correlations.append(corr)
    p_values.append(p_value)
    

# Convert to numpy arrays
correlations = np.array(correlations)
p_values = np.array(p_values)

# Correct p-values using FDR
_, p_values_corrected, _, _ = smm.multipletests(p_values, alpha=0.05, method='fdr_bh')



# =============================================================================
# Plot results 
# =============================================================================

fontsize1 = 8
fontsize2 = 6
linewidth = 0.4
scatter_size= 4
alpha = 0.5
figsize=(3.5,2.7)



# Create a DataFrame for the heatmap
data = {
    'Feature': ['Lesion Volume', 'No. peri. ROIs', 'Within peri. SC Damage', 
                'Peri. to noperi. SC Damage ', 'Within peri. EC', 'Peri. to noperi. EC'],
    'Correlation': correlations,
    'P-Value': p_values,
    #'Corrected P-Value': p_values_corrected
}
df = pd.DataFrame(data)




plt.figure(figsize=figsize,dpi=600)
sns.set_context("paper", font_scale=0.6)
sns.heatmap(df.set_index('Feature'), annot=True, cmap='coolwarm',cbar=True,annot_kws={"size": 6})
# plt.title('Correlation, P-Values, and Corrected P-Values Heatmap')
plt.tight_layout()

    
if save_results:
    for fmt in ("pdf", "svg"):
        plt.savefig(
            outroot +  f'Aconn_SC_Features.{fmt}',
            dpi=600,           
            bbox_inches="tight",
            transparent=True
        )
plt.show()



# =============================================================================
# Get corrected p-values
# =============================================================================

# Correct p-values using FDR
_, p_values_corrected, _, _ = smm.multipletests(p_values, alpha=0.05, method='fdr_bh')
print(f'The FDR corrected p-values are: {p_values_corrected}')




