#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: julianschulte

Multivariate OLS regression predicting motor recovery from model parameters.

Predicts motor outcome at T3 from perilesional excitatory coupling (A_peri),
baseline motor score (T1), 5 PCA components of nodal damage (~65% variance),
and lesion characteristics (etiology, expert localization) as covariates.
Patients without a discernible perilesional area and those missing T1/T3
motor scores are excluded; selected high-VIF/irrelevant variables are dropped
a priori. Categorical predictors are dummy-coded.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy import stats
from statsmodels.stats.multitest import multipletests


#Settings 
save_result = False
outroot = '' #Define data outroot
print(f'Save results: {save_result}\n')


#Import data
optimal_params = np.load('' ) #Load optimal params
A_peri = optimal_params[:,1]
motor_t1_t2_t3 = np.load('')
motor_T3 = motor_t1_t2_t3[2,:]   #Load motor scores T3
motor_T1  = motor_t1_t2_t3[0,:]  #Load motor scores T1
lesion_details = pd.read_csv('') #Load lesion details
pca_nodal_damage = np.load('')   #Load PCA nodal damage scores 
non_peri_idx = np.load('')       #Load indices of patients without a discernible perilesional area


#Create & concatenate dfs
df = lesion_details.copy()
df['A_conn'] = A_peri 
df['motor_T3'] = motor_T3
df['motor_T1'] = motor_T1
for i in range(pca_nodal_damage.shape[-1]):
    str_i = 'PCA_nodal_'+str(i)
    df[str_i] = pca_nodal_damage[:,i]


# =============================================================================
# Perform Linear regression
# =============================================================================

# Predict Motor Improvements --------------------------------------------------

#Exclude NAs of motor and nonperi indices 
df_motor = df.copy()
df_motor = df_motor.drop(non_peri_idx)
df_motor = df_motor.dropna(subset=['motor_T3'])
df_motor = df_motor.dropna(subset=['motor_T1'])


#Exclude non relevant variables 
columns_to_drop = ['Periventricular white matter disease rating','Lacunae', 
                    'Cortical Gmmask', 'Subcortical Gmmask', 'White matter mask',
                    'Lesion Volume (in voxels of 2x2x2mm)' #Exclude Lesion Volume due to high VIF
                    ]
df_motor = df_motor.drop(columns=columns_to_drop)


#Determine dummy variables
df_motor = pd.get_dummies(df_motor, columns=['Lesion Etiology', 'Expert localization'], drop_first=True)
dummy_columns_1 = [col for col in df_motor.columns if 'Expert' in col]
dummy_columns_2 = [col for col in df_motor.columns if 'Lesion Etiology_Ischemic' in col]
df_motor[dummy_columns_1] = df_motor[dummy_columns_1].astype(int)
df_motor[dummy_columns_2] = df_motor[dummy_columns_2].astype(int)

#Define X and y
X = df_motor[[col for col in df_motor.columns if col not in ['motor_T3']]]
X = sm.add_constant(X)  
y = df_motor['motor_T3']

#Fit the model
model = sm.OLS(y, X).fit()
print(model.summary()) #Print the summary


# Apply False Discovery Rate (FDR) correction using the Benjamini-Hochberg method
pvalues = model.pvalues
reject, pvals_corrected, _, _ =  multipletests(pvalues, method='fdr_bh')

results_corrected = pd.DataFrame({ # Create a DataFrame to display the results
    'Variable': X.columns,
    'P-value': pvalues,
    'Corrected P-value': pvals_corrected,
    'Reject Null Hypothesis': reject
})
print(results_corrected)


# =============================================================================
# Check assumptions of final model
# =============================================================================

# Prediction
predictions = model.predict(X)

# Residuals
residuals = model.resid


#Settings
fontsize1 = 8
fontsize2 = 6
linewidth = 0.4

alpha = 0.5

# Linearity

# Scatter plot of predicted values vs residuals
print("\n Check Linearity")
fig, ax = plt.subplots(figsize=((3.5*2)*(1/3) ,2.7), dpi=600)
ax.spines['right'].set_visible(False)
ax.spines['top'].set_visible(False)

ax.scatter(predictions, y,s=3)
ax.plot([-1, 1.4],[-1, 1.4],c='tab:red',alpha=0.7,linewidth=linewidth)
plt.xlabel('Predicted Motor Score T3', fontsize=fontsize1)
plt.ylabel('Empirical Motor Score T3', fontsize=fontsize1)
plt.title('Regression Model (OLS)', fontsize=fontsize1)

plt.yticks(fontsize=fontsize2)
plt.xticks(fontsize=fontsize2)
plt.tight_layout()
if save_result:
    for fmt in ("pdf", "svg"):
        plt.savefig(
            outroot +  f'Motor_regression_prediction_T3_PCA.{fmt}',
            dpi=600,            
            bbox_inches="tight",
            transparent=True
        )
plt.show()


plt.figure()
plt.scatter(predictions, residuals)
plt.xlabel('Predicted Values')
plt.ylabel('Residuals')
plt.axhline(y=0, color='r', linestyle='--')
plt.title('Residuals vs Predicted Values')
plt.show()


# Homoscedasticity - Breusch-Pagan test
_, bp_pvalue, _, _ = sm.stats.diagnostic.het_breuschpagan(residuals, X)
print("\n Check if Homoscedasticity is present")
print("Breusch-Pagan test p-value:", bp_pvalue)


# Normality of errors
print("\n Check normality of errors")

# Q-Q plot
fig = sm.qqplot(residuals, line='45', fit=True)
plt.title('Q-Q Plot: Inspect normality of errors')
plt.show()

# Shapiro-Wilk test
print("Shapiro-Wilk test:", stats.shapiro(residuals))
print("Null Hypothesis: Sample - here the errors - has been generated from a normal distribution")


# Variance Inflation Factor (VIF)
print("\n Check no multicollinearity among predictors")
vif_data = pd.DataFrame()
vif_data["feature"] = X.columns
vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(len(X.columns))]
print(vif_data)
print("VIF of over 4 should be looked at/ VIF > 10 --> indicate strong multicollinearity")


### Report standardized betas ------------------------------------------------
print('\n\n\n\n\n----------------------------------------------------------------------------')
print(f'Lastly I report the standardized betas')
print('\n\n')

# Separate out the constant
if 'const' in X.columns:
    X_constant = X[['const']]
    X_no_constant = X.drop(columns=['const'])
else:
    X_constant = None
    X_no_constant = X

# Identify dummy variables
dummy_columns = X_no_constant.columns[X_no_constant.nunique() == 2]  # assuming binary dummies have 2 unique values
X_dummies = X_no_constant[dummy_columns]

# Identify continuous columns
continuous_columns = X_no_constant.columns.difference(dummy_columns)
X_continuous = X_no_constant[continuous_columns]

# Standardize only the continuous variables
X_continuous_standardized = (X_continuous - X_continuous.mean()) / X_continuous.std()

# Combine standardized continuous variables, dummy variables, and the constant
X_standardized = pd.concat([X_continuous_standardized, X_dummies], axis=1)
if X_constant is not None:
    X_standardized = pd.concat([X_constant, X_standardized], axis=1)


# Fit the model with standardized data
model_standardized = sm.OLS(y, X_standardized).fit()
print(model_standardized.summary())
print('\n!!!#### This is the model with standardized coefficients for continuous variables only ###############')


#Visualize coefficients
coefficients = model_standardized.params.drop('const', errors='ignore')  # Exclude the constant if present
first_N_predictors = coefficients.index[:7]  
dummy_columns = coefficients.index[coefficients.index.isin(X_standardized.columns[X_standardized.nunique() == 2])]  # Dummy variables

# Create color scheme: blue for first N predictors, grey for dummies
bar_colors = ['blue' if col in first_N_predictors else 'grey' for col in coefficients.index]

# Plot coefficients
plt.figure(figsize=(10, 6), dpi=300)
coefficients.plot(kind='bar', color=bar_colors, alpha=0.8, edgecolor='grey')

# plt.title('Regression - Predicting Motor Scores T3')
plt.ylabel('Standardized Coefficient Values')
plt.axhline(0, color='black', linewidth=0.8, linestyle='--')  # Reference line at 0

# Remove upper and upper-right spines
ax = plt.gca()  # Get the current axes
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Manually set x-axis labels
custom_labels = ['Peri Exc. T1', 'PCA 0 - Nodal Link Damage','PCA 1 - Nodal Link Damage','PCA 2 - Nodal Link Damage','PCA 3 - Nodal Link Damage','PCA 4 - Nodal Link Damage',
                  'Motor Score T1', 'Ischemic Stroke', 'Expert Localization Cerebellum',
                  'Expert Localization Cortical','Expert Localization Cortico-Subcortical',
                  'Expert Localization Other','Expert Localization Subcortical',
                  'Expert Localization White Matter Only']  # Use the index of coefficients as labels
plt.xticks(ticks=range(len(custom_labels)), labels=custom_labels, rotation=45, ha='right')

# Adjust layout and show plot
plt.tight_layout()
if save_result:
    plt.savefig(outroot+'MotorT3_Standardised_coefficients.pdf')
plt.show()




# Plot significant continous coefficients -------------------------------------
bar_colors = 'lightskyblue'
sig_predictors = ['A_conn', 'motor_T1']
coef_sig = coefficients[sig_predictors]

# Reverse the order of the coefficients and the labels
coef_sig = coef_sig[::-1]
custom_labels = ['Peri Exc. T1', 'Motor Score T1'][::-1]

plt.figure(figsize=(3.5, 2.7), dpi=600)
coef_sig.plot(kind='barh', color=bar_colors, alpha=0.9,edgecolor='lavender')

# plt.title('Regression - Predicting Motor Scores T3')
plt.xlabel('Standardized Coefficient Values', fontsize=fontsize1)
# plt.axline(0, color='black', linewidth=0.8, linestyle='--')  # Reference line at 0

# Remove upper and upper-right spines
ax = plt.gca()  # Get the current axes
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Manually set y-axis labels
plt.yticks(ticks=range(len(custom_labels)), labels=custom_labels, rotation=45, ha='right', fontsize=fontsize1)
plt.xticks(fontsize=fontsize2)
plt.tight_layout()
# Adjust layout and show plot

if save_result:
    for fmt in ("pdf", "svg"):
        plt.savefig(
            outroot +  f'MotorT3_Standardised_coefficients_sig.{fmt}',
            dpi=600,            
            bbox_inches="tight",
            transparent=True
        )
plt.tight_layout()
plt.show()








