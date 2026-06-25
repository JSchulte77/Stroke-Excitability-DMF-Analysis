# Perilesional Excitability in Stroke — Analysis Code

Code accompanying the preprint:  
**Acute perilesional excitability explains long-term motor recovery after stroke** — Schulte et al. (2026). bioRxiv. https://www.biorxiv.org/content/10.64898/2026.02.27.708269v1

---

## Overview

Analysis code for examining PSO-optimized Dynamic Mean Field (DMF) model parameters — perilesional excitability (A\_peri), non-perilesional excitability (A\_nonconn), and global coupling (G) — in relation to motor recovery after stroke. 

The DMF formulation followed [Deco et al. (2014)](https://doi.org/10.1523/JNEUROSCI.5068-13.2014) with linear FIC from [Herzog et al. (2024)](https://doi.org/10.1162/netn_a_00410).

---

## Repository Structure

```
└── Analysis/
    ├── Fig2_Aexc_good_bad_recovery.py               # A_peri comparison: good vs. bad motor recovery
    ├── Fig2_Multivariate_Motor_T3_PCA_regression.py  # OLS regression predicting motor outcome at T3
    ├── Fig3_Parameter_Visualization.py              # Pairwise parameter scatter plots & excitability ratio
    ├── Fig3_Heatmap.py                              # Parameter correlation heatmap (T3)
    ├── Fig4_Receptor_Densities_AexcPeri.py          # A_peri vs. NMDA / GABA-A receptor density
    └── Fig4_Heatmap_SCEC_Correlations.py            # A_peri vs. structural/EC perilesional features
```

---

## Usage

Each script in `Analysis/` is standalone. Insert the relevant file paths at the top of each script (marked with `#insert path`) and run directly.

---

## References

- Deco, G., Ponce-Alvarez, A., Hagmann, P., Romani, G. L., Mantini, D., & Corbetta, M. (2014). How local excitation–inhibition ratio impacts the whole brain dynamics. Journal of Neuroscience, 34(23), 7886-7898.

- Herzog, R., Mediano, P. A., Rosas, F. E., Luppi, A. I., Sanz-Perl, Y., Tagliazucchi, E., ... & Deco, G. (2024). Neural mass modeling for the masses: Democratizing access to whole-brain biophysical modeling with FastDMF. Network Neuroscience, 8(4), 1590-1612.
