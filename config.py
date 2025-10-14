import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats

from itertools import combinations
from scipy.stats import chi2_contingency
import os

folder_name='Plots'
if not os.path.exists(folder_name):
    os.mkdir(folder_name)

plot_dir= '/home/ajai-krishna/Nbs_data/Plots'



def cramers_v(x, y):
    """
    Calculate Cramér's V statistic for categorical-categorical association.
    Returns value between 0 (no association) and 1 (perfect association)
    """
    confusion_matrix = pd.crosstab(x, y)
    chi2 = chi2_contingency(confusion_matrix)[0]
    n = confusion_matrix.sum().sum()
    phi2 = chi2 / n
    r, k = confusion_matrix.shape
    
    # Bias correction
    phi2corr = max(0, phi2 - ((k-1)*(r-1))/(n-1))
    rcorr = r - ((r-1)**2)/(n-1)
    kcorr = k - ((k-1)**2)/(n-1)
    
    return np.sqrt(phi2corr / min((kcorr-1), (rcorr-1)))

def calculate_association_matrix(df, method='cramers_v'):
    """Calculate association matrix for all categorical columns"""
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    # Initialize matrix
    matrix = pd.DataFrame(np.zeros((len(categorical_cols), len(categorical_cols))),
                         index=categorical_cols, columns=categorical_cols)
    
    # Calculate associations
    for col1, col2 in combinations(categorical_cols, 2):
        try:
            if method == 'cramers_v':
                value = cramers_v(df[col1].dropna(), df[col2].dropna())
            matrix.loc[col1, col2] = value
            matrix.loc[col2, col1] = value
        except:
            matrix.loc[col1, col2] = 0
            matrix.loc[col2, col1] = 0
    
    # Fill diagonal with 1
    np.fill_diagonal(matrix.values, 1.0)
    return matrix


def plot_cramers_v_heatmap(df,name_of_heatmap):
    """Plot heatmap of Cramér's V association matrix."""
    cramers_matrix = calculate_association_matrix(df)

    plt.figure(figsize=(16, 12))
    ax = sns.heatmap(cramers_matrix, annot=True, fmt='.2f', cmap='RdYlGn_r',
                     center=0.5, vmin=0, vmax=1, square=True, linewidths=0.5,
                     cbar_kws={'label': "Cramér's V", 'shrink': 0.8},
                     annot_kws={'fontsize': 8})
    
    ax.set_title("Cramér's V Matrix - Multicollinearity Detection\n(Red = High Collinearity)",
                 fontsize=12, fontweight='bold', pad=10)
    plt.xticks(rotation=90, ha='right', fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    file_name=os.path.join(plot_dir,f'{name_of_heatmap}.png')
    plt.savefig(file_name)
    plt.show()