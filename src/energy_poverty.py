"""
Energy Poverty Analysis
Statistical analysis of energy poverty trends across European countries
January 2025
"""

import os

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from scipy.stats import t, ttest_ind, ttest_rel, pearsonr
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, silhouette_score, confusion_matrix

os.makedirs('../results', exist_ok=True)

RANDOM_STATE = 100

"""
Step 1: Load and clean datasets
"""

electricity_prices = pd.read_csv('../data/electricity_prices.csv')
gas_prices = pd.read_csv('../data/gas_prices.csv')
population_warm = pd.read_csv('../data/population_warm.csv')
income_distribution = pd.read_csv('../data/income_distribution.csv')
share_renewable = pd.read_csv('../data/share_renewable_energy.csv')

# Helper to prepare datasets
def clean_dataset(df):
    """
    Standardize country names and filter datasets to relevant observations.
    """
    if 'geo' in df.columns:
        # Standardize country naming for Turkey
        df['geo'] = df['geo'].apply(lambda x: 'Turkey' if 'kiye' in x else x)
        # Remove Euro area aggregates to keep only country-level data
        df = df[~df['geo'].str.contains('Euro', case=False, na=False)]
    if 'indic_en' in df.columns:
        # Keep only medium-size household consumers
        df = df[df['indic_en'].str.contains('Medium size households', case=False, na=False)]
    if 'incgrp' in df.columns:
        # Use country-level totals (no breakdown by income group)
        df = df[df['incgrp'] == 'Total']
    return df

electricity_prices = clean_dataset(electricity_prices)
gas_prices = clean_dataset(gas_prices)
population_warm = clean_dataset(population_warm)
income_distribution = clean_dataset(income_distribution)
share_renewable = clean_dataset(share_renewable)

datasets = [
    (electricity_prices, 'Electricity Prices'),
    (gas_prices, 'Gas Prices'),
    (population_warm, 'Population Warm'),
    (income_distribution, 'Income Distribution'),
    (share_renewable, 'Share of Renewable Energy'),
]

"""
Step 2: Descriptive statistics and exploratory visualizations
"""

# Helper to print basic descriptive statistics for each dataset
def display_descriptive_stats(df, name):
    """
    Print summary statistics for a given dataset.
    """
    print(f'\nDataset: {name}')
    print('\nDescription:')
    print(df.describe())

for df, name in datasets:
    display_descriptive_stats(df, name)

# Visualization 1: Histogram of key variable of each dataset

num_datasets = len(datasets)
fig, axes = plt.subplots(nrows=num_datasets, ncols=1, figsize=(10, 5 * num_datasets))
for ax, (df, name) in zip(axes, datasets):
    if 'OBS_VALUE' in df.columns:
        sns.histplot(df['OBS_VALUE'].dropna(), bins=30, kde=True, ax=ax, color='blue')
        ax.set_title(f'Histogram of {name}', fontsize=16)
        ax.set_xlabel('OBS_VALUE', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)

plt.tight_layout()
plt.savefig('../results/energy_poverty_histograms.png', dpi=300, bbox_inches='tight')
plt.show()

# Visualization 2: Trend in average electricity and gas prices

# Average electricity and gas prices per year across countries
avg_elec_price = electricity_prices.groupby('TIME_PERIOD')['OBS_VALUE'].mean()
avg_gas_price = gas_prices.groupby('TIME_PERIOD')['OBS_VALUE'].mean()

price_data = pd.DataFrame({
    'Year': avg_elec_price.index,
    'Average Electricity Price': avg_elec_price.values,
    'Average Gas Price': avg_gas_price.values
})

# Normalize prices to a 0–1 scale for visual comparison
min_max_scaler = MinMaxScaler()
normalized_prices = price_data.copy()
normalized_prices[['Average Electricity Price', 'Average Gas Price']] = min_max_scaler.fit_transform(
    price_data[['Average Electricity Price', 'Average Gas Price']]
)

# Reshape to long format for Seaborn line plot
melted_prices = normalized_prices.melt(id_vars='Year', var_name='Metric', value_name='Normalized Value')

plt.figure(figsize=(12, 6))
sns.lineplot(
    data=melted_prices,
    x='Year',
    y='Normalized Value',
    hue='Metric',
    marker='o',
    palette=['blue', 'orange']
)
plt.title('Electricity and Gas Prices (Normalized) 2013-2024', fontsize=16)
plt.xlabel('Year', fontsize=12)
plt.ylabel('Normalized Value', fontsize=12)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig('../results/energy_prices_normalized.png', dpi=300, bbox_inches='tight')
plt.show()

# Visualization 3: Regional comparison of energy poverty (average 2003-2023)

# Average energy poverty rate per country
avg_percentage_per_country = (
    population_warm.groupby('geo')['OBS_VALUE'].mean().sort_values(ascending=False)
)
avg_percentage_df = avg_percentage_per_country.reset_index()

plt.figure(figsize=(14, 8))
sns.barplot(
    data=avg_percentage_df,
    x='OBS_VALUE',
    y='geo',
    palette='tab20',
    hue = 'geo'
)
plt.title('Regional Comparison of Energy Poverty (2003-2023)', fontsize=16)
plt.xlabel('Average Percentage (%)', fontsize=12)
plt.ylabel('Country', fontsize=12)
plt.tight_layout()
plt.savefig('../results/regional_comparison_energy_poverty.png', dpi=300, bbox_inches='tight')
plt.show()

# Visualization 4: Energy poverty trend (2003-2023)

# Average energy poverty rate per year across all countries
average_total_poverty = population_warm.groupby('TIME_PERIOD')['OBS_VALUE'].mean().reset_index()

plt.figure(figsize=(12, 6))
sns.lineplot(
    data=average_total_poverty,
    x='TIME_PERIOD',
    y='OBS_VALUE',
    color='blue',
    marker='o'
)

plt.title('Energy Poverty Trend (2003-2023)', fontsize=16)
plt.xlabel('Year', fontsize=12)
plt.ylabel('Energy Poverty Rate (%)', fontsize=12)
plt.xticks(ticks=average_total_poverty["TIME_PERIOD"], rotation=45)
plt.grid(True)
plt.tight_layout()
plt.savefig('../results/avg_energy_poverty_rate.png', dpi=300, bbox_inches='tight')
plt.show()

# Visualization 5: Comparison of energy prices and energy poverty trends

# Average share of population unable to heat homes per year
avg_population_warm = population_warm.groupby('TIME_PERIOD')['OBS_VALUE'].mean()

merged_data_viz5 = pd.DataFrame({
    'Year': avg_elec_price.index,
    'Average Electricity Price': avg_elec_price.values,
    'Average Gas Price': avg_gas_price.values,
    'Average Percentage Unable to Heat Homes': avg_population_warm.reindex(avg_elec_price.index).values
})

# Normalize prices and poverty rates to compare trends on the same scale
normalized_merged_data_viz5 = merged_data_viz5.copy()
normalized_merged_data_viz5[['Average Electricity Price', 'Average Gas Price', 'Average Percentage Unable to Heat Homes']] = min_max_scaler.fit_transform(
    merged_data_viz5[['Average Electricity Price', 'Average Gas Price', 'Average Percentage Unable to Heat Homes']]
)

# Reshape to long format for Seaborn line plot
melted_combined_data = normalized_merged_data_viz5.melt(id_vars='Year', var_name='Metric', value_name='Normalized Value')

plt.figure(figsize=(12, 6))
sns.lineplot(
    data=melted_combined_data,
    x='Year',
    y='Normalized Value',
    hue='Metric',
    marker='o',
    palette=['blue', 'orange', 'green']
)
plt.title('Energy Prices and Energy Poverty Trends (Normalized)', fontsize=16)
plt.xlabel('Year', fontsize=12)
plt.ylabel('Normalized Value', fontsize=12)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig('../results/energy_prices_poverty.png', dpi=300, bbox_inches='tight')
plt.show()

# Visualization 6: Regional comparison of income inequality (2003-2023)

# Average Gini coefficient (income inequality) per country over the full period
income_inequality_per_country = income_distribution.groupby('geo')['OBS_VALUE'].mean().sort_values(ascending=False).reset_index()

plt.figure(figsize=(14, 8))
sns.barplot(
    data=income_inequality_per_country,
    x='OBS_VALUE',
    y='geo',
    hue='geo',
    palette='tab20'
)
plt.title('Regional Comparison of Income Inequality 2003-2023 (Average Gini Coefficient)', fontsize=16)
plt.xlabel('Average Gini Coefficient', fontsize=12)
plt.ylabel('Country', fontsize=12)
plt.tight_layout()
plt.savefig('../results/regional_comparison_income_inequality.png', dpi=300, bbox_inches='tight')
plt.show()

# Visualization 7: Relationship between income inequality and energy poverty

# Align income inequality and energy poverty by country and year
merged_data_viz7 = pd.merge(
    income_distribution[['geo', 'TIME_PERIOD', 'OBS_VALUE']],
    population_warm[['geo', 'TIME_PERIOD', 'OBS_VALUE']],
    on=['geo', 'TIME_PERIOD'],
    suffixes=('_gini', '_energy_poverty')
)

plt.figure(figsize=(12, 8))
sns.scatterplot(
    data=merged_data_viz7,
    x='OBS_VALUE_gini',
    y='OBS_VALUE_energy_poverty', 
    hue='geo',
    palette='tab20',
    s=120
)
plt.title('Relationship Between Income Inequality and Energy Poverty', fontsize=16)
plt.xlabel('Gini Coefficient', fontsize=12)
plt.ylabel('Energy Poverty Rate (%)', fontsize=12)
plt.ylim(0, 100)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig('../results/income_inequality_energy_poverty.png', dpi=300, bbox_inches='tight')
plt.show()

# Visualization 8: Renewable energy share by country and year

# Pivot data to country (rows) x year (columns) for heatmap
heatmap_data = share_renewable.pivot(
    index="geo", columns="TIME_PERIOD", values="OBS_VALUE"
)

plt.figure(figsize=(14, 10))
sns.heatmap(
    heatmap_data,
    annot=True,
    fmt='.1f',
    cmap='YlGnBu',
    cbar_kws={'label': 'Renewable Energy Share (%)'}
)
plt.title('Renewable Energy Share by Country and Year', fontsize=16)
plt.xlabel('Year', fontsize=12)
plt.ylabel('Country', fontsize=12)
plt.tight_layout()
plt.savefig('../results/renewable_energy_share_heatmap.png', dpi=300, bbox_inches='tight')
plt.show()

# Visualization 9: Trend in average renewable energy share

# Average renewable energy share per year across countries
average_growth = share_renewable.groupby('TIME_PERIOD')['OBS_VALUE'].mean().reset_index()

plt.figure(figsize=(12, 6))
sns.lineplot(
    data=average_growth,
    x='TIME_PERIOD',
    y='OBS_VALUE',
    marker='o',
    color='green'
)
plt.title('Renewable Energy Share Trend (2004-2023)', fontsize=16)
plt.xlabel('Year', fontsize=12)
plt.ylabel('Average Renewable Energy Share (%)', fontsize=12)
plt.xticks(ticks=average_growth['TIME_PERIOD'], rotation=45)
plt.grid(True)
plt.tight_layout()
plt.savefig('../results/renewable_energy_share_trend.png', dpi=300, bbox_inches='tight')
plt.show()

# Visualization 10: Relationship between share of renewable energy and energy poverty

# Align renewable energy share and energy poverty by country and year
merged_data_viz10 = pd.merge(
    population_warm[['geo', 'TIME_PERIOD', 'OBS_VALUE']],
    share_renewable[['geo', 'TIME_PERIOD', 'OBS_VALUE']],
    on=['geo', 'TIME_PERIOD'],
    suffixes=('_energy_poverty', '_renewable_share')
)

plt.figure(figsize=(12, 8))
sns.scatterplot(
    data=merged_data_viz10,
    x='OBS_VALUE_renewable_share',
    y='OBS_VALUE_energy_poverty',
    hue='geo',
    palette='tab20',
    s=120 
)
plt.title('Relationship Between Share of Renewable Energy and Energy Poverty', fontsize=16)
plt.xlabel('Share of Renewable Energy (%)', fontsize=12)
plt.ylabel('Energy Poverty Rate (%)', fontsize=12)
plt.ylim(0, 100)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig('../results/renewable_energy_share_energy_poverty.png', dpi=300, bbox_inches='tight')
plt.show()

"""
Step 4: Statistical tests for the main hypotheses
"""

# Helper to visualize the null distribution and test statistic
def plot_null_distribution(t_stat, p_value, df, title, filename, test_type='two-tailed'):
    """
    Plot null distribution with t-statistic and p-value
    """
    x = np.linspace(-6, 6, 1000)
    y = t.pdf(x, df)
    
    plt.figure(figsize=(8, 5))
    plt.plot(x, y, color='blue')
    plt.axvline(t_stat, color='red', linestyle='--', label=f'T-statistic: {t_stat:.4f}')
    
    if test_type == 'greater':
        plt.fill_between(x, 0, y, where=(x >= t_stat), color='red', alpha=0.3, label=f'P-value: {p_value:.4f}')
    elif test_type == 'less':
        plt.fill_between(x, 0, y, where=(x <= t_stat), color='red', alpha=0.3, label=f'P-value: {p_value:.4f}')
    
    plt.title(title, fontsize=16)
    plt.xlabel('t', fontsize=12)
    plt.ylabel('f(t | H_0)', fontsize=12)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'../results/{filename}', dpi=300, bbox_inches='tight')
    plt.show()


# Hypothesis 1: income inequality and energy poverty

# Split observations into high- and low-inequality groups based on median Gini
median_gini = income_distribution['OBS_VALUE'].median()
income_distribution['inequality_group'] = income_distribution['OBS_VALUE'].apply(
    lambda x: 'High' if x > median_gini else 'Low'
)

# Combine inequality and energy poverty data by country-year
merged_income_groups = pd.merge(
    population_warm,
    income_distribution[['geo', 'TIME_PERIOD', 'inequality_group']],
    on = ['geo', 'TIME_PERIOD']
)

# Subset data for high- vs low-inequality groups
high_inequality = merged_income_groups[merged_income_groups['inequality_group'] == 'High'] 
low_inequality  = merged_income_groups[merged_income_groups['inequality_group'] == 'Low']
high_inequality_rates = high_inequality['OBS_VALUE']
low_inequality_rates = low_inequality['OBS_VALUE']
 
# Use Welch's t-test for group difference
h1_t_stat, h1_pvalue = ttest_ind(high_inequality_rates, low_inequality_rates, equal_var=False, alternative='greater')

print("Hypothesis Test 1: Welch's t-test")
print(f'T-statistic: {h1_t_stat:.4f}')
print(f'P-value: {h1_pvalue:}')
print(f'P-value (rounded): {h1_pvalue:.4f}')

# Visualize test statistic on the null distribution
s_x = high_inequality_rates.var(ddof=1) / len(high_inequality_rates)
s_y = low_inequality_rates.var(ddof=1) / len(low_inequality_rates)
df_h1 = (s_x + s_y) ** 2 / ((s_x ** 2) / (len(high_inequality_rates) - 1) + (s_y ** 2) / (len(low_inequality_rates) - 1))

plot_null_distribution(h1_t_stat, h1_pvalue, df_h1, "Hypothesis 1: Welch's t-test", 
                       'income_inequality_energy_poverty_ttest.png', test_type='greater')


# Boxplot of energy poverty rates by inequality group
sns.boxplot(data=merged_income_groups, x='inequality_group', y='OBS_VALUE', hue='inequality_group', palette='tab10')
plt.title('Energy Poverty Rates by Income Inequality Group', fontsize=16)
plt.xlabel('Income Inequality Group', fontsize=12)
plt.ylabel('Energy Poverty Rate (%)', fontsize=12)
plt.tight_layout()
plt.savefig('../results/energy_poverty_income_inequality_boxplot.png', dpi=300, bbox_inches='tight')
plt.show()

# Hypothesis 2: energy prices and energy poverty

# Normalize electricity and gas prices before aggregating into a single index
electricity_prices['Normalized_Electricity_Price'] = min_max_scaler.fit_transform(electricity_prices[['OBS_VALUE']])
gas_prices['Normalized_Gas_Price'] = min_max_scaler.fit_transform(gas_prices[['OBS_VALUE']])

# Combine normalized electricity and gas prices by country-year
energy_prices = pd.merge(
    electricity_prices[['geo', 'TIME_PERIOD', 'Normalized_Electricity_Price']],
    gas_prices[['geo', 'TIME_PERIOD', 'Normalized_Gas_Price']],
    on=['geo', 'TIME_PERIOD'],
    how='inner'
)

# Construct a composite normalized energy price index (mean of gas and electricity)
energy_prices['Normalized_Energy_Price'] = (
    energy_prices['Normalized_Electricity_Price'] + energy_prices['Normalized_Gas_Price']
) / 2

# Attach energy poverty rates to the energy price index
merged_price_poverty = pd.merge(
    energy_prices[['geo', 'TIME_PERIOD', 'Normalized_Energy_Price']],
    population_warm[['geo', 'TIME_PERIOD', 'OBS_VALUE']],
    on=['geo', 'TIME_PERIOD'],
    how='inner'
)

# Compute Pearson correlation between energy prices and energy poverty
h2_correlation, h2_pvalue = pearsonr(merged_price_poverty['Normalized_Energy_Price'], merged_price_poverty['OBS_VALUE'])

# Derive the t-statistic from the correlation coefficient
n = len(merged_price_poverty)
h2_t_stat = (h2_correlation * np.sqrt(n - 2)) / np.sqrt(1 - h2_correlation**2)

print('Hypothesis Test 2: Correlation coefficient')
print(f'Correlation coefficient: {h2_correlation:.4f}')
print(f'T-statistic: {h2_t_stat:.4f}')
print(f'P-value: {h2_pvalue:}')
print(f'P-value (rounded): {h2_pvalue:.4f}')

# Visualize test statistic on the null distribution
plot_null_distribution(h2_t_stat, h2_pvalue, n-2, "Hypothesis 2: Pearson Correlation", 
                       'energy_price_energy_poverty_correlation.png', test_type='less')

# Scatter plot with regression line: energy prices vs energy poverty
sns.regplot(
    data=merged_price_poverty,
    x='Normalized_Energy_Price',
    y='OBS_VALUE',
    line_kws={'color': 'red'},
    scatter_kws={'s':20}
)
plt.title('Energy Poverty vs. Normalized Energy Prices', fontsize=16)
plt.xlabel('Normalized Energy Prices', fontsize=12)
plt.ylabel('Energy Poverty Rate (%)', fontsize=12)
plt.grid()
plt.tight_layout()
plt.savefig('../results/energy_poverty_energy_price_scatterplot.png', dpi=300, bbox_inches='tight')
plt.show()

# Hypothesis 3: share of renewable energy and energy poverty

# Compute long-term change in renewable energy share per country
share_change = share_renewable.groupby('geo').agg(
    first_year=('TIME_PERIOD', 'min'),
    last_year=('TIME_PERIOD', 'max'),
    first_value=('OBS_VALUE', lambda x: x.iloc[0]),
    last_value=('OBS_VALUE', lambda x: x.iloc[-1])
).reset_index()
share_change['change'] = share_change['last_value'] - share_change['first_value']

# Remove countries with negative changes in renewable energy share
share_change = share_change[share_change['change'] >= 0]

# Split countries into high- and low-change groups based on median increase
median_change = share_change['change'].median() 
share_change['change_group'] = share_change['change'].apply(
    lambda x: 'High' if x > median_change else 'Low'
)

# Attach change-group labels to the energy poverty data
merged_share_poverty = pd.merge(
    population_warm,
    share_change[['geo', 'change_group']],
    on='geo'
)

high_change_group = merged_share_poverty[merged_share_poverty['change_group'] == 'High'].copy()
low_change_group = merged_share_poverty[merged_share_poverty['change_group'] == 'Low'].copy()

# Take first (before) and last (after) energy poverty observations per country
high_change_before = high_change_group.groupby('geo').first()['OBS_VALUE']
high_change_after = high_change_group.groupby('geo').last()['OBS_VALUE']
low_change_before = low_change_group.groupby('geo').first()['OBS_VALUE']
low_change_after = low_change_group.groupby('geo').last()['OBS_VALUE']

# Paired t-tests: compare before vs after within each change group
h3_high_t_stat, h3_high_p_value = ttest_rel(high_change_before, high_change_after, alternative='greater')
h3_low_t_stat, h3_low_p_value = ttest_rel(low_change_before, low_change_after, alternative='greater')

print('Hypothesis Test 3: Paired t-test')
print('High Change Group:')
print(f'T-statistic: {h3_high_t_stat:.4f}')
print(f'P-value: {h3_high_p_value:}')
print(f'P-value (rounded): {h3_high_p_value:.4f}\n')

print('Low Change Group:')
print(f'T-statistic: {h3_low_t_stat:.4f}')
print(f'P-value: {h3_low_p_value:}')
print(f'P-value (rounded): {h3_low_p_value:.4f}')

# Visualize both paired tests under their respective null distributions
df_high = len(high_change_before) - 1
df_low = len(low_change_before) - 1

plot_null_distribution(h3_high_t_stat, h3_high_p_value, df_high, 
                       "Hypothesis 3: Paired t-test (High Change Group)", 
                       'hypothesis3_high_change_group.png', test_type='greater')

plot_null_distribution(h3_low_t_stat, h3_low_p_value, df_low, 
                       "Hypothesis 3: Paired t-test (Low Change Group)", 
                       'hypothesis3_low_change_group.png', test_type='greater')


# Violin plots of changes in energy poverty by change group

# Compute and combine per-country changes in energy poverty for both groups
high_change_data = pd.DataFrame({
    'Country': high_change_before.index,
    'Change Group': 'High',
    'Before': high_change_before.values,
    'After': high_change_after.values
})

low_change_data = pd.DataFrame({
    'Country': low_change_before.index,
    'Change Group': 'Low',
    'Before': low_change_before.values,
    'After': low_change_after.values
})
high_change_data['Difference'] = high_change_data['After'] - high_change_data['Before']
low_change_data['Difference'] = low_change_data['After'] - low_change_data['Before']
combined_differences = pd.concat([high_change_data[['Change Group', 'Difference']],
    low_change_data[['Change Group', 'Difference']]],
    ignore_index=True)

plt.figure(figsize=(14, 8))
sns.violinplot(
    data=combined_differences,
    x='Change Group',
    y='Difference',
    hue='Change Group',
    palette='Set2',
    inner='quartile'
)
plt.title('Change in Energy Poverty Rates by Change Group (Share of Renewable Energy)', fontsize=16)
plt.xlabel('Change Group', fontsize=12)
plt.ylabel('Change in Energy Poverty Rate (%)', fontsize=12)
plt.tight_layout()
plt.savefig('../results/energy_poverty_share_renewable_violinplot.png', dpi=300, bbox_inches='tight')
plt.show()

"""
Step 5: Extend with machine learning predictions (clustering and classification)
"""

# Prepare data for machine learning models
population_warm_renamed = population_warm.rename(columns={'OBS_VALUE': 'Energy_Poverty_Rate'})
income_distribution_renamed = income_distribution.rename(columns={'OBS_VALUE': 'Gini_Coefficient'})
share_renewable_renamed = share_renewable.rename(columns={'OBS_VALUE': 'Renewable_Energy_Share'})

# Merge prices, poverty, inequality, and renewables into one dataset
merged_data_ML = pd.merge(
    energy_prices[['geo', 'TIME_PERIOD', 'Normalized_Energy_Price']],
    population_warm_renamed[['geo', 'TIME_PERIOD', 'Energy_Poverty_Rate']],
    on=['geo', 'TIME_PERIOD'],
    how='inner'
)
merged_data_ML = pd.merge(
    merged_data_ML,
    income_distribution_renamed[['geo', 'TIME_PERIOD', 'Gini_Coefficient']],
    on=['geo', 'TIME_PERIOD'],
    how='inner'
)
merged_data_ML = pd.merge(
    merged_data_ML,
    share_renewable_renamed[['geo', 'TIME_PERIOD', 'Renewable_Energy_Share']],
    on=['geo', 'TIME_PERIOD'],
    how='inner'
)

# Use country-level averages as inputs for clustering
mean_features_per_country = merged_data_ML.groupby('geo').mean().reset_index()

# Select features for clustering
features_clustering = mean_features_per_country[['Normalized_Energy_Price', 'Gini_Coefficient', 'Renewable_Energy_Share']]

# Standardize features to ensure equal weighting
standard_scaler = StandardScaler()
standard_features = standard_scaler.fit_transform(features_clustering)

# K-Means clustering on standardized country-level features

# Compute SSE for k=1–10 to inspect the elbow in cluster compactness
sse = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters= k, random_state = RANDOM_STATE)
    kmeans.fit(standard_features)
    sse.append(kmeans.inertia_)

plt.figure(figsize=(10, 6))
plt.plot(range(1, 11), sse, marker='o')
plt.title('Elbow Method for Optimal Number of Clusters', fontsize=16)
plt.xlabel('Number of Clusters (k)', fontsize=12)
plt.ylabel('SSE-score', fontsize=12)
plt.grid(True)
plt.tight_layout()
plt.savefig('../results/kmeans_elbow_method.png', dpi=300, bbox_inches='tight')
plt.show()

# Fit K-Means with k=3 (chosen from elbow plot)
kmeans = KMeans(n_clusters=3, random_state= RANDOM_STATE)
clusters_kmeans = kmeans.fit_predict(standard_features)

# Reduce features to 2D with PCA for visualization
pca = PCA(n_components=2)
reduced_features_kmeans = pca.fit_transform(standard_features)

reduced_data_kmeans = pd.DataFrame(reduced_features_kmeans, columns=['1', '2'])
reduced_data_kmeans['Cluster'] = clusters_kmeans

# Visualize clusters in PCA space
plt.figure(figsize=(10, 6))
sns.scatterplot(
    x='1',
    y='2',
    hue='Cluster',
    data=reduced_data_kmeans,
    palette='tab10',
    s=100,
    legend= False
)
plt.title('K-Means Clustering', fontsize=16)
plt.xlabel('1', fontsize=12)
plt.ylabel('2', fontsize=12)
plt.grid(True)
plt.tight_layout()
plt.savefig('../results/kmeans_clustering.png', dpi=300, bbox_inches='tight')
plt.show()

sil_kmeans = silhouette_score(standard_features, clusters_kmeans)
print(f'The silhouette score for K-Means clustering is: {sil_kmeans:.4f}')


# Gaussian Mixture Model (GMM) clustering

# Evaluate GMM models with different k using BIC and AIC
bic = []
aic = []
for k in range(1, 11):
    gmm = GaussianMixture(n_components=k, random_state=RANDOM_STATE)
    gmm.fit(standard_features)
    bic.append(gmm.bic(standard_features))
    aic.append(gmm.aic(standard_features))

plt.figure(figsize=(10, 6))
plt.plot(range(1, 11), bic, label='BIC', marker='o')
plt.plot(range(1, 11), aic, label='AIC', marker='o')
plt.xticks(range(1, 11))
plt.title('BIC and AIC for Optimal Number of Clusters', fontsize=16)
plt.xlabel('Number of Clusters', fontsize=12)
plt.ylabel('Score', fontsize=12)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('../results/gmm_bic_aic.png', dpi=300, bbox_inches='tight')
plt.show()

# Fit GMM with k=8 based on BIC/AIC criteria
gmm = GaussianMixture(n_components=8, random_state=RANDOM_STATE)
clusters_gmm = gmm.fit_predict(standard_features)

# Visualize GMM clusters in PCA space (k=8)
reduced_features_gmm = pca.fit_transform(standard_features)
reduced_data_gmm = pd.DataFrame(reduced_features_gmm, columns=['1', '2'])
reduced_data_gmm['Cluster'] = clusters_gmm

plt.figure(figsize=(10, 6))
sns.scatterplot(
    x='1',
    y='2',
    hue='Cluster',
    data=reduced_data_gmm,
    palette='tab10',
    s=100,
    legend=False
)
plt.title('GMM Clustering, k=8', fontsize=16)
plt.xlabel('1', fontsize=12)
plt.ylabel('2', fontsize=12)
plt.grid(True)
plt.tight_layout()
plt.savefig('../results/gmm_clustering_k8.png', dpi=300, bbox_inches='tight')
plt.show()

# Also fit and visualize a GMM with k=3 for comparison
gmm_k3 = GaussianMixture(n_components=3, random_state=RANDOM_STATE)
clusters_gmm_k3 = gmm_k3.fit_predict(standard_features)
reduced_features_gmm_k3 = pca.fit_transform(standard_features)
reduced_data_gmm_k3 = pd.DataFrame(reduced_features_gmm_k3, columns=['1', '2'])
reduced_data_gmm_k3['Cluster'] = clusters_gmm_k3

plt.figure(figsize=(10, 6))
sns.scatterplot(
    x='1',
    y='2',
    hue='Cluster',
    data=reduced_data_gmm_k3,
    palette='tab10',
    s=100,
    legend=False
)
plt.title('GMM Clustering, k=3', fontsize=16)
plt.xlabel('1', fontsize=12)
plt.ylabel('2', fontsize=12)
plt.grid(True)
plt.tight_layout()
plt.savefig('../results/gmm_clustering_k3.png', dpi=300, bbox_inches='tight')
plt.show()

sil_gmm_k3 = silhouette_score(standard_features, clusters_gmm_k3)
print(f'The silhouette score for GMM clustering with k=3 is: {sil_gmm_k3:.4f}')


# Gaussian Naive Bayes (GNB) classifier for high vs low energy poverty

# Label observations as high vs low energy poverty using the median rate
median_energy_poverty = population_warm_renamed['Energy_Poverty_Rate'].median()
merged_data_ML['Energy_Poverty_Label'] = merged_data_ML['Energy_Poverty_Rate'].apply(
    lambda x: 1 if x > median_energy_poverty else 0
)

# Select features and labels for GNB
features_gnb = merged_data_ML[['Normalized_Energy_Price', 'Gini_Coefficient', 'Renewable_Energy_Share']]
labels_gnb = merged_data_ML['Energy_Poverty_Label']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(features_gnb, labels_gnb, test_size=0.25, random_state=RANDOM_STATE)

# Train Gaussian Naive Bayes classifier
gnb = GaussianNB()
gnb.fit(X_train, y_train)
y_pred = gnb.predict(X_test)

# Visualize classification performance with a confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 5))
sns.heatmap(cm, annot=True, cmap='Blues', cbar=False, xticklabels=['Low', 'High'], yticklabels=['Low', 'High'])
plt.title('Confusion Matrix for Gaussian Naive Bayes (GNB)', fontsize=16)
plt.xlabel('Predicted', fontsize=12)
plt.ylabel('Actual', fontsize=12)
plt.tight_layout()
plt.savefig('../results/gnb_confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

# Compute classification metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f'Accuracy: {accuracy:.4f}')
print(f'Precision: {precision:.4f}')
print(f'Recall: {recall:.4f}')
print(f'F1 Score: {f1:.4f}')


# Compare K-Means and GMM clustering stability via silhouette scores

silhouette_kmeans_scores = []
silhouette_gmm_scores = []

# Repeat clustering 30 times to assess variability in silhouette scores
for i in range(1, 31):
    kmeans = KMeans(n_clusters=3, random_state=None)
    clusters_kmeans = kmeans.fit_predict(standard_features)
    silhouette_kmeans_scores.append(silhouette_score(standard_features, clusters_kmeans))

    gmm = GaussianMixture(n_components=3, random_state=None)
    clusters_gmm = gmm.fit_predict(standard_features)
    silhouette_gmm_scores.append(silhouette_score(standard_features, clusters_gmm))

silhouette_kmeans_scores = np.array(silhouette_kmeans_scores)
silhouette_gmm_scores = np.array(silhouette_gmm_scores)

# Paired t-test on silhouette scores: K-Means vs GMM
t_stat_sil, p_value_sil = ttest_rel(silhouette_kmeans_scores, silhouette_gmm_scores)

print(f'Paired t-test between K-Means and GMM silhouette scores:')
print(f'T-statistic: {t_stat_sil:.4f}')
print(f'P-value: {p_value_sil}')
print(f'P-value (rounded): {p_value_sil:.4f}')

# Visualize paired t-test statistic under the null
df_sil = len(silhouette_kmeans_scores) - 1
plot_null_distribution(t_stat_sil, p_value_sil, df_sil, 
                       'Paired t-test: K-Means vs GMM', 
                       'kmeans_gmm_ttest.png', test_type='greater')
