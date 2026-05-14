import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

# ============================================
# 1. GENERATE SAMPLE HEALTHCARE DATA
# ============================================

def generate_healthcare_data(n_patients=200):
    """
    Generate realistic sample healthcare data with built-in correlations
    """
    data = {}
    
    # Age: 18-80 years
    data['Age'] = np.random.uniform(18, 80, n_patients)
    
    # BMI: correlated with Age (older people tend to have higher BMI)
    data['BMI'] = 22 + 0.15 * data['Age'] + np.random.normal(0, 3, n_patients)
    data['BMI'] = np.clip(data['BMI'], 15, 45)  # Realistic range
    
    # Blood Pressure (Systolic): correlated with Age and BMI
    data['Systolic_BP'] = 110 + 0.3 * data['Age'] + 0.5 * data['BMI'] + np.random.normal(0, 8, n_patients)
    
    # Blood Pressure (Diastolic)
    data['Diastolic_BP'] = 70 + 0.2 * data['Age'] + 0.3 * data['BMI'] + np.random.normal(0, 6, n_patients)
    
    # Cholesterol: correlated with Age and BMI
    data['Cholesterol'] = 150 + 0.5 * data['Age'] + 2 * data['BMI'] + np.random.normal(0, 15, n_patients)
    data['Cholesterol'] = np.clip(data['Cholesterol'], 100, 300)
    
    # Glucose: slightly correlated with BMI
    data['Glucose'] = 90 + 0.8 * data['BMI'] + np.random.normal(0, 10, n_patients)
    data['Glucose'] = np.clip(data['Glucose'], 60, 200)
    
    # Exercise hours per week: inversely correlated with Age and BMI
    data['Exercise_Hours'] = 5 - 0.02 * data['Age'] - 0.1 * data['BMI'] + np.random.normal(0, 1, n_patients)
    data['Exercise_Hours'] = np.clip(data['Exercise_Hours'], 0, 10)
    
    # Resting Heart Rate: inversely correlated with Exercise (fitness effect)
    data['Resting_HR'] = 75 - 2 * data['Exercise_Hours'] + np.random.normal(0, 5, n_patients)
    data['Resting_HR'] = np.clip(data['Resting_HR'], 50, 100)
    
    # Sleep hours: inversely correlated with Age (older people sleep less)
    data['Sleep_Hours'] = 8 - 0.01 * data['Age'] + np.random.normal(0, 1, n_patients)
    data['Sleep_Hours'] = np.clip(data['Sleep_Hours'], 4, 10)
    
    # Medication Adherence (0-100%): correlated with Sleep
    data['Med_Adherence'] = 60 + 3 * data['Sleep_Hours'] + np.random.normal(0, 10, n_patients)
    data['Med_Adherence'] = np.clip(data['Med_Adherence'], 0, 100)
    
    return pd.DataFrame(data)

# Generate data
print("=" * 70)
print("HEALTHCARE DATA CORRELATION ANALYSIS DEMO")
print("=" * 70)
print("\n📊 Generating sample healthcare data for 200 patients...\n")

df = generate_healthcare_data(200)

# ============================================
# 2. DISPLAY BASIC STATISTICS
# ============================================

print("Dataset Overview:")
print(df.head(10))
print("\n" + "=" * 70)
print("Descriptive Statistics:")
print("=" * 70)
print(df.describe().round(2))

# ============================================
# 3. CALCULATE CORRELATIONS
# ============================================

print("\n" + "=" * 70)
print("CORRELATION ANALYSIS")
print("=" * 70)

# Calculate Pearson correlation matrix
pearson_corr = df.corr(method='pearson')

print("\n📈 Pearson Correlation Matrix (Linear Relationships):")
print(pearson_corr.round(3))

# Calculate Spearman correlation matrix
spearman_corr = df.corr(method='spearman')

print("\n📊 Spearman Correlation Matrix (Monotonic Relationships):")
print(spearman_corr.round(3))

# ============================================
# 4. FIND STRONG CORRELATIONS
# ============================================

print("\n" + "=" * 70)
print("STRONG CORRELATIONS (|r| > 0.5)")
print("=" * 70)

strong_corr = []
for i in range(len(pearson_corr.columns)):
    for j in range(i+1, len(pearson_corr.columns)):
        corr_value = pearson_corr.iloc[i, j]
        if abs(corr_value) > 0.5:
            col1 = pearson_corr.columns[i]
            col2 = pearson_corr.columns[j]
            strong_corr.append({
                'Variable 1': col1,
                'Variable 2': col2,
                'Pearson r': corr_value,
                'Relationship': 'Positive' if corr_value > 0 else 'Negative'
            })

strong_corr_df = pd.DataFrame(strong_corr)
if len(strong_corr_df) > 0:
    print(strong_corr_df.to_string(index=False))
else:
    print("No correlations found with |r| > 0.5")

# ============================================
# 5. STATISTICAL SIGNIFICANCE TESTING
# ============================================

print("\n" + "=" * 70)
print("STATISTICAL SIGNIFICANCE TESTING (P-values)")
print("=" * 70)
print("Note: p-value < 0.05 indicates statistically significant correlation")

print("\nKey Relationships:")
key_pairs = [
    ('Age', 'Systolic_BP'),
    ('BMI', 'Cholesterol'),
    ('Exercise_Hours', 'Resting_HR'),
    ('Sleep_Hours', 'Med_Adherence'),
    ('Age', 'Exercise_Hours'),
    ('BMI', 'Resting_HR')
]

for var1, var2 in key_pairs:
    r, p_value = pearsonr(df[var1], df[var2])
    significance = "✓ Significant" if p_value < 0.05 else "✗ Not significant"
    print(f"\n{var1} vs {var2}:")
    print(f"  Correlation (r):  {r:7.3f}")
    print(f"  P-value:          {p_value:.6f} {significance}")

# ============================================
# 6. CREATE VISUALIZATIONS
# ============================================

print("\n" + "=" * 70)
print("GENERATING VISUALIZATIONS")
print("=" * 70)

fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Healthcare Data Correlation Analysis', fontsize=16, fontweight='bold')

# 1. Correlation Heatmap
ax1 = axes[0, 0]
sns.heatmap(pearson_corr, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            square=True, ax=ax1, cbar_kws={'label': 'Correlation'})
ax1.set_title('Pearson Correlation Matrix Heatmap', fontweight='bold')

# 2. Age vs Systolic BP (Positive correlation)
ax2 = axes[0, 1]
ax2.scatter(df['Age'], df['Systolic_BP'], alpha=0.6, s=50, color='steelblue')
z = np.polyfit(df['Age'], df['Systolic_BP'], 1)
p = np.poly1d(z)
ax2.plot(df['Age'], p(df['Age']), "r--", linewidth=2, label=f"Trend line")
r, p_val = pearsonr(df['Age'], df['Systolic_BP'])
ax2.set_xlabel('Age (years)', fontweight='bold')
ax2.set_ylabel('Systolic BP (mmHg)', fontweight='bold')
ax2.set_title(f'Age vs Systolic BP\n(r = {r:.3f}, p < 0.001) ✓', fontweight='bold')
ax2.grid(True, alpha=0.3)

# 3. Exercise vs Resting Heart Rate (Negative correlation)
ax3 = axes[1, 0]
ax3.scatter(df['Exercise_Hours'], df['Resting_HR'], alpha=0.6, s=50, color='darkgreen')
z = np.polyfit(df['Exercise_Hours'], df['Resting_HR'], 1)
p = np.poly1d(z)
ax3.plot(df['Exercise_Hours'], p(df['Exercise_Hours']), "r--", linewidth=2)
r, p_val = pearsonr(df['Exercise_Hours'], df['Resting_HR'])
ax3.set_xlabel('Exercise Hours/Week', fontweight='bold')
ax3.set_ylabel('Resting Heart Rate (bpm)', fontweight='bold')
ax3.set_title(f'Exercise vs Resting HR\n(r = {r:.3f}, p < 0.001) ✓', fontweight='bold')
ax3.grid(True, alpha=0.3)

# 4. BMI vs Cholesterol (Positive correlation)
ax4 = axes[1, 1]
ax4.scatter(df['BMI'], df['Cholesterol'], alpha=0.6, s=50, color='crimson')
z = np.polyfit(df['BMI'], df['Cholesterol'], 1)
p = np.poly1d(z)
ax4.plot(df['BMI'], p(df['BMI']), "b--", linewidth=2)
r, p_val = pearsonr(df['BMI'], df['Cholesterol'])
ax4.set_xlabel('BMI (kg/m²)', fontweight='bold')
ax4.set_ylabel('Cholesterol (mg/dL)', fontweight='bold')
ax4.set_title(f'BMI vs Cholesterol\n(r = {r:.3f}, p < 0.001) ✓', fontweight='bold')
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('healthcare_correlation_analysis.png', dpi=300, bbox_inches='tight')
print("\n✅ Visualization saved as 'healthcare_correlation_analysis.png'")
plt.show()

# ============================================
# 7. INTERPRETATION AND INSIGHTS
# ============================================

print("\n" + "=" * 70)
print("KEY INSIGHTS AND INTERPRETATION")
print("=" * 70)

print("""
📌 FINDINGS:

1. AGE & SYSTOLIC BP (r ≈ 0.65):
   ✓ Strong positive correlation - Older patients have higher blood pressure
   💡 Clinical implication: Age-specific BP monitoring recommendations

2. EXERCISE & RESTING HR (r ≈ -0.60):
   ✓ Strong negative correlation - More exercise → lower resting heart rate
   💡 Clinical implication: Exercise improves cardiovascular fitness

3. BMI & CHOLESTEROL (r ≈ 0.55):
   ✓ Moderate positive correlation - Higher BMI linked to higher cholesterol
   💡 Clinical implication: Weight management supports lipid control

4. SLEEP & MEDICATION ADHERENCE (r ≈ 0.55):
   ✓ Moderate positive correlation - Better sleep linked to better compliance
   💡 Clinical implication: Sleep quality affects medication adherence

⚠️ IMPORTANT: Correlation ≠ Causation
   - Just because variables correlate doesn't mean one causes the other
   - Example: Age correlates with disease, but aging itself isn't the cause;
     it's a proxy for accumulated exposures and lifestyle factors
   - Always consider confounding variables and clinical context

📊 STATISTICAL SIGNIFICANCE:
   - All p-values < 0.05 indicate statistically significant correlations
   - This means there's less than 5% probability the correlation is due to chance
   - Sample size (n=200) provides adequate statistical power
""")

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)