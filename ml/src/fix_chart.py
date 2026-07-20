import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from adjustText import adjust_text

df = pd.read_csv('ml/outputs/experiments/tracking.csv')

plt.figure(figsize=(12, 8))
sns.scatterplot(
    data=df,
    x='Prediction Time (s)',
    y='Accuracy',
    hue='Model Name',
    style='Feature Representation',
    s=100
)

plt.xscale('log')
plt.title('Trade-off: Accuracy vs Prediction Time (Lower Time is Better)', fontsize=14)
plt.xlabel('Prediction Time (seconds) - Log Scale', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.grid(True, alpha=0.3)

texts = []
for i, row in df.iterrows():
    label = f"{row['Model Name']} ({row['Feature Representation']})"
    texts.append(plt.text(row['Prediction Time (s)'], row['Accuracy'], label, fontsize=9, fontweight='bold'))

adjust_text(texts, arrowprops=dict(arrowstyle='-', color='gray', lw=0.5))

plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig('ml/outputs/figures/accuracy_vs_time.png', dpi=300)
print('Done fixing chart!')
