# Integration with MolecularDockingKit

Combine virtual screening and QSAR predictions for better compound ranking.

## Concept

The two-stage pipeline:

1. **Stage 1 (MolecularDockingKit)**: Virtual screen → Top N candidates
2. **Stage 2 (ChemDiscoveryML)**: QSAR rank candidates by properties → Final ranking

This combines **binding affinity** (docking) with **ADME/property predictions** (QSAR).

## Workflow

### Stage 1: Virtual Screening with MolecularDockingKit

```python
# (Pseudo-code; adjust for your MolecularDockingKit API)
from molecular_docking_kit import DockingPipeline

# Setup receptor
receptor_pdb = "1ABC.pdb"
active_site = "123:456:789"  # Residue coordinates

# Virtual screen compound library
library_smiles = [...]  # 10,000 SMILES
docking_pipeline = DockingPipeline(receptor_pdb, active_site)

# Dock all compounds (expensive; filters to top N)
docking_results = docking_pipeline.dock_multiple(
    library_smiles,
    n_top=100  # Keep top 100 by docking score
)

# Output: DataFrame with SMILES, docking_score, pose_rmsd
print(docking_results[['SMILES', 'docking_score', 'pose_rmsd']].head())

# Save for QSAR ranking
docking_results.to_csv('docking_top100.csv', index=False)
```

### Stage 2: QSAR Property Prediction

```python
import pandas as pd
import numpy as np
from qsar_models.train import QSARModel
from qsar_models.descriptors import DescriptorCalculator

# Load docking results
docking_df = pd.read_csv('docking_top100.csv')

# Load pre-trained QSAR model
qsar_model = QSARModel()
qsar_model.load("ic50_qsar_model.pkl")

# Generate features for docking hits
smiles_list = docking_df['SMILES'].tolist()
descriptors, fingerprints = DescriptorCalculator.calculate_from_smiles(smiles_list)
X = np.hstack([descriptors.values, fingerprints])

# Predict properties
ic50_predictions = qsar_model.predict(X)

# Add to results
docking_df['predicted_pIC50'] = ic50_predictions
docking_df['predicted_IC50_nM'] = 10 ** (-ic50_predictions) * 1e9  # Back to nM

print(docking_df[['SMILES', 'docking_score', 'predicted_pIC50']].head(10))
```

### Stage 3: Combined Ranking

```python
# Combined scoring: balance docking and QSAR predictions
# Normalize scores to 0-1 range

from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()

# Normalize docking score (lower is better; use negative)
docking_df['dock_score_norm'] = scaler.fit_transform(
    -docking_df['docking_score'].values.reshape(-1, 1)
)

# Normalize QSAR prediction (higher pIC50 is better)
docking_df['qsar_score_norm'] = scaler.fit_transform(
    docking_df['predicted_pIC50'].values.reshape(-1, 1)
)

# Combined score (weighted average)
# Adjust weights based on your trust in each method
dock_weight = 0.6
qsar_weight = 0.4

docking_df['combined_score'] = (
    dock_weight * docking_df['dock_score_norm'] +
    qsar_weight * docking_df['qsar_score_norm']
)

# Rank by combined score
docking_df_ranked = docking_df.sort_values('combined_score', ascending=False)

# Display top candidates
print("Top 10 Candidates (Combined Ranking):")
print(docking_df_ranked[[
    'SMILES', 'docking_score', 'predicted_pIC50', 'combined_score'
]].head(10).to_string())

# Save final ranking
docking_df_ranked.to_csv('final_candidates.csv', index=False)
```

## Practical Example: Kinase Inhibitor Screen

```python
"""
Full example: Screen for EGFR inhibitors
"""

import pandas as pd
import numpy as np
from rdkit import Chem
from qsar_models.descriptors import DescriptorCalculator
from qsar_models.train import QSARModel

# Step 1: Load docking results
# (From MolecularDockingKit virtual screen against EGFR)
docking = pd.read_csv('egfr_docking_top200.csv')
print(f"Starting with {len(docking)} docking hits")

# Step 2: Load pre-trained QSAR models
# (Trained on literature compounds with known IC50)
pIC50_model = QSARModel()
pIC50_model.load("egfr_ic50_model.pkl")

logp_model = QSARModel()
logp_model.load("logp_model.pkl")

# Step 3: Predict properties
smiles = docking['SMILES'].tolist()
mols = [Chem.MolFromSmiles(s) for s in smiles]
valid_indices = [i for i, m in enumerate(mols) if m is not None]

smiles = [smiles[i] for i in valid_indices]
mols = [mols[i] for i in valid_indices]
X_desc, X_fps = DescriptorCalculator.calculate_from_smiles(smiles)
X = np.hstack([X_desc.values, X_fps])

# Predictions
pred_pIC50 = pIC50_model.predict(X)
pred_logp = logp_model.predict(X)

docking = docking.iloc[valid_indices].reset_index(drop=True)
docking['pred_pIC50'] = pred_pIC50
docking['pred_logp'] = pred_logp

# Step 4: Apply multi-criteria filtering
# - Good binding (docking score < -8.0)
# - Good potency (pIC50 > 6.0)
# - Good drug-likeness (LogP < 3.0)
filtered = docking[
    (docking['docking_score'] < -8.0) &
    (docking['pred_pIC50'] > 6.0) &
    (docking['pred_logp'] < 3.0)
]

print(f"After filtering: {len(filtered)} candidates")

# Step 5: Rank by composite score
# Higher docking score, higher pIC50, LogP near 2.0
filtered['dock_norm'] = -filtered['docking_score'] / filtered['docking_score'].min()
filtered['pIC50_norm'] = filtered['pred_pIC50'] / filtered['pred_pIC50'].max()
filtered['logp_norm'] = 1 - np.abs(filtered['pred_logp'] - 2.0) / 3.0

filtered['rank_score'] = (
    0.5 * filtered['dock_norm'] +
    0.3 * filtered['pIC50_norm'] +
    0.2 * filtered['logp_norm']
)

# Step 6: Final ranking and selection
top_candidates = filtered.nlargest(20, 'rank_score')

print("\nTop 20 Candidates for Synthesis:")
print(top_candidates[[
    'SMILES', 'docking_score', 'pred_pIC50', 'pred_logp', 'rank_score'
]].to_string())

# Step 7: Save for experimental validation
top_candidates.to_csv('egfr_top20_for_synthesis.csv', index=False)

# Step 8: Optional—analyze top hits
print("\nAnalysis:")
print(f"Avg predicted pIC50: {top_candidates['pred_pIC50'].mean():.2f}")
print(f"Avg predicted LogP: {top_candidates['pred_logp'].mean():.2f}")
print(f"Avg docking score: {top_candidates['docking_score'].mean():.2f}")
```

## Confidence Metrics

Add uncertainty estimates:

```python
# Option 1: Use predicted vs actual gaps from training
# If your model predicts pIC50 = 6.5, but cross-validation shows ±0.3 error
# Then confidence interval is 6.2-6.8

cv_std = 0.3  # From your QSAR model's cross-validation

docking['pIC50_low'] = docking['pred_pIC50'] - 1.96 * cv_std
docking['pIC50_high'] = docking['pred_pIC50'] + 1.96 * cv_std

# Option 2: Ensemble predictions
# Train multiple QSAR models; use std of predictions as uncertainty
predictions = [
    model.predict(X) for model in [model_1, model_2, model_3]
]
pred_mean = np.mean(predictions, axis=0)
pred_std = np.std(predictions, axis=0)

docking['pred_pIC50'] = pred_mean
docking['confidence'] = 1 - (pred_std / pred_mean)  # Normalize

# Display with confidence
high_conf = docking[docking['confidence'] > 0.8]
print(f"High confidence predictions: {len(high_conf)}")
```

## Integration Checklist

- [ ] Train QSAR models on your dataset
- [ ] Validate cross-validation performance (R² > 0.7)
- [ ] Run MolecularDockingKit on your library
- [ ] Generate features for top docking hits
- [ ] Load saved QSAR models
- [ ] Make predictions
- [ ] Normalize and combine scores
- [ ] Rank candidates
- [ ] Review top 20 and filter by drug-likeness
- [ ] Export final candidates for synthesis
- [ ] Compare predictions to experimental results (validation)

## Troubleshooting

### Issue: QSAR predictions seem off

```
Solutions:
1. Check that features are normalized the same way as training
2. Verify SMILES validity (Chem.MolFromSmiles)
3. Ensure you're using same fingerprint type as training
4. Compare predictions to training set compounds
```

### Issue: Combined ranking doesn't reflect domain knowledge

```
Solutions:
1. Adjust weighting (dock_weight, qsar_weight)
2. Add domain-specific filters (e.g., PAINS, synthetic accessibility)
3. Visualize compounds to identify patterns
4. Retrain QSAR models with more diverse data
```

## See Also

- [Quick Start](quick_start.md) — Get up and running fast
- [Full Workflow](workflow.md) — Detailed QSAR training example
- [QSAR Training Guide](../guide/qsar_training.md) — Model details
- [MolecularDockingKit](https://github.com/kumaranu/MolecularDockingKit) — Docking component

---

**Key Takeaway**: Combine physics-based docking (binding) with ML predictions (properties) for best results! 🎯
