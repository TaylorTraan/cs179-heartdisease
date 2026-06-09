# Heart Disease Bayesian Network — Results Summary

## Dataset

- Rows before cleaning: 303
- Rows after cleaning: 297
- Train set size: 237
- Test set size: 60
- Train/test split: 80/20 stratified (random_state=42)

## Best Model

- Experiment: network_structure
- Model name: manual_dependency
- Features: age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal
- Accuracy: 0.5833
- Precision: 0.5283
- Recall: 1.0000
- F1 score: 0.6914
- False positives: 25
- False negatives: 0
- Failed inferences: 0

## Experiment Highlights

- Network structure experiment produced the best model (manual_dependency, F1=0.691).
- More training data generally improved or maintained F1 score.

## Training Size Results (F1 by %)

- 20%: F1=0.644
- 40%: F1=0.644
- 60%: F1=0.651
- 80%: F1=0.651
- 100%: F1=0.659

## Network Structure Results (F1)

- baseline: F1=0.659
- manual_dependency: F1=0.691
- reduced: F1=0.659

## Feature Selection Results (F1)

- all_features: F1=0.659
- key_medical: F1=0.639
- reduced_risk_factor: F1=0.567
