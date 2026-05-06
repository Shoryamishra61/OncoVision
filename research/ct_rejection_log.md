# CT Module Rejection Log

Date: 2026-05-06

## Decision

The CT screening module based on the IQ-OTH/NCCD CT dataset is rejected for production deployment.

## Evidence

The CT model achieved perfect quantitative test metrics after training and retraining, but failed the explainability gate. Grad-CAM activations did not consistently localize lung nodules or tissue abnormalities. Instead, heatmaps frequently focused on non-clinical or weakly clinical context such as the mediastinum, heart region, chest wall/body contour, and other dataset-specific visual context.

Advanced CT preprocessing was attempted, including automatic chest cropping and scanner-table/background masking. This reduced obvious scanner-bed shortcuts, but Grad-CAM re-evaluation still showed unreliable lesion localization.

## Conclusion

CT Model (IQ-OTH Dataset) rejected due to Grad-CAM failure. Activations focused on mediastinum/chest wall context, not lung nodules. The CT dataset/model combination is not research-grade for API integration.

The certified H&E histopathology model is promoted to production as the flagship OncoVision diagnostic system.
