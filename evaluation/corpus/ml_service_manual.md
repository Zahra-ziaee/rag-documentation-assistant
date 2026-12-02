# Machine Learning Service Operations Manual

## Health checks and service readiness

A prediction service should expose operational endpoints without confusing health with model quality. GET /health reports basic service liveness; it does not verify model accuracy or data quality. A deeper readiness probe can test whether required model artifacts are loaded and dependencies are reachable, but even successful readiness checks do not prove good predictive performance. Monitor response status codes, request latency, memory pressure, and model inference errors. Never expose API secrets or private customer details in diagnostic endpoints. Operators should define what each probe checks, and use separate metrics to measure prediction behavior over time.

## Prediction contract

The API validates input format before scoring. POST /predict expects a JSON payload validated by a Pydantic schema; malformed requests receive HTTP 422. For example, a required numeric field should reject a missing value or a string that cannot be parsed into a valid number. Explicit schema constraints can restrict categories, ranges, and unexpected extra properties. The response may include a numeric risk score, a thresholded decision, and a model version. Stable input and output contracts enable automated integration tests. A successful HTTP 200 confirms that a request completed, not that its probability estimate is calibrated or accurate.

## Monitoring changes in data

Monitoring compares recent production observations with a well-defined reference. Population Stability Index (PSI) compares distributions, but a high value is a drift signal rather than evidence of model failure. Categories, missing-value rates, and feature ranges should be tracked with appropriate segmentation. Drift detection is useful because upstream systems can change silently, but not every shift harms predictive quality. Delayed target labels are needed to calculate actual accuracy or recall. An alert should trigger investigation rather than automatic model replacement without a validated decision rule.

## Decision thresholds and business trade-offs

Classification probabilities are often converted into a yes/no outcome using a configurable threshold. Lowering classification threshold often improves recall but can increase false-positive alerts. For a churn outreach campaign, more aggressive thresholds can identify additional people likely to leave, while consuming staff time for customers who might have stayed anyway. Threshold choice should consider intervention costs, contact capacity, customer value, and treatment effectiveness. ROC-AUC and average precision describe score ranking over many thresholds; neither directly fixes the best business operating point. Threshold decisions should be made on independent validation data, not tuned repeatedly on a held-out test set.

## Probability calibration

An ML classifier can rank examples effectively while assigning inaccurate probability magnitudes. A calibration curve compares predicted probability bins with observed outcome frequencies. For example, among cases assigned scores near 0.7, approximately seventy percent should exhibit the target outcome in a well-calibrated system, subject to statistical sampling uncertainty. Brier score and log loss are useful probability-focused metrics. Calibration must be fitted using appropriate out-of-sample data and checked for stability after deployment. Binary classification scores should not automatically be interpreted as measured real-world risks without this validation.

## Deployment and rollback

A release process should record the code version, dependency environment, features, training data provenance, and model artifact checksum. A rollback plan keeps previous model artifact and routing configuration available for recovery. Blue-green or canary deployment patterns can limit exposure to a new version while checking operational signals. Rollbacks can reverse a code or model release, but may not reverse external side effects from earlier predictions. Keep schema changes backward-compatible when possible and rehearse rollback steps before handling real user traffic.

## Temporal leakage prevention

Historical training data must reflect what would have been known when predictions were requested. Feature generation must use only data available at the time of prediction to avoid target leakage. A field created after an account cancellation should not be used to predict the cancellation in advance. Use observation cutoffs and prediction windows to make temporal availability explicit. Random train/test splits may exaggerate performance when the real-world task predicts future outcomes after a changing data-generating process. Check data availability by timestamp and compare to a time-based evaluation where possible.
