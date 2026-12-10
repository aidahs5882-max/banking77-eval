-- Analysis of the stored predictions.
-- Each block is named so analyze.py can run them one at a time.

-- name: overall_accuracy
SELECT ROUND(AVG(CASE WHEN true_label = pred_label THEN 1.0 ELSE 0 END), 4) AS accuracy,
       COUNT(*) AS n
FROM predictions;

-- name: accuracy_per_intent
SELECT true_label,
       COUNT(*) AS n,
       ROUND(AVG(CASE WHEN true_label = pred_label THEN 1.0 ELSE 0 END), 3) AS accuracy
FROM predictions
GROUP BY true_label
ORDER BY accuracy ASC, n DESC
LIMIT 15;

-- name: worst_confusions
SELECT true_label, pred_label, COUNT(*) AS n
FROM predictions
WHERE true_label <> pred_label
GROUP BY true_label, pred_label
ORDER BY n DESC
LIMIT 15;

-- name: confident_and_wrong
SELECT true_label, pred_label, ROUND(confidence, 3) AS confidence, text
FROM predictions
WHERE true_label <> pred_label AND confidence >= 0.9
ORDER BY confidence DESC
LIMIT 20;

-- name: calibration_table
SELECT MIN(CAST(confidence * 10 AS INT), 9) AS bucket,
       COUNT(*) AS n,
       ROUND(AVG(confidence), 3) AS avg_confidence,
       ROUND(AVG(CASE WHEN true_label = pred_label THEN 1.0 ELSE 0 END), 3) AS accuracy
FROM predictions
GROUP BY bucket
ORDER BY bucket;
