# PhishGuard AI — offline phishing website classification

Reproduces the manuscript experiment. No external websites are visited. The supplied dataset contains precomputed feature vectors, not raw URLs; this is not a live scanner.

## Windows / Colab
Install Python 3.12, unzip the archive, and open Command Prompt in the project folder.
```
python -m pip install -r requirements.txt
python phishguard.py
```
On Colab upload/unzip the project, change directory to that folder and run the same commands with an exclamation mark.

Outputs: metrics.csv, test_predictions.csv, permutation_importance.csv, metadata.json, run.log (the original execution log), and four PNG charts. The Python script re-generates metrics, predictions, metadata and figures; redirect stdout to results/run.log if desired.

## Dataset attribution
R. Mohammad and L. McCluskey, Phishing Websites (2012), UCI Machine Learning Repository, DOI 10.24432/C51W2X. CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
Original Training Dataset.arff renamed phishing.arff; no data values changed. Source: https://archive.ics.uci.edu/dataset/327/phishing+websites.
Original SHA-256: 3bcf93b1612306537ee2737751f1bac185b2a77886ab376644c3bf0c7f7cb3e6.
The experiment removes conflicting feature vectors and exact duplicates, then uses one stratified 80/20 split with seed 42. Phishing is the positive class (-1 mapped to 1). No hyperparameter tuning is performed.
Results are retrospective and do not establish performance on unseen domains or modern phishing campaigns.

## Research paper
**PhishGuard AI: A Comparative Study of Explainable Machine Learning for Phishing Website Detection**  
The repository accompanies the offline study. Actual held-out results are in `results/metrics.csv`; use `python phishguard.py` to reproduce them. See the dataset attribution and limitations above.
