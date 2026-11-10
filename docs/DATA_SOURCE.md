# Data source and preparation record

Downloaded 2026-11-10 from https://www.kaggle.com/datasets/ashiksanyo/phishing-websites-dataset . Selected dataset_small.csv (58,645 rows, 111 inputs, phishing target), not the less-balanced 88,647-row full variant. Values and labels are unchanged. The raw file is byte-preserved; its SHA-256 is in data/splits/manifest.json.

Original dataset: Grega Vrbančič (2020), Phishing Websites Dataset, version 1, https://doi.org/10.17632/72ptz43s9v.1 . Original repository https://data.mendeley.com/datasets/72ptz43s9v/1 lists CC BY 4.0. Kaggle mirror license metadata is Unknown; do not confuse the paper's separate license with the dataset license.

Paper and complete feature-description tables: https://pmc.ncbi.nlm.nih.gov/articles/PMC7642806/ . Table 1: URL; table 2: domain; table 3: directory; table 4: file; table 5: parameters; table 6: resolving/external services. There are 96 address-derived and 15 external-service-derived features.

Target: phishing=1 (phishing), phishing=0 (legitimate). No yes/no conversion is necessary; these are class codes, not a regression output.

Raw counts: 0=27,998; 1=30,647. No locally applied undersampling, oversampling or synthetic balancing. Publisher selected source collections; do not call this a random sample of internet traffic. The benign and phishing source collections differ, which is a possible source of dataset artifacts even with balanced classes.

Quality checks: 0 blank cells, all values numeric, 1,240 extra identical full rows. Identical predictor vectors are grouped in one split. This does not establish disjoint website domains: original domain strings are absent. Frozen split files are near-balanced without row deletion. -1 appears in multiple fields and needs documented field-specific interpretation; an absent URL component is different from a failed external lookup.

Models are trained and evaluated; see reports/FINAL_RESULTS.md for measured results and limits. Models consume precomputed features; a live URL feature collector is not currently implemented.

The old bank dataset and its splits are superseded and remain recoverable from Git history. Do not mix old bank splits with the new classification task.
