# Identification of Planet Candidates in NASA's Kepler Data

I trained a random forest to rank Kepler transit signals for follow-up. On the test set, **82 of its top 100 signals were confirmed planets**, compared with **4** when ranked by signal-to-noise alone.

[Paper](Identification_of_Planet_Candidates_in_NASA_Kepler_Data.pdf) · [Kepler data](data/) · [Figures](figures/) · [Results](results/) · [Candidate shortlist](results/kepler_follow_up_top100.csv)

## Reproduce the results

With Python 3.12, run these commands from the project folder:

    python -m pip install -r requirements.txt
    python reproduce.py --verify

The script uses the included data, saves a fresh run in the reproduced folder, and checks the results against the published CSVs. It reproduces the archive rerun described in the paper.
