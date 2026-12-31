# MiTrace

Code for **Sometimes Less is More: A Minimalist Approach to Neighborhood-level Provenance-based Intrusion Detection**.

## Environment

- Python 3.9.18
- NumPy 1.23.5
- PyTorch 2.3.0
- DGL 1.1.3
- scikit-learn 1.4.2

The code runs on CPU.

## Usage

```bash
bash run.sh
```

Recommended settings are listed in the script comments. By default, the script runs Theia with seeds 0–9 and saves the output to `logs/`.

Notably, we found that replacing MiTrace's encoder with an untrained, randomly initialized two-layer GAT (with ReLU after the first layer) also yields competitive results (see [main_darpae3_ugat.py](main_darpae3_ugat.py)).

We have also evaluated MiTrace for node-level and graph-level detection. Related code and results will be released alongside our future work.

## Robustness to Graph Manipulation Attacks

Following [ProvGuard](https://github.com/anyuan1999/ProvGuard), we evaluate MiTrace against three evasion attacks (GFPA, GSPA, and CGPA). Only the test graphs are perturbed.

```bash
python main_darpae3_gma.py --dataset cadets --attack_type GSPA --attack_ratio 0.2
```
