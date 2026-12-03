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

Code for evaluating the robustness of Mitrace against graph manipulation attacks will be released in December 2026.
