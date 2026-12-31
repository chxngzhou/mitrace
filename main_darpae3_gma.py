import argparse
import random
import math
import operator
import numpy as np
import torch
import torch.nn as nn
import dgl.function as fn

from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score, precision_recall_curve, confusion_matrix

from data_utils import load_metadata, load_entity_level_dataset


class RandomizedWLE(nn.Module):

    class _Layer(nn.Module):
        def __init__(self, in_size:int, out_size:int, is_randomized:bool=False):
            super().__init__()

            if is_randomized:
                self.W1 = nn.Parameter(torch.empty(in_size, out_size))
                nn.init.normal_(self.W1, mean=0, std=out_size ** -0.5)
                self.W2 = nn.Parameter(torch.empty(in_size, out_size))
                nn.init.normal_(self.W2, mean=0, std=out_size ** -0.5)
            else:
                self.W1 = self.W2 = None

        def forward(self, g, x):
            with g.local_scope():
                x = (x - x.mean(dim=1, keepdim=True)) / (x.std(dim=1, keepdim=True) + 1e-9)

                g.srcdata['z'] = x
                g.update_all(fn.copy_u('z', 'm'), fn.mean('m', 'nbr_mean'))
                nbr_mean = g.dstdata['nbr_mean']
                if self.W1 is not None:
                    return x @ self.W1 + nbr_mean @ self.W2
                # We focus on neighborhood information to reduce sensitivity to graph manipulations.
                return nbr_mean

    def __init__(self, in_size:int, emb_size:int, n_layers:int):
        super().__init__()

        self.layers = nn.ModuleList()
        for _ in range(n_layers - 1):
            self.layers.append(self._Layer(in_size, in_size, is_randomized=False))
        self.layers.append(self._Layer(in_size, emb_size, is_randomized=False))

    def forward(self, g, x):
        for layer in self.layers:
            x = layer(g, x)
        return x
    

def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def perturb_graph(graph, malicious_nodes, attack, ratio, seed):
    if attack not in ("GFPA", "GSPA", "CGPA"):
        raise ValueError(f"Unknown attack: {attack}")
    if not math.isfinite(ratio) or not 0 <= ratio <= 1:
        raise ValueError("ratio must be finite and between 0 and 1")
    malicious = sorted({operator.index(node) for node in malicious_nodes})
    if malicious and (malicious[0] < 0 or malicious[-1] >= graph.num_nodes()):
        raise ValueError("malicious node IDs must be within this graph")

    budget = round(len(malicious) * ratio / (2 if attack == "CGPA" else 1))  # follow provguard
    if budget == 0:
        return graph
    malicious_set = set(malicious)
    benign = [node for node in range(graph.num_nodes()) if node not in malicious_set]
    if not benign:
        return graph

    rng = random.Random(seed)
    perturbed = graph.clone()
    if attack in ("GFPA", "CGPA"):
        selected = rng.sample(malicious, budget)
        attr = graph.ndata["attr"].clone()
        attr[selected] = graph.ndata["attr"][benign].mean(dim=0)
        perturbed.ndata["attr"] = attr

    if attack in ("GSPA", "CGPA"):
        src, dst = [], []
        for node in rng.sample(malicious, budget):
            neighbor = rng.choice(benign)
            src.extend((node, neighbor))
            dst.extend((neighbor, node))
        perturbed.add_edges(src, dst)

    return perturbed


def main_ensemble(args, seed):
    set_random_seed(seed)

    # prepare dataset
    metadata = load_metadata(args.dataset, base_dir="./data")
    malicious, _ = metadata['malicious']
    n_train_sets, n_test_sets = metadata['n_train'], metadata['n_test']
    input_size = metadata['node_feature_dim']

    # create encoder
    encoder = RandomizedWLE(input_size, args.emb_size, args.n_layers)
    encoder.eval()

    # get training embs
    with torch.no_grad():
        train_embs = []
        for i in range(n_train_sets):
            g = load_entity_level_dataset(args.dataset, 'train', i)
            z = encoder(g, g.ndata['attr'])
            train_embs.append(z.numpy())
    Z_train = np.concatenate(train_embs, axis=0)

    Z_mean, Z_std = Z_train.mean(axis=0), Z_train.std(axis=0) + 1e-12

    # get cluster centroids
    rand_indexes = list(range(Z_train.shape[0]))
    random.shuffle(rand_indexes)
    Z_ct = Z_train[rand_indexes][:min(200_000, Z_train.shape[0])]
    Z_ct = KMeans(n_clusters=args.n_clusters, random_state=seed).fit(Z_ct).cluster_centers_
    Z_ct = (Z_ct - Z_mean) / Z_std

    # evaluate on test data
    test_embs = []
    skip_benign = 0
    offset = 0
    with torch.no_grad():
        for i in range(n_test_sets):
            g = load_entity_level_dataset(args.dataset, 'test', i)

            # convert global node IDs to local IDs
            local_malicious = [node - offset for node in malicious
                               if offset <= node < offset + g.num_nodes()]
            # use the same perturbed graph across ensembles
            attacked = perturb_graph(g, local_malicious, args.attack_type,
                                     args.attack_ratio, args.seed + i * 999)
            z = encoder(attacked, attacked.ndata['attr']).numpy()
            test_embs.append(z)
            offset += g.num_nodes()
            if i < n_test_sets - 1:
                skip_benign += g.num_nodes()

    Z_test = np.concatenate(test_embs, axis=0)
    y_test = np.zeros(Z_test.shape[0])
    y_test[malicious] = 1

    # follow magic
    mask = (np.arange(Z_test.shape[0]) >= skip_benign) | (y_test == 1)
    Z_test = (Z_test[mask] - Z_mean) / Z_std
    y_test = y_test[mask]

    knn = NearestNeighbors(n_neighbors=1).fit(Z_ct)
    distances, _ = knn.kneighbors(Z_test)
    y_score = distances[:, 0]

    return y_test, y_score


def main(args):
    if args.n_ensembles < 1:
        raise ValueError("n_ensembles must be positive")

    scores = []
    for r in range(args.n_ensembles):
        print(f"Running ensemble {r + 1}/{args.n_ensembles}...")
        _seed = args.seed + 100 * (r + 1)
        y_test, _scores = main_ensemble(args, _seed)
        scores.append(_scores)

    y_score = np.vstack(scores).mean(axis=0)

    auc = roc_auc_score(y_test, y_score)
    precision, recall, thresholds = precision_recall_curve(y_test, y_score)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    best = np.argmax(f1[:-1])

    y_pred = (y_score >= thresholds[best]).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    fpr = fp / (fp + tn + 1e-9)

    print(f"\nFinal Results (Seed {args.seed}, {args.attack_type}, ratio={args.attack_ratio}):")
    print(f"AUC       : {auc:.4f}")
    print(f"Precision : {precision[best]:.4f}")
    print(f"Recall    : {recall[best]:.4f}")
    print(f"F1 Score  : {f1[best]:.4f}")
    print(f"FPR       : {fpr:.4f}")
    print(f"Confusion Matrix -> TP: {tp}, FP: {fp}, TN: {tn}, FN: {fn}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("cadets", "theia", "trace"), default="cadets")
    parser.add_argument("--emb_size", "--emb-size", type=int, default=16)
    parser.add_argument("--n_layers", "--n-layers", type=int, default=2)
    parser.add_argument("--n_clusters", "--n-clusters", type=int, default=50)
    parser.add_argument("--n_ensembles", "--n-ensembles", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--attack_type", "--attack-type", choices=("GFPA", "GSPA", "CGPA"), default="GSPA")
    parser.add_argument("--attack_ratio", "--attack-ratio", type=float, default=0.2)
    args = parser.parse_args()
    print(args)

    main(args)
