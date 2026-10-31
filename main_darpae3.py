import argparse
import random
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
                return x + nbr_mean

    def __init__(self, in_size:int, emb_size:int, n_layers:int):
        super().__init__()

        self.layers = nn.ModuleList()
        for _ in range(n_layers - 1):
            self.layers.append(self._Layer(in_size, in_size, is_randomized=False))
        self.layers.append(self._Layer(in_size, emb_size, is_randomized=True))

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


def main_ensemble(args,  seed):
    set_random_seed(seed)

    # prepare dataset
    metadata = load_metadata(args.dataset, base_dir="./data")
    malicious, _ = metadata['malicious']
    n_train_sets, n_test_sets = metadata['n_train'], metadata['n_test']
    input_size = metadata['node_feature_dim']

    # create encoder
    encoder = RandomizedWLE(input_size, args.emb_size, args.n_layers)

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
    with torch.no_grad():
        for i in range(n_test_sets):
            g = load_entity_level_dataset(args.dataset, 'test', i)
            z = encoder(g, g.ndata['attr'])
            test_embs.append(z.numpy())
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
    best = np.argmax(f1[:-1])  # The final PR point has no corresponding threshold.

    y_pred = (y_score >= thresholds[best]).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    fpr = fp / (fp + tn + 1e-9)

    print(f"\nFinal Results (Seed {args.seed}):")
    print(f"AUC       : {auc:.4f}")
    print(f"Precision : {precision[best]:.4f}")
    print(f"Recall    : {recall[best]:.4f}")
    print(f"F1 Score  : {f1[best]:.4f}")
    print(f"FPR       : {fpr:.4f}")
    print(f"Confusion Matrix -> TP: {tp}, FP: {fp}, TN: {tn}, FN: {fn}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("cadets", "theia", "trace"), default="trace")
    parser.add_argument("--emb_size", "--emb-size", type=int)
    parser.add_argument("--n_layers", "--n-layers", type=int)
    parser.add_argument("--n_clusters", "--n-clusters", type=int, default=500)
    parser.add_argument("--n_ensembles", "--n-ensembles", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(args)

    main(args)

    # python main_darpae3.py --dataset cadets --emb_size 64 --n_layers 3
    # python main_darpae3.py --dataset theia --emb_size 16 --n_layers 2
    # python main_darpae3.py --dataset trace --emb_size 16 --n_layers 3
