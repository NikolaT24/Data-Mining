"""Binary movie ratings with a restricted Boltzmann machine (MovieLens 100K)."""

import argparse
from pathlib import Path

import numpy as np
import torch


def read_ratings(path):
    # MovieLens files have no header. The last column is a timestamp.
    rows = np.loadtxt(path, dtype=int, usecols=(0, 1, 2), ndmin=2)
    if not len(rows) or (rows < 1).any() or (rows[:, 2] > 5).any():
        raise ValueError(f"{path} requires positive user/movie IDs and ratings from 1 to 5")
    return rows


def load_split(directory):
    train = read_ratings(directory / "u1.base")
    test = read_ratings(directory / "u1.test")
    shape = np.maximum(train[:, :2].max(axis=0), test[:, :2].max(axis=0))

    def convert(rows):
        ratings = np.full(shape, -1, dtype=np.float32)
        user, movie, rating = rows.T
        ratings[user - 1, movie - 1] = rating >= 3
        return torch.from_numpy(ratings)

    return convert(train), convert(test)


class RBM:
    def __init__(self, nv, nh):
        self.W = torch.randn(nh, nv) * 0.01
        self.a = torch.zeros(1, nh)
        self.b = torch.zeros(1, nv)

    def sample_h(self, x):
        probabilities = torch.sigmoid(x @ self.W.T + self.a)
        return probabilities, torch.bernoulli(probabilities)

    def sample_v(self, y):
        probabilities = torch.sigmoid(y @ self.W + self.b)
        return probabilities, torch.bernoulli(probabilities)

    def train(self, v0, vk, ph0, phk, learning_rate=0.1):
        # The weight matrix is hidden units by movies.
        step = learning_rate / len(v0)
        self.W += step * (ph0.T @ v0 - phk.T @ vk)
        self.b += step * (v0 - vk).sum(dim=0)
        self.a += step * (ph0 - phk).sum(dim=0)


def train_epoch(rbm, ratings, batch_size=100):
    total_error = 0.0
    count = 0
    for batch in ratings.split(batch_size):
        observed = batch >= 0
        if not observed.any():
            continue
        v0 = batch.clamp_min(0)
        vk = v0
        ph0, _ = rbm.sample_h(v0)
        for _ in range(10):
            _, hidden = rbm.sample_h(vk)
            _, vk = rbm.sample_v(hidden)
            vk[~observed] = 0
        phk, _ = rbm.sample_h(vk)
        rbm.train(v0, vk, ph0, phk)
        total_error += (v0 - vk).abs()[observed].sum().item()
        count += observed.sum().item()
    if not count:
        raise ValueError("No training ratings")
    return total_error / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path("ml-100k"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    try:
        train, test = load_split(args.directory)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    torch.manual_seed(args.seed)
    rbm = RBM(train.shape[1], 100)
    for epoch in range(1, args.epochs + 1):
        print(f"Epoch {epoch} reconstruction error: {train_epoch(rbm, train):.4f}")

    hidden, _ = rbm.sample_h(train.clamp_min(0))
    probabilities, _ = rbm.sample_v(hidden)
    observed = test >= 0
    mae = (probabilities - test).abs()[observed].mean().item()
    print(f"Test mean absolute error: {mae:.4f}")


if __name__ == "__main__":
    main()
