"""Select one ad uniformly per impression and sum observed rewards."""

import random

import matplotlib.pyplot as plt
import pandas as pd


def select_ads(rewards, seed=42):
    rows, columns = rewards.shape
    if not rows or not columns:
        raise ValueError("Expected at least one impression and ad.")
    rng = random.Random(seed)
    selected = [rng.randrange(columns) for _ in range(rows)]
    return selected, rewards[range(rows), selected].sum()


if __name__ == "__main__":
    rewards = pd.read_csv('Ads_CTR_Optimisation.csv').to_numpy()
    ads, reward = select_ads(rewards)
    print("Total reward:", reward)
    plt.hist(ads, bins=[i - 0.5 for i in range(rewards.shape[1] + 1)])
    plt.title('Histogram of ad selections')
    plt.xlabel('Ad index')
    plt.ylabel('Number of selections')
    plt.show()
