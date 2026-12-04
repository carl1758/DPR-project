import numpy as np

def paired_bootstrap(scores_a, scores_b, n_resamples=10000, seed=0):
    scores_a = np.array(scores_a, dtype=float)
    scores_b = np.array(scores_b, dtype=float)

    diff = scores_b - scores_a 
    n_queries = len(diff)

    diff = scores_b - scores_a
    rng = np.random.default_rng(seed)

    means = np.zeros(n_resamples)
    for i in range(n_resamples):
        indices = rng.integers(0, len(diff), size=len(diff))
        means[i] = diff[indices].mean()

    conf_int = np.percentile(means, [2.5, 97.5])
    p_val = (means <= 0).mean()


    return diff.mean(), conf_int, p_val
