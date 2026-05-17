import numpy as np
import pandas as pd
import pickle
import os
import jax
jax.config.update("jax_enable_x64", True)

import src.exp_utils as exp_utils
import src.models as models

from pathlib import Path
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int)
parser.add_argument("--d", type=int, help="dimension")
parser.add_argument("--nrep", type=int)
parser.add_argument("--bw", type=float, default=None)
parser.add_argument("--theta", type=float, default=None)
parser.add_argument("--beta", type=float, default=None)
parser.add_argument("--gen", type=bool, default=False)
parser.add_argument("--dir", type=str, default="ksd_ms")
args = parser.parse_args()

args.bw = "med" if args.bw is None else args.bw

SAVE_DIR = f"data/{args.dir}"
Path(SAVE_DIR).mkdir(exist_ok=True, parents=True)


if __name__ == "__main__":
    np.random.seed(2025)

    n_ls = [args.n]
    dim = args.d

    # mean shifts
    mean_diffs = [0., 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8]

    # 1. generate data
    if args.gen:
        data = {}
        for mean_diff in mean_diffs:
            Xs, _, X_scores = models.gaussian_ms(
                shape_x=(args.nrep, args.n, dim),
                shape_y=(args.nrep, args.n, dim),
                mean_y=mean_diff,
            )
            data[mean_diff] = [Xs, X_scores]

        # save data
        pickle.dump(data, open(os.path.join(SAVE_DIR, f"data_n{args.n}_d{dim}.pkl"), "wb"))
        print("Saved to", SAVE_DIR)

    else:
        data = pickle.load(open(os.path.join(SAVE_DIR, f"data_n{args.n}_d{dim}.pkl"), "rb"))

    # 2. run experiment
    res = []
    for ms in mean_diffs:
        Xs, X_scores = data[ms]
        res_sub = exp_utils.run_ksd_equiv_tests(
            Xs=Xs,
            scores=X_scores,
            theta=args.theta,
            beta=args.beta,
        )
        res.append(pd.DataFrame(res_sub).assign(ms=ms))

    res = pd.concat(res, ignore_index=True)

    # 3. save results
    filename = f"ksd_n{args.n}_d{args.d}_theta{args.theta}.pkl"

    pickle.dump(res, open(os.path.join(SAVE_DIR, filename), "wb"))
    print("Saved to", os.path.join(SAVE_DIR, filename))
