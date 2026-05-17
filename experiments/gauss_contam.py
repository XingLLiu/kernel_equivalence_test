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
parser.add_argument("--tol", type=float, default=None)
parser.add_argument("--gen", type=bool, default=False)
parser.add_argument("--dir", type=str, default="gauss_contam")
args = parser.parse_args()

args.bw = "med" if args.bw is None else args.bw

SAVE_DIR = f"data/{args.dir}"
Path(SAVE_DIR).mkdir(exist_ok=True, parents=True)

# set theta using tolerance
k_max = 1.  # for RBF kernel
theta = args.tol * (2 * k_max) ** 0.5

if __name__ == "__main__":
    np.random.seed(2025)

    n_ls = [args.n]
    dim = args.d

    # mean shifts
    eps_ls = np.linspace(0., 0.25, 11)

    # 1. generate data
    if args.gen:
        data = {}
        for eps in eps_ls:
            Xs, Ys = models.gaussian_contam(
                shape_x=(args.nrep, args.n, dim),
                shape_y=(args.nrep, args.n, dim),
                eps=eps,
                contam_scale=10.,
            )
            data[eps] = [Xs, Ys]

        # save data
        pickle.dump(data, open(os.path.join(SAVE_DIR, f"data_n{args.n}_d{dim}.pkl"), "wb"))
        print("Saved to", SAVE_DIR)

    else:
        data = pickle.load(open(os.path.join(SAVE_DIR, f"data_n{args.n}_d{dim}.pkl"), "rb"))

    # 2. run experiment
    res = []
    for eps in eps_ls:
        Xs, Ys = data[eps]
        res_sub = exp_utils.run_mmd_equiv_tests(
            Xs=Xs,
            Ys=Ys,
            theta=theta,
            kernel="RBF",
            # bootstrap_method="equal_size",
        )
        res.append(pd.DataFrame(res_sub).assign(eps=eps))

    res = pd.concat(res, ignore_index=True)

    # 3. save results
    filename = f"mmd_n{args.n}_d{args.d}_tol{args.tol}.pkl"

    pickle.dump(res, open(os.path.join(SAVE_DIR, filename), "wb"))
    print("Saved to", os.path.join(SAVE_DIR, filename))
