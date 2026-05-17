import numpy as np
import pandas as pd
import pickle
import os
import jax
jax.config.update("jax_enable_x64", True)

import src.exp_utils as exp_utils
import src.models as models
import src.mnist as mnist

from pathlib import Path
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int)
parser.add_argument("--m", type=int)
parser.add_argument("--nrep", type=int)
parser.add_argument("--bw", type=float, default=None)
parser.add_argument("--theta", type=float, default=None)
parser.add_argument("--beta", type=float, default=None)
parser.add_argument("--tol", type=float, default=None)
parser.add_argument("--gen", type=bool, default=False)
parser.add_argument("--dir", type=str, default="mnist")
args = parser.parse_args()

args.bw = "med" if args.bw is None else args.bw

if args.tol is None:
    theta = args.theta
    beta = args.beta
    SAVE_DIR = f"data/{args.dir}"
    filename = f"mmd_n{args.n}_theta{theta}_beta{beta}.pkl"
else:
    # set theta using tolerance
    k_max = 1.  # for RBF kernel
    theta = args.tol * (2 * k_max) ** 0.5
    beta = None
    SAVE_DIR = f"data/{args.dir}_contam"
    filename = f"mmd_n{args.n}_tol{args.tol}.pkl"

Path(SAVE_DIR).mkdir(exist_ok=True, parents=True)

digit1 = 1
digit2 = digit1
digit3 = 3

if __name__ == "__main__":
    np.random.seed(2025)

    n_ls = [args.n]

    # mixing ratio
    eps_ls = np.linspace(0., 1, 21)
    # eps_ls = [0.15]

    # 1. generate data
    if args.gen:
        data = {}
        for eps in eps_ls:
            data[eps] = mnist.create_experiment_data(
                digit1=digit1,
                digit2=digit1,
                digit3=digit3,
                eps=eps,
                n=args.n,
                m=args.m,
                nrep=args.nrep,
            )

        # save data
        pickle.dump(data, open(os.path.join(SAVE_DIR, f"data_n{args.n}.pkl"), "wb"))
        print("Saved to", SAVE_DIR)

    else:
        data = pickle.load(open(os.path.join(SAVE_DIR, f"data_n{args.n}.pkl"), "rb"))

    # 2. run experiment
    res = []
    for eps in eps_ls:
        Xs, Ys, _, _ = data[eps]
        res_sub = exp_utils.run_mmd_equiv_tests(
            Xs=Xs,
            Ys=Ys,
            theta=theta,
            beta=beta,
            kernel="RBF",
        )
        res.append(pd.DataFrame(res_sub).assign(eps=eps))

    res = pd.concat(res, ignore_index=True)

    # 3. save results
    res_save_dir = os.path.join(SAVE_DIR, filename)

    pickle.dump(res, open(res_save_dir, "wb"))
    print("Saved to", res_save_dir)
