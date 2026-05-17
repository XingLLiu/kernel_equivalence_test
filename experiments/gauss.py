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
parser.add_argument("--dir", type=str, default="ms")
args = parser.parse_args()

args.bw = "med" if args.bw is None else args.bw

SAVE_DIR = f"data/{args.dir}"
Path(SAVE_DIR).mkdir(exist_ok=True, parents=True)


if __name__ == "__main__":
    np.random.seed(2025)

    dim = args.d
    m = 2 * args.n

    # mean shifts
    # mean_diffs = [0., 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1., 2.]
    mean_diffs = [0., 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8]
    # mean_ls = [np.eye(dim)[0, :] * ss for ss in mean_diffs]

    # 1. generate data
    # mean_model = np.zeros((dim,)) # model
    # score_fn = lambda x: - (x - mean_model)

    if args.gen:
        data = {}
        for mean_diff in mean_diffs:
            Xs, Ys, _ = models.gaussian_ms(
                shape_x=(args.nrep, args.n, dim),
                shape_y=(args.nrep, m, dim),
                mean_y=mean_diff,
            )
            data[mean_diff] = [Xs, Ys]

        # save data
        pickle.dump(data, open(os.path.join(SAVE_DIR, f"data_n{args.n}_d{dim}.pkl"), "wb"))
        print("Saved to", SAVE_DIR)

    else:
        data = pickle.load(open(os.path.join(SAVE_DIR, f"data_n{args.n}_d{dim}.pkl"), "rb"))

    # 2. run experiment
    # specify theta
    # theta = 0.173627 # ms = 0.4
    # theta = 0.21396220421426376 # ms = 0.5
    # theta = 0.417074 # ms = 0.6
    res = []
    for ms in mean_diffs:
        Xs, Ys = data[ms]
        res_sub = exp_utils.run_mmd_equiv_tests(
            Xs=Xs,
            Ys=Ys,
            theta=args.theta,
            beta=args.beta,
            kernel="RBF",
            # bootstrap_method="equal_size",
        )
        res.append(pd.DataFrame(res_sub).assign(ms=ms))

    res = pd.concat(res, ignore_index=True)

    # 3. save results
    filename = f"mmd_n{args.n}_d{args.d}_theta{args.theta}.pkl"

    pickle.dump(res, open(os.path.join(SAVE_DIR, filename), "wb"))
    print("Saved to", os.path.join(SAVE_DIR, filename))
