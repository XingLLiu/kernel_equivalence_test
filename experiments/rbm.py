import numpy as np
import pandas as pd
import pickle
import os
import jax
import jax.numpy as jnp
from tqdm import trange
jax.config.update("jax_enable_x64", True)

import src.exp_utils as exp_utils
from kgof import data as kgof_data

from pathlib import Path
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int)
parser.add_argument("--d", type=int, help="dimension")
parser.add_argument("--hdim", type=int, help="hidden dimension")
parser.add_argument("--nrep", type=int)
parser.add_argument("--bw", type=float, default=None)
parser.add_argument("--theta", type=float, default=None)
parser.add_argument("--beta", type=float, default=None)
parser.add_argument("--seed", type=int, default=2025)
parser.add_argument("--gen", type=bool, default=False)
parser.add_argument("--dir", type=str, default="mmd_rbm")
args = parser.parse_args()

args.bw = "med" if args.bw is None else args.bw

SAVE_DIR = f"data/{args.dir}"
Path(SAVE_DIR).mkdir(exist_ok=True, parents=True)


if __name__ == "__main__":
    np.random.seed(args.seed)
    key = jax.random.key(args.seed)

    dim = args.d
    m = int(1e5)

    # mean shifts
    std_ls = [0., 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 1., 5., 10.]

    # 1. generate data
    if args.gen:

        data = {}
        keys = jax.random.split(key, len(std_ls))
        for _key, std in zip(keys, std_ls):
            _keys = jax.random.split(_key, 5)

            b_model = jax.random.normal(_keys[0], shape=(dim,))
            b_sample = b_model + jax.random.normal(_keys[1], shape=(dim,)) * std
            c = jax.random.normal(_keys[2], shape=(args.hdim,))
            B = jax.random.bernoulli(_keys[3], shape=(dim, args.hdim)).astype(jnp.float32) * 2 - 1.
            rbm_sampler = kgof_data.DSGaussBernRBM(B, b_sample, c)
            rbm_model = kgof_data.DSGaussBernRBM(B, b_model, c)

            # generate raw data
            nrep_keys = jax.random.split(_keys[4], (args.nrep, 2))
            nrep_seed = jax.random.key_data(nrep_keys)
            Xs = jnp.empty((args.nrep, args.n, dim))
            Ys = jnp.empty((args.nrep, m, dim))
            print("Sampling data")
            for i in trange(args.nrep):
                X = rbm_sampler.sample(args.n*10, seed=nrep_seed[i, 1]).data()
                X = X[::10] # thinning
                Xs = Xs.at[i].set(X)

                Y = rbm_model.sample(m*5, seed=nrep_seed[i, 2]).data()
                Y = Y[::5] # thinning
                Ys = Ys.at[i].set(Y)

            data[std] = [Xs, Ys]

        # save data
        pickle.dump(data, open(os.path.join(SAVE_DIR, f"data_n{args.n}_d{dim}_h{args.hdim}.pkl"), "wb"))
        print("Saved to", SAVE_DIR)

    else:
        data = pickle.load(open(os.path.join(SAVE_DIR, f"data_n{args.n}_d{dim}_h{args.hdim}.pkl"), "rb"))
    # 2. run experiment
    res = []
    for std in std_ls:
        Xs, Ys = data[ms]
        res_sub = exp_utils.run_mmd_equiv_tests(
            Xs=Xs,
            Ys=Ys,
            theta=args.theta,
            beta=args.beta,
            kernel="RBF",
        )
        res.append(pd.DataFrame(res_sub).assign(std=std))

    res = pd.concat(res, ignore_index=True)

    # 3. save results
    filename = f"ksd_n{args.n}_d{args.d}_h{args.hdim}_theta{args.theta}.pkl"

    pickle.dump(res, open(os.path.join(SAVE_DIR, filename), "wb"))
    print("Saved to", os.path.join(SAVE_DIR, filename))
