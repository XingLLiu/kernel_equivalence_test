import jax
import numpy as np
import jax.numpy as jnp
from tqdm import tqdm, trange
from scipy.stats import norm
import seaborn as sns
import matplotlib.pyplot as plt

import src.metrics as metrics
import src.kernels as kernels
import src.bootstrap as bootstrap


def run_mmd_equiv_tests(
    Xs,
    Ys,
    alpha=0.05,
    theta=None,
    beta=None,
    kernel="RBF",
    bw="med",
    theta_prime=0.,
    bootstrap_method="general",
    run_permutation_test=False,
    verbose=True,
):
    assert len(Xs.shape) == 3, "Must be (batch, n, dim)"
    assert theta is not None or beta is not None, "Must provide either theta or beta"

    # kernel
    if kernel == "IMQ":
        kernel_class = kernels.IMQ
    elif kernel == "RBF":
        kernel_class = kernels.RBF
    elif kernel == "ED":
        kernel_class = kernels.EnergyDistKernel
    elif kernel == "linear":
        kernel_class = kernels.Linear

    # bootstrap method
    if bootstrap_method == "general":
        bootstrap_class = bootstrap.MMDBootstrapGeneral
    elif bootstrap_method == "equal_size":
        bootstrap_class = bootstrap.MMDBootstrap

    # set indicator for whether power method is used
    # cannot just use `theta` as an indicator as its value will be reset
    compute_theta_by_power = True if not theta else False

    res = {
        "method": [],
        "mmd2": [],
        "test_stat": [],
        "critical_val": [],
        "theta": [],
        "pval": [],
        "rej": [],
        "var": [],
    }

    iterator = range(len(Xs)) if not verbose else trange(len(Xs))
    for i in iterator:
        X = Xs[i]
        Y = Ys[i]

        # 1. equiv test
        if kernel in ["IMQ", "RBF"]:
            kernel_args = {"sigma_sq": None, "med_heuristic": True, "X": X, "Y": Y} if bw == "med" else {"sigma_sq": 2*bw}
        else:
            kernel_args = {}
        _kernel = kernel_class(**kernel_args)
        mmd = metrics.MMD(_kernel)

        # compute bootstrap samples
        boot = bootstrap_class(mmd, ndraws=1000)
        boot_stats, mmd_sq = boot.compute_bootstrap(X, Y)

        boot_stats = boot_stats**0.5
        mmd_nonsq = mmd_sq**0.5

        # compute radius if not specified
        theta, gamma_alpha = bootstrap.compute_theta(
            boot_stats, alpha, compute_theta_by_power, theta, beta, theta_prime,
        )

        test_stat = theta - mmd_nonsq
        pval_mmd = (1 + np.sum(boot_stats >= test_stat)) / (1 + len(boot_stats))
        rej = int(pval_mmd < alpha)

        # save results
        res["method"].append("equiv_mmd")
        res["mmd2"].append(mmd_sq.item())
        res["test_stat"].append(test_stat.item())
        res["critical_val"].append(gamma_alpha.item())
        res["theta"].append(theta)
        res["pval"].append(pval_mmd.item())
        res["rej"].append(rej)
        res["var"].append(None)

        # 2. normal test
        normal_test_stat, normal_critical_val, normal_rej, u_stat_var = mmd.normal_test_general(X, Y, theta, alpha)
        res["method"].append("normal_general_mmd")
        res["mmd2"].append(normal_test_stat.item())
        res["test_stat"].append(normal_test_stat.item())
        res["critical_val"].append(normal_critical_val.item())
        res["theta"].append(theta)
        res["pval"].append(None)
        res["rej"].append(normal_rej)
        res["var"].append(u_stat_var.item())

        # 3. standard permutation test
        if run_permutation_test:
            perm_test = bootstrap.MMDPermutation(mmd, ndraws=1000)
            pval_perm, critical_val_perm, test_stat_perm = perm_test.compute(X, Y, alpha)
            res["method"].append("perm_mmd")
            res["mmd2"].append(test_stat_perm.item())
            res["test_stat"].append(test_stat_perm.item())
            res["critical_val"].append(critical_val_perm.item())
            res["theta"].append(None)
            res["pval"].append(pval_perm.item())
            res["rej"].append(int(pval_perm < alpha))
            res["var"].append(None)

    return res


def process_res(
    res,
    pk,
    *,
    population_mmd_df=None,
    method="mmd",
):
    if method == "mmd":
        method_map = {
            "equiv_mmd": "E-MMD-Boot",
            "normal_general_mmd": "E-MMD-Normal",
            "perm_mmd": "MMD-Permutation",
        }
        discrepancy = "mmd2"
        ref_method="normal_general_mmd"
        mean_col = "mmd_mean"

    elif method == "ksd":
        method_map = {
            "equiv_ksd": "E-KSD-Boot",
            "normal_ksd": "E-KSD-Normal",
        }
        discrepancy = "ksd2"
        ref_method="normal_ksd"
        mean_col = "ksd_mean"

    if population_mmd_df is None:
        ref_df = res.loc[lambda x: x["method"].eq(ref_method)]
    else:
        ref_df = population_mmd_df

    # compute the mean of the column ksd2 in each group defined by pk
    res_df = (
        res.merge(
            ref_df.groupby(pk)
            [discrepancy]
            .mean()
            .reset_index(name=f"{discrepancy}_mean"),
            on=pk,
            how="left",
        )
        .assign(**{
            mean_col: lambda x: np.sqrt(np.clip(x[f"{discrepancy}_mean"], 0., None)),
            "method": lambda x: x["method"].map(method_map),
        })
    )
    return res_df


def compare_normal_approx(df, n, ref_method="normal_general_mmd"):
    norm_df = df.loc[lambda x: x["method"].eq(ref_method)].copy()
    # boot_df = df.loc[lambda x: x["method"].eq("equiv_mmd")].copy()

    normal_mean = norm_df.mmd2_mean.mean()
    normal_var = (
        (((norm_df.critical_val.to_numpy() - norm_df.theta**2) * n**0.5 / norm.ppf(0.05))**2 / 4).mean()
    ) * 4 / n
    normal_x = np.random.normal(size=10000, loc=normal_mean, scale=normal_var**0.5)

    print("empirical var", norm_df.mmd2.var())
    print("normal approx var", normal_var)

    sns.histplot(norm_df, x="mmd2", stat="density", label="empirical")
    sns.histplot(normal_x, stat="density", label="Normal approx.")

    emp_q = np.quantile(norm_df.mmd2, 0.95)
    norm_q = np.quantile(normal_x, 0.95)
    # boot_q = np.mean((boot_df.theta + boot_df.critical_val)**2)
    plt.axvline(emp_q, color="grey", linestyle="--", label="empirical quantile")
    plt.axvline(norm_q, color="k", linestyle="-.", label="normal approx. quantile")
    # plt.axvline(boot_q, color="brown", linestyle="-", label="bootstrap quantile")
    plt.legend()

    print("empirical quantile", emp_q)
    print("normal approx quantile", norm_q)
    # print("bootstrap quantile", boot_q)


def run_ksd_equiv_tests(
    Xs,
    scores,
    alpha=0.05,
    theta=None,
    beta=None,
    kernel="IMQ",
    bw="med",
    theta_prime=0.,
    verbose=True,
):
    assert len(Xs.shape) == 3, "Must be (batch, n, dim)"
    assert theta is not None or beta is not None, "Must provide either theta or beta"

    # kernel
    if kernel == "IMQ":
        kernel_class = kernels.IMQ
    elif kernel == "RBF":
        kernel_class = kernels.RBF
    elif kernel == "ED":
        kernel_class = kernels.EnergyDistKernel
    elif kernel == "linear":
        kernel_class = kernels.Linear

    # set indicator for whether power method is used
    # cannot just use `theta` as an indicator as its value will be reset
    compute_theta_by_power = True if not theta else False

    res = {
        "method": [],
        "ksd2": [],
        "test_stat": [],
        "critical_val": [],
        "theta": [],
        "pval": [],
        "rej": [],
        "var": [],
    }

    iterator = range(len(Xs)) if not verbose else trange(len(Xs))
    for i in iterator:
        X = Xs[i]
        score = scores[i]

        # 1. equiv test
        if kernel in ["IMQ", "RBF"]:
            kernel_args = {"sigma_sq": None, "med_heuristic": True, "X": X, "Y": X} if bw == "med" else {"sigma_sq": 2*bw}
        else:
            kernel_args = {}
        _kernel = kernel_class(**kernel_args)
        ksd = metrics.KSD(_kernel)

        # compute bootstrap samples
        boot = bootstrap.KSDBootstrap(ksd, ndraws=1000)
        boot_stats, ksd_sq = boot.compute_bootstrap(X, score)

        boot_stats = boot_stats**0.5
        ksd_nonsq = ksd_sq**0.5

        # compute radius if not specified
        theta, gamma_alpha = bootstrap.compute_theta(
            boot_stats, alpha, compute_theta_by_power, theta, beta, theta_prime,
        )

        test_stat = theta - ksd_nonsq
        pval = (1 + np.sum(boot_stats >= test_stat)) / (1 + len(boot_stats))
        rej = int(pval < alpha)

        # log results
        res["method"].append("equiv_ksd")
        res["ksd2"].append(ksd_sq.item())
        res["test_stat"].append(test_stat.item())
        res["critical_val"].append(gamma_alpha.item())
        res["theta"].append(theta)
        res["pval"].append(pval.item())
        res["rej"].append(rej)
        res["var"].append(None)

        # 2. normal test
        normal_test_stat, normal_critical_val, normal_rej, u_stat_var = ksd.normal_test(X, score, theta, alpha)
        res["method"].append("normal_ksd")
        res["ksd2"].append(normal_test_stat.item())
        res["test_stat"].append(normal_test_stat.item())
        res["critical_val"].append(normal_critical_val.item())
        res["theta"].append(theta)
        res["pval"].append(None)
        res["rej"].append(normal_rej)
        res["var"].append(u_stat_var.item())

    return res
