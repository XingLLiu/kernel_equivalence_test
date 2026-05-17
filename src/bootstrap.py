import jax
import numpy as np
import jax.numpy as jnp
from numpy.random import multinomial


class Bootstrap:
    """Base class for bootstrap tests.
    """

    def __init__(self, divergence, ndraws: int = 1000):
        """
        :param divergence: KSD object
        :param ndraws: number of bootstrap draws
        """
        self.divergence = divergence
        self.ndraws = ndraws

    def compute_bootstrap(self, X, Y):
        raise NotImplementedError

    def pval(self, X: jnp.array = None, return_boot: bool = False, return_stat: bool = False, score: jnp.ndarray = None):
        """Compute the p-value for the KSD test.

        :param X: numpy array of shape (n, d)
        :param Y: numpy array of shape (m, d)
        """
        boot_stats, test_stat = self.compute_bootstrap(X, X, score=score)
        pval = (1. + jnp.sum(boot_stats > test_stat)) / (self.ndraws + 1)
        if not return_boot and not return_stat:
            return pval
        elif return_stat and not return_boot:
            return pval, test_stat
        elif not return_stat and return_boot:
            return pval, boot_stats
        elif return_stat and return_boot:
            return pval, test_stat, boot_stats


class MMDBootstrap(Bootstrap):

    def __init__(self, divergence, ndraws: int = 1000):
        """
        @param mmd: MMD object
        @param ndraws: number of bootstrap draws
        """
        super().__init__(divergence, ndraws)

    def compute_bootstrap(self, X: jnp.array, Y: jnp.array, wild: bool = False):
        """
        Compute bootstrapped statistics.

        :param X: numpy array of shape (n, d)
        :param Y: numpy array of shape (m, d)
        :param degen: bool. Whether to center the multinomial weights by their mean. Set to True
            for the standard KSD test.
        """
        assert X.shape[-2] == Y.shape[-2], "X and Y must have the same sample size."

        # draw Rademacher rvs
        n = X.shape[-2]
        if not wild:
            r = multinomial(n, pvals=[1/n]*n, size=self.ndraws) - 1 # b, n
        else:
            r = np.random.choice([-1, 1], size=(self.ndraws, n)) # b, n

        # compute test stat
        gram_mat = self.divergence(X, Y, output_dim=2) # n, n
        self.gram_mat = gram_mat
        test_stat = jnp.sum(gram_mat) / (n**2)

        # compute bootstrap stats
        boot_stats = jnp.matmul(gram_mat, jnp.expand_dims(r, -1)) # b, n, n
        boot_stats = jnp.sum(jnp.squeeze(boot_stats, -1) * r, -1) / (n**2) # b

        return boot_stats, test_stat

    def pval(
        self,
        X: jnp.array,
        Y: jnp.ndarray,
        theta: float = None,
        theta_prime: float = 0.,
        beta: float = None,
        alpha: float = 0.05,
    ):
        boot_stats, mmd_sq = self.compute_bootstrap(X, Y)

        boot_stats = boot_stats**0.5
        mmd_nonsq = mmd_sq**0.5

        if not theta and not beta:
            raise ValueError("Must specify either the equivalence radius `theta`, or the desired Type-II error guarantee `beta`.")
        elif theta and beta:
            raise ValueError("Cannot specify both `theta` and `beta`. Please specify only one of the two.")
        elif beta and not theta:
            compute_theta_by_power = True
        else:
            compute_theta_by_power = False

        # compute radius if not specified
        theta, gamma_alpha = compute_theta(
            boot_stats, alpha, compute_theta_by_power, theta, beta, theta_prime,
        )
        self.theta = theta

        test_stat = theta - mmd_nonsq
        pval = (1 + np.sum(boot_stats >= test_stat)) / (1 + len(boot_stats))

        return pval.item()


class MMDBootstrapGeneral(MMDBootstrap):

    def compute_bootstrap(self, X: jnp.array, Y: jnp.array, wild: bool = False, debug: bool = False):
        """
        Compute bootstrapped statistics.

        :param X: numpy array of shape (n, d)
        :param Y: numpy array of shape (m, d)
        :param degen: bool. Whether to center the multinomial weights by their mean. Set to True
            for the standard KSD test.
        """
        # draw Rademacher rvs
        boot_stats_ls = []
        for sample in [X, Y]:
            size = sample.shape[-2]
            r = multinomial(size, pvals=[1/size]*size, size=self.ndraws) - 1 # b, size

            # compute test stat
            gram_mat = self.divergence.kernel(sample, sample) # size, size
            self.gram_mat = gram_mat

            # compute bootstrap stats
            boot_stats = jnp.matmul(gram_mat, jnp.expand_dims(r, -1)) # b, size, size
            boot_stats = jnp.sum(jnp.squeeze(boot_stats, -1) * r, -1) / (size**2) # b
            boot_stats_ls.append(boot_stats)

        if debug:
            return boot_stats_ls

        # squaring for consistency with the scale of the V-statistic test statistic
        boot_stats = (boot_stats_ls[0]**0.5 + boot_stats_ls[1]**0.5)**2 # b

        if jnp.isnan(boot_stats).any():
            Warning(
                "Bootstrap statistics contain NaNs. "
                "Check if the data is of a suitable scale so as to avoid numerical instability."
            )

        # compute test stat
        test_stat = self.divergence(X, Y)

        return boot_stats, test_stat


class MMDPermutation:
    """MMD permutation test with a V statistic estimator."""

    def __init__(self, divergence, ndraws: int = 1000):
        self.divergence = divergence
        self.ndraws = ndraws

    def compute(self, X: jnp.array, Y: jnp.array, alpha: float):
        n = X.shape[-2]
        m = Y.shape[-2]
        Z = jnp.concatenate([X, Y], axis=-2)
        gram_mat = self.divergence.kernel(Z, Z) # n+m, n+m

        perm_idx = jnp.array([
            np.random.permutation(n + m) for _ in range(self.ndraws)
        ]) # b, n+m
        X_idx = perm_idx[:, :n]
        Y_idx = perm_idx[:, n:]

        mmd2_perm = (
            jax.vmap(
                lambda a, b: self.divergence.vstat_from_gram_matrices(
                    gram_mat, a, b,
                ),
            )(X_idx, Y_idx)
        )

        # compute test stat
        test_stat = self.divergence(X, Y)

        pval = (1. + jnp.sum(mmd2_perm >= test_stat)) / (self.ndraws + 1)
        critical_val = np.quantile(mmd2_perm, 1 - alpha)

        return pval, critical_val, test_stat


class KSDBootstrap(Bootstrap):
    """Efron's bootstrap, also known as weighted bootstrap

    Huskova and Janssen (1993). Consistency of the Generalized Bootstrap for Degenerate U-statistics.
    """

    def __init__(self, divergence, ndraws: int = 1000):
        """
        :param mmd: MMD object
        :param ndraws: number of bootstrap draws
        """
        self.divergence = divergence
        self.ndraws = ndraws

    def compute_bootstrap(self, X: jnp.array, score: jnp.ndarray = None, wild: bool = False):
        """
        Compute bootstrapped statistics.

        :param X: numpy array of shape (n, d)
        :param Y: numpy array of shape (m, d)
        :param wild: bool. If False, use weighted/Efron's bootstrap. If True, use wild bootstrap.
        """
        # draw Rademacher rvs
        n = X.shape[-2]
        if not wild:
            # weighted/Efron's bootstrap
            r = multinomial(n, pvals=[1/n]*n, size=self.ndraws) - 1 # b, n
        else:
            # wild bootstrap
            r = np.random.choice([-1, 1], size=(self.ndraws, n)) # b, n

        # compute test stat
        vstat = self.divergence.vstat(X, score=score) # n, n
        self.gram_mat = vstat
        test_stat = jnp.sum(vstat) / (n**2)

        # compute bootstrap stats
        boot_stats = jnp.matmul(vstat, jnp.expand_dims(r, -1)) # b, n, n
        boot_stats = jnp.sum(jnp.squeeze(boot_stats, -1) * r, -1) / (n**2) # b

        # print(boot_stats)
        return boot_stats, test_stat

    def pval(
        self,
        X: jnp.array,
        score: jnp.ndarray,
        theta: float = None,
        theta_prime: float = 0.,
        beta: float = None,
        alpha: float = 0.05,
    ):
        boot_stats, ksd_sq = self.compute_bootstrap(X, score)

        boot_stats = boot_stats**0.5
        ksd_nonsq = ksd_sq**0.5

        if not theta and not beta:
            raise ValueError("Must specify either the equivalence radius `theta`, or the desired Type-II error guarantee `beta`.")
        elif theta and beta:
            raise ValueError("Cannot specify both `theta` and `beta`. Please specify only one of the two.")
        elif beta and not theta:
            compute_theta_by_power = True
        else:
            compute_theta_by_power = False

        # compute radius if not specified
        theta, gamma_alpha = compute_theta(
            boot_stats, alpha, compute_theta_by_power, theta, beta, theta_prime,
        )
        self.theta = theta

        test_stat = theta - ksd_nonsq
        pval = (1 + np.sum(boot_stats >= test_stat)) / (1 + len(boot_stats))
        return pval.item()


def compute_theta(boot_stats, alpha, compute_theta_by_power, theta=None, beta=None, theta_prime=0.):
    """Compute the equivalence boundary theta.

    Args:
        boot_stats : Bootstrap samples for the non-square MMD or KSD statistic.
    """
    gamma_alpha = jnp.percentile(boot_stats, 100 * (1 - alpha))
    if compute_theta_by_power:
        gamma_beta = jnp.percentile(boot_stats, 100 * (1 - beta))
        theta = theta_prime + gamma_alpha + gamma_beta
    return theta, gamma_alpha

