from re import A
import jax.numpy as jnp
from scipy.stats import norm


class MMD:

    def __init__(self, kernel):
        self.kernel = kernel

    def __call__(self, X, Y, output_dim: int = 1):
        """
        :param X: numpy array of shape (n, d)
        :param Y: numpy array of shape (m, d)

        :return: numpy array of shape (1,)
        """
        K_XX = self.kernel(X, X) # n, n
        K_YY = self.kernel(Y, Y) # m, m
        K_XY = self.kernel(X, Y) # n, m
        K_YX = K_XY.T # m, n

        if output_dim == 2:
            assert X.shape[-2] == Y.shape[-2]
            # assert False, "This is wrong"
            res = K_XX + K_YY - K_XY - K_YX
            return res

        n, m = X.shape[-2], Y.shape[-2]
        term1 = jnp.sum(K_XX)
        term2 = jnp.sum(K_YY)
        term3 = jnp.sum(K_XY)
        term4 = jnp.sum(K_YX)
        res = term1 / n**2 + term2 / m**2 - (term3 + term4) / (n * m)
        return res

    def ustat(self, X, Y):
        K_XX = self.kernel(X, X) # n, n
        K_YY = self.kernel(Y, Y) # m, m
        K_XY = self.kernel(X, Y) # n, m
        K_YX = K_XY.T # m, n

        n, m = X.shape[-2], Y.shape[-2]

        term1 = (jnp.sum(K_XX) - jnp.trace(K_XX)) / (n * (n - 1))
        term2 = (jnp.sum(K_YY) - jnp.trace(K_YY)) / (m * (m - 1))
        term3 = jnp.sum(K_XY) / (n * m)
        term4 = jnp.sum(K_YX) / (n * m)
        u_stat = term1 + term2 - term3 - term4

        return u_stat

    def vstat_from_gram_matrices(self, K, X_idx, Y_idx):
        K_XX = K[jnp.ix_(X_idx, X_idx)]
        K_YY = K[jnp.ix_(Y_idx, Y_idx)]
        K_XY = K[jnp.ix_(X_idx, Y_idx)]

        n = K_XX.shape[0]
        m = K_YY.shape[0]
        term_xy = jnp.sum(K_XY) / (n * m)
        term_xx = jnp.sum(K_XX) / (n**2)
        term_yy = jnp.sum(K_YY) / (m**2)

        return term_xx + term_yy - 2 * term_xy

    def var_u_stat(self, X, Y):
        n, m = X.shape[-2], Y.shape[-2]
        assert n == m, "Only implemented for n == m"

        K_XX = self.kernel(X, X) # n, n
        K_YY = self.kernel(Y, Y) # m, m
        K_XY = self.kernel(X, Y) # n, m
        K_YX = K_XY.T # m, n

        mmd_kernel = K_XX + K_YY - K_XY - K_YX # n, m

        u_nodiag = mmd_kernel.at[jnp.diag_indices(n)].set(0.)
        g = jnp.sum(u_nodiag, axis=-1) / (n - 1) # n
        mmd2 = jnp.sum(g, axis=-1) / n

        mk = jnp.sum((g - mmd2)**2) / n

        return mk

    def mmd_kernel(self, Z1, Z2):
        """
            Z1, Z2: (1, 2) Each row contains (X, Y)
        """

        X, Y = Z1[:, :1], Z1[:, 1:]
        Xp, Yp = Z2[:, :1], Z2[:, 1:]

        K_XX = self.kernel(X, Xp)
        K_YY = self.kernel(Y, Yp)
        K_XY_1 = self.kernel(X, Y)
        K_XY_2 = self.kernel(Xp, Yp)

        mmd_kernel = K_XX + K_YY - K_XY_1 - K_XY_2 # n, m
        return mmd_kernel

    def normal_test(self, X, Y, theta, alpha):
        assert X.shape[-2] == Y.shape[-2], "X and Y must have the same sample size."
        n = X.shape[-2]

        mmd2_u = self.ustat(X, Y)
        mmd_cond_var = self.var_u_stat(X, Y)
        normal_var = 4 * mmd_cond_var / n
        critical_val = theta**2 + norm.ppf(alpha) * (normal_var)**0.5
        rej = int(mmd2_u <= critical_val)

        return mmd2_u, critical_val, rej, normal_var

    def normal_test_general(self, X, Y, theta, alpha):

        mmd2_u = self.ustat(X, Y)
        u_stat_var = self.var_jackknife(X, Y)
        critical_val = theta**2 + norm.ppf(alpha) * u_stat_var**0.5
        rej = int(mmd2_u <= critical_val)

        return mmd2_u, critical_val, rej, u_stat_var

    def _var_jackknife_single(self, K_XX, K_YY, K_XY):
        n = K_XX.shape[-1]
        m = K_YY.shape[-1]

        # inner term
        q_term1 = (jnp.sum(K_XX, -1) - jnp.diag(K_XX)) / (n - 1) # n
        q_term2 = (jnp.sum(K_YY) - jnp.diag(K_YY).sum()) / (m * (m - 1))
        q_term3 = jnp.sum(K_XY, -1) / m # n
        q_term4 = (jnp.sum(K_XY) - jnp.sum(K_XY, -1)) / ((n - 1) * m) # n
        q = q_term1 + q_term2 - q_term3 - q_term4 # n

        # variance
        assert q.shape == (n,)
        q_mean = jnp.mean(q)
        var = jnp.sum((q - q_mean)**2) / (n - 1)
        return var

    def var_jackknife(self, X, Y):
        n, m = X.shape[-2], Y.shape[-2]

        K_XX = self.kernel(X, X)
        K_YY = self.kernel(Y, Y)
        K_XY = self.kernel(X, Y)

        var_X = self._var_jackknife_single(K_XX, K_YY, K_XY)
        var_Y = self._var_jackknife_single(K_YY, K_XX, K_XY.T)

        u_stat_var = 4 * (var_X / n + var_Y / m)
        return u_stat_var

    def gauss_population_mmd2(self, dim, mu_norm, bw_sq):
        mu_norm_sq = mu_norm**2
        res = 2 * (bw_sq / (2 + bw_sq))**(dim / 2) * (
            1 - jnp.exp(- 1 / (2 * (2 + bw_sq)) * mu_norm_sq)
        )
        return res.item()


class KSD:
    """Class for Kernel Stein Discrepancy.
    """
    def __init__(
        self,
        kernel,
    ):
        """
        :param kernel: A kernels.Kernel object
        :param score_fn: Optional. A callable function that computes the score function.
            If not give, scores must be provided when calling the class to evaluate the KSD.
        """
        self.k = kernel

    def __call__(self, X: jnp.array, score: jnp.array, output_dim: int = 1):
        return self.vstat(X=X, score=score, output_dim=output_dim)

    def vstat(self, X: jnp.array, output_dim: int = 2, score: jnp.array = None):
        """Compute the V-statistic of the KSD.

        :param X: jnp.array of shape (n, dim)
        :param Y: jnp.array of shape (m, dim)
        :param output_dim: int, 1 or 2. If 1, then the KSD estimate is returned. If 2, then the Gram matrix
            of shape (n, m) is returned.
        :param score: jnp.array of shape (n, dim). If provided, the score values are used to compute the KSD.
        """
        return self.u_p(X=X, score=score, output_dim=output_dim, vstat=True)

    def u_p(self, X: jnp.array, score: jnp.array, output_dim: int = 1, vstat: bool = False):
        """Compute the KSD

        :param X: jnp.array of shape (n, dim)
        :param Y: jnp.array of shape (m, dim)
        :param output_dim: int, 1 or 2. If 1, then the KSD estimate is returned. If 2, then the Gram matrix
            of shape (n, m) is returned.
        :param vstat: bool. If True, the V-statistic is returned. Otherwise the U-statistic is returned.
        :param score: jnp.array of shape (n, dim). If provided, the score values are used to compute the KSD.
        """
        assert score.shape == X.shape
        Y = X
        score_X = score
        score_Y = score
        n = X.shape[-2]

        # median heuristic
        if self.k.med_heuristic:
            self.k.bandwidth(X, Y)

        # kernel
        K_XY = self.k(X, Y) # n x m
        grad_K_Y = self.k.grad_second(X, Y) # n x m x dim
        grad_K_X = self.k.grad_first(X, Y) # n x m x dim
        gradgrad_K = self.k.gradgrad(X, Y) # n x m

        # term 1
        term1_mat = jnp.matmul(score_X, jnp.moveaxis(score_Y, (-1, -2), (-2, -1))) * K_XY # n x m
        # term 2
        term2_mat = jnp.expand_dims(score_X, -2) * grad_K_Y # n x m x dim
        term2_mat = jnp.sum(term2_mat, axis=-1)

        # term3
        term3_mat = jnp.expand_dims(score_Y, -3) * grad_K_X # n x m x dim
        term3_mat = jnp.sum(term3_mat, axis=-1)

        # term4
        term4_mat = gradgrad_K

        u_p = term1_mat + term2_mat + term3_mat + term4_mat

        if not vstat:
            # remove diagonal
            u_p = u_p.at[jnp.diag_indices(n)].set(0.)
            denom = (n * (n - 1))
        else:
            denom = n ** 2

        if output_dim == 1:
            ksd = jnp.sum(u_p, axis=(-1, -2)) / denom
            return ksd

        elif output_dim == 2:
            return u_p

    def normal_test(self, X: jnp.array, score: jnp.array, theta: float, alpha: float):
        n = X.shape[-2]

        mmd2_u = self.u_p(X, score, output_dim=1, vstat=False)
        mmd_cond_var = self.var_u_stat(X, score)
        normal_var = 4 * mmd_cond_var / n
        critical_val = theta**2 + norm.ppf(alpha) * (normal_var)**0.5
        rej = int(mmd2_u <= critical_val)

        return mmd2_u, critical_val, rej, normal_var

    def var_u_stat(self, X, score):
        n = X.shape[-2]

        u_nodiag = self.u_p(X, score, output_dim=2, vstat=False) # n, m
        g = jnp.sum(u_nodiag, axis=-1) / (n - 1) # n
        u_stat = jnp.sum(g, axis=-1) / n

        mk = jnp.sum((g - u_stat)**2) / n

        return mk

    def cross_u_stat_test(self, X: jnp.array, score: jnp.array, theta: float, alpha: float):
        # not in use
        n = X.shape[-2]
        n1 = n // 2
        gram_mat = self.u_p(X=X, score=score, vstat=False, output_dim=2)
        idx1 = jnp.arange(n1)
        idx2 = jnp.arange(n1, n)
        f_h = jnp.sum(gram_mat[idx1, idx2], -1) / (n - n1) # n1
        mean_f_h = jnp.sum(f_h) / n1
        var = jnp.sum((f_h - mean_f_h)**2) / n1
        test_stat = jnp.sum(f_h) / (var * n1)**0.5

        # # test
        # critical_val = theta**2 + norm.ppf(alpha) * (normal_var)**0.5
        # rej = int(mmd2_u <= critical_val)

        return test_stat, mean_f_h, var

