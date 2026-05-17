import jax
import jax.numpy as jnp


def l2norm(X, Y):
    """Compute \\|X - Y\\|_2^2 of tensors X, Y
    Args:
        X: Tensors of shape (..., n, dim)
        Y: Tensors of shape (..., m, dim)
    """
    XY = jnp.matmul(X, jnp.moveaxis(Y, (-1, -2), (-2, -1))) # n x m
    XX = jnp.matmul(X, jnp.moveaxis(X, (-1, -2), (-2, -1)))
    XX = jnp.expand_dims(jnp.diagonal(XX, axis1=-2, axis2=-1), axis=-1) # n x 1
    YY = jnp.matmul(Y, jnp.moveaxis(Y, (-1, -2), (-2, -1)))
    YY = jnp.expand_dims(jnp.diagonal(YY, axis1=-2, axis2=-1), axis=-2) # 1 x m

    dnorm2 = -2 * XY + XX + YY
    return dnorm2

def median_heuristic(dnorm2):
    """Compute median heuristic med(\\|X_i - X_j\\|_2^2, 1 \\leq i < j \\leq n).

    :param dnorm2: (n, n) tensor of \\|X_i - Y_j\\|_2^2
    """
    ind_array = jnp.triu(jnp.ones_like(dnorm2), k=1) == 1
    med_heuristic = jnp.percentile(dnorm2[ind_array], 50.0)
    return med_heuristic


class Kernel(object):
    """A kernel class need to have the following methods:
        __call__: k(x, y)
        grad_first: \nabla_x k(x, y)
        grad_second: \nabla_y k(x, y)
        gradgrad: \nabla_x \nabla_y k(x, y)
    """

    def __call__(self, X, Y):
        """Compute k(x, y)

        :param X: jnp.array of shape (..., n, dim)
        :param Y: jnp.array of shape (..., m, dim)

        :return jnp.array of shape (..., n, m)
        """
        raise NotImplementedError

    def grad_first(self, X: jnp.array, Y: jnp.array):
        """Compute \nabla_x k(x, y) wrt the first argument.

        :param X: jnp.array of shape (..., n, dim)
        :param Y: jnp.array of shape (..., m, dim)

        :return jnp.array of shape (..., n, m, dim)
        """
        raise NotImplementedError

    def grad_second(self, X: jnp.array, Y: jnp.array):
        """Compute \nabla_x k(x, y) wrt the first argument.

        :param X: jnp.array of shape (..., n, dim)
        :param Y: jnp.array of shape (..., m, dim)

        :return jnp.array of shape (..., n, m, dim)
        """
        raise NotImplementedError

    def gradgrad(self, X: jnp.array, Y: jnp.array):
        """Compute \nabla_x^\top \nabla_y k(x, y).

        :param X: jnp.array of shape (..., n, dim)
        :param Y: jnp.array of shape (..., m, dim)

        :return jnp.array of shape (..., n, m)
        """
        raise NotImplementedError


class RBF(Kernel):
    """RBF kernel k(x, y) = exp(-\\|x - y\\|_2^2 / \\sigma^2)
    """

    def __init__(self, sigma_sq=None, med_heuristic=False, X=None, Y=None):
        """
        :param sigma_sq: float, squared bandwidth parameter \\sigma^2
        :param med_heuristic: bool, whether to use median heuristic for bandwidth. If True,
            X, Y must be provided to compute the median heuristic.
        :param X: jnp.array of shape (..., n, dim)
        :param Y: jnp.array of shape (..., m, dim)
        """
        super().__init__()
        self.sigma_sq = sigma_sq
        self.med_heuristic = med_heuristic

        if med_heuristic:
            assert X is not None and Y is not None, "Need to provide X, Y for med heuristic"
            self.bandwidth(X, Y)

    def bandwidth(self, X, Y):
        """Compute med heuristic for bandwidth
        """
        dnorm2 = l2norm(X, Y)
        med_heuristic_sq = median_heuristic(dnorm2)
        sigma2 = med_heuristic_sq
        self.sigma_sq = sigma2

    def __call__(self, X, Y):
        dnorm2 = l2norm(X, Y)
        sigma2_inv = 1.0 / (self.sigma_sq + 1e-12)
        sigma2_inv = jnp.expand_dims(jnp.expand_dims(sigma2_inv, -1), -1)
        K_XY = jnp.exp(- sigma2_inv * dnorm2)

        return K_XY

    def grad_first(self, X: jnp.array, Y: jnp.array):
        return -self.grad_second(X, Y)

    def grad_second(self, X: jnp.array, Y: jnp.array):
        sigma2_inv = 1 / (1e-12 + self.sigma_sq)
        K = jnp.expand_dims(jnp.exp(- l2norm(X, Y) * sigma2_inv), -1) # n x m x 1
        # diff_{ijk} = y^i_j - x^i_k
        Yp = jnp.expand_dims(Y, -3) # 1 x m x dim
        Xp = jnp.expand_dims(X, -2) # n x 1 x dim
        diff = Yp - Xp # n x m x dim
        # compute grad_K
        grad_K_XY = - 2 * sigma2_inv * diff * K # n x m x dim
        return self.scale * grad_K_XY

    def gradgrad(self, X: jnp.array, Y: jnp.array):
        # Gram matrix
        sigma2_inv = 1 / (1e-12 + self.sigma_sq)
        diff_norm_sq = l2norm(X, Y) # n x m
        K = jnp.exp(-l2norm(X, Y) * sigma2_inv) # n x m
        term1 = 2 * sigma2_inv * X.shape[-1]
        term2 = - 4 * sigma2_inv ** 2 * diff_norm_sq # n x m
        gradgrad_tr = (term1 + term2) * K # n x m
        return self.scale * gradgrad_tr


class IMQ(Kernel):
    """IMQ kernel k(x, y) = (1 + \\|x - y\\|_2^2 / \\sigma^2)^\\beta
    """

    def __init__(self, sigma_sq=None, beta=-0.5, med_heuristic=False, X=None, Y=None):
        """
        :param sigma_sq: float, squared bandwidth parameter \\sigma^2
        :param med_heuristic: bool, whether to use median heuristic for bandwidth. If True,
            X, Y must be provided to compute the median heuristic.
        :param X: jnp.array of shape (..., n, dim)
        :param Y: jnp.array of shape (..., m, dim)
        """
        super().__init__()
        self.sigma_sq = sigma_sq
        self.beta = beta
        self.med_heuristic = med_heuristic

        if med_heuristic:
            assert X is not None and Y is not None, "Need to provide X, Y for med heuristic"
            self.bandwidth(X, Y)

    def bandwidth(self, X, Y):
        """Compute med heuristic for bandwidth
        """
        dnorm2 = l2norm(X, Y)
        med_heuristic_sq = median_heuristic(dnorm2)
        self.sigma_sq = med_heuristic_sq

    def __call__(self, X, Y):
        dnorm2 = l2norm(X, Y)
        sigma2_inv = 1.0 / (self.sigma_sq + 1e-12)
        sigma2_inv = jnp.expand_dims(jnp.expand_dims(sigma2_inv, -1), -1)
        K_XY = jax.lax.pow(1 + sigma2_inv * dnorm2, self.beta)

        return K_XY

    def grad_first(self, X: jnp.array, Y: jnp.array):
        return -self.grad_second(X, Y)

    def grad_second(self, X: jnp.array, Y: jnp.array):
        sigma2_inv = 1 / (1e-12 + self.sigma_sq)
        K = 1. + jnp.expand_dims(l2norm(X, Y) * sigma2_inv, -1) # n x m x 1
        # diff_{ijk} = y^k_i - x^k_j
        diff = jnp.expand_dims(Y, -3) - jnp.expand_dims(X, -2) # n x m x dim
        # compute grad_K
        grad_K_XY = 2 * sigma2_inv * diff * self.beta * jax.lax.pow(K, self.beta-1) # n x m x dim

        return grad_K_XY

    def gradgrad(self, X: jnp.array, Y: jnp.array):
        sigma2_inv = 1 / (1e-12 + self.sigma_sq)
        # norm of differences
        diff_norm_sq = l2norm(X, Y) # n x m
        K = 1 + diff_norm_sq * sigma2_inv # n x m
        term1 = - 2 * sigma2_inv * self.beta * X.shape[-1] * K # n x m
        term2 = - self.beta * (self.beta-1) * 4 * sigma2_inv**2 * diff_norm_sq # n x m
        gradgrad_tr = (
            term1 + term2
        ) * jax.lax.pow(K, self.beta-2) # n x m

        return gradgrad_tr


class EnergyDistKernel(Kernel):

    def __init__(self):
        super().__init__()

    def __call__(self, X, Y):
        dnorm = l2norm(X, Y)**0.5
        X_norm = jnp.sum(X**2, axis=-1, keepdims=True)**0.5 # n, 1
        Y_norm = (jnp.sum(Y**2, axis=-1)**0.5)[jnp.newaxis, :] # 1, m
        res = -dnorm + X_norm + Y_norm
        return res


class Linear(Kernel):

    def __init__(self):
        super().__init__()

    def __call__(self, X, Y):
        return jnp.matmul(X, jnp.moveaxis(Y, -1, -2))  # n, m