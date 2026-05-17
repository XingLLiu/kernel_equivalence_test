import numpy as np
import jax.numpy as jnp

def gaussian_ms(shape_x, shape_y, mean_x=0., mean_y=0.):
    x = jnp.asarray(np.random.normal(size=shape_x), dtype=jnp.float64) + mean_x
    y = jnp.asarray(np.random.normal(size=shape_y), dtype=jnp.float64) + mean_y

    # P is standard gaussian
    score = -(x - mean_y)
    return x, y, score

def gaussian_contam(shape_x, shape_y, eps, contam_scale):
    dim = shape_x[2]

    x = np.random.normal(size=shape_x)
    contam_mask = np.random.uniform(size=shape_x[:2]) < eps
    x[contam_mask] = contam_scale * np.ones(dim)
    x = jnp.asarray(x, dtype=jnp.float64)

    y = np.random.normal(size=shape_y)
    return x, y