# Kernel Tests of Equivalence

[![arXiv](https://img.shields.io/badge/arXiv-2603.10886-b31b1b.svg)](https://arxiv.org/abs/2603.10886)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains code for reproducing the experiments in the paper ([link](https://arxiv.org/abs/2603.10886)):

> Liu, X. and Gandy, A., 2026. Kernel Tests of Equivalence. arXiv preprint arXiv:2603.10886.


Citation:

```bibtex
@misc{liu2026kerneltestsequivalence,
    title={Kernel Tests of Equivalence},
    author={Xing Liu and Axel Gandy},
    year={2026},
    eprint={2603.10886},
    archivePrefix={arXiv},
    primaryClass={stat.ML},
    url={https://arxiv.org/abs/2603.10886},
}
```

# Installation

This codebase primarily uses:
- **JAX** for automatic differentiation and GPU acceleration
- **NumPy/SciPy** for numerical computing
- **Pandas** for data manipulation
- **Matplotlib/Seaborn** for visualization
- **kgof** ([kernel-gof](https://github.com/wittawatj/kernel-gof)) for the Gaussian-Bernoulli RBM experiments

The `kgof` package is installed directly from GitHub (see [requirements.txt](requirements.txt)).

## Setup

1. Clone the repository:
```bash
git clone https://github.com/XingLLiu/kernel_equivalence_test.git
cd kernel_equivalence_test
```

2. Create a virtual environment (recommended):
```bash
python3 -m venv .env
source .env/bin/activate
```

3. Install dependencies:
```bash
pip3 install -r requirements.txt
```

4. Install the package in development mode:
```bash
pip3 install -e .
```

# Quick Start

## KSD Goodness-of-Fit Test

```python
import jax.numpy as jnp
import numpy as np
from src.kernels import IMQ
from src.metrics import KSD
from src.bootstrap import KSDBootstrap

np.random.seed(42)
n = 200
dim = 1

# Test level
alpha = 0.05

# Type-II error guarantee for selecting the equivalence threshold
beta = 0.2

# Generate sample data and define score function
X = jnp.array(np.random.normal(size=(n, dim)))  # Q = N(0, 1)
score_fn = lambda x: -(x - 0.2)  # P = N(0.2, 1)
score = score_fn(X)

# Set up kernel and KSD
kernel = IMQ(med_heuristic=True, X=X, Y=X)
ksd = KSD(kernel)

# Compute KSD
ksd_value = ksd(X, score)
print(f"KSD: {ksd_value}")

# Bootstrap test
boot = KSDBootstrap(ksd, ndraws=1000)
pval = boot.pval(X, score, alpha=alpha, beta=beta)
print(f"P-value: {pval}", f"\ntheta: {boot.theta}")
```

## MMD Equivalence Test

```python
import jax.numpy as jnp
import numpy as np
from src.kernels import RBF
from src.metrics import MMD
from src.bootstrap import MMDBootstrapGeneral

np.random.seed(42)
n = 200
dim = 1

# Test level
alpha = 0.05

# Type-II error guarantee for selecting the equivalence threshold
beta = 0.2

# Generate sample data
X = jnp.array(np.random.normal(size=(n, dim)))  # Q = N(0, 1)
Y = jnp.array(np.random.normal(size=(2*n, dim))) + 0.2  # Q = N(0.2, 1)

# Set up kernel and MMD
kernel = RBF(med_heuristic=True, X=X, Y=Y)
mmd = MMD(kernel)

# Compute MMD
mmd_value = mmd(X, Y)
print(f"MMD: {mmd_value}")

# Bootstrap test
boot = MMDBootstrapGeneral(mmd, ndraws=1000)
pval = boot.pval(X, Y, alpha=alpha, beta=beta)
print(f"P-value: {pval}", f"\ntheta: {boot.theta}")
```


## Project Structure

```
kernel_equivalence_test/
├── src/                      # Core library code
│   ├── bootstrap.py          # Bootstrap methods for equivalence tests
│   ├── kernels.py            # Kernel implementations (RBF, IMQ, etc.)
│   ├── metrics.py            # MMD and KSD metrics
│   ├── exp_utils.py          # Experiment utilities
│   └── models/               # Data generation models
│       ├── gaussian.py       # Gaussian models
│       └── rbm.py            # Restricted Boltzmann Machine
├── experiments/              # Experiment scripts
│   ├── gauss.py              # Gaussian mean shift experiments
│   ├── ate.py                # Average treatment effect experiments
│   ├── mnist.py              # MNIST experiments
│   ├── rbm.py                # RBM experiments
│   ├── uci.py                # UCI dataset experiments
│   ├── ksd_gauss.py          # KSD Gaussian experiments
│   └── ksd_rbm.py            # KSD RBM experiments
├── scripts/                  # Shell scripts to run experiments
│   ├── mmd_ms.sh             # MMD mean shift
│   ├── mmd_ate.sh            # MMD ATE
│   ├── mmd_mnist.sh          # MMD MNIST
│   ├── ksd_ms.sh             # KSD mean shift
│   └── ...
├── notebooks/                # Jupyter notebooks for analysis
│   ├── mmd/                  # MMD notebooks
│   │   ├── gaussian.ipynb
│   │   ├── ate.ipynb
│   │   ├── mnist.ipynb
│   │   ├── rbm.ipynb
│   │   └── uci.ipynb
│   └── ksd/                  # KSD notebooks
│       ├── gaussian.ipynb
│       └── rbm.ipynb
├── requirements.txt          # Python dependencies
├── setup.py                  # Package setup
└── README.md                 # This file
```

## Reproducibility

To reproduce the experiments from the paper:

For example, to reproduce the Gaussian Mean Shift Experiments with the E-KSD test:

1. Run the corresponding shell script (this can take a few hours!):
```bash
sh scripts/ksd_ms.sh
```

2. Run the corresponding notebook, which loads the results and generate plots:
    - `notebooks/ksd/gaussian.ipynb`

# License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

# Contact

For questions or issues, please:
- Open an issue on GitHub
- Contact the author: Xing Liu (xingliu97@outlook.com)
