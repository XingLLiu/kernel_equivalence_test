import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.notebook import trange
from scipy.stats import norm
from tqdm import tqdm

import array
import gzip
import os
from os import path
import struct
import urllib.request


# REF: https://github.com/google/jax/blob/main/examples/datasets.py
_DATA = "../data/jax_example_data/"


def _download(url, filename):
  """Download a url to a file in the JAX data temp directory."""
  if not path.exists(_DATA):
    os.makedirs(_DATA)
  out_file = path.join(_DATA, filename)
  if not path.isfile(out_file):
    urllib.request.urlretrieve(url, out_file)
    print(f"downloaded {url} to {_DATA}")


def _partial_flatten(x):
  """Flatten all but the first dimension of an ndarray."""
  return np.reshape(x, (x.shape[0], -1))


def _one_hot(x, k, dtype=np.float32):
  """Create a one-hot encoding of x of size k."""
  return np.array(x[:, None] == np.arange(k), dtype)


def mnist_raw():
  """Download and parse the raw MNIST dataset."""
  # CVDF mirror of http://yann.lecun.com/exdb/mnist/
  base_url = "https://storage.googleapis.com/cvdf-datasets/mnist/"

  def parse_labels(filename):
    with gzip.open(filename, "rb") as fh:
      _ = struct.unpack(">II", fh.read(8))
      return np.array(array.array("B", fh.read()), dtype=np.uint8)

  def parse_images(filename):
    with gzip.open(filename, "rb") as fh:
      _, num_data, rows, cols = struct.unpack(">IIII", fh.read(16))
      return np.array(array.array("B", fh.read()),
                      dtype=np.uint8).reshape(num_data, rows, cols)

  for filename in ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
                   "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"]:
    _download(base_url + filename, filename)

  train_images = parse_images(path.join(_DATA, "train-images-idx3-ubyte.gz"))
  train_labels = parse_labels(path.join(_DATA, "train-labels-idx1-ubyte.gz"))
  test_images = parse_images(path.join(_DATA, "t10k-images-idx3-ubyte.gz"))
  test_labels = parse_labels(path.join(_DATA, "t10k-labels-idx1-ubyte.gz"))

  return train_images, train_labels, test_images, test_labels


def mnist(permute_train=False):
  """Download, parse and process MNIST data to unit scale and one-hot labels."""
  train_images, train_labels, test_images, test_labels = mnist_raw()

  train_images = _partial_flatten(train_images) / np.float32(255.)
  test_images = _partial_flatten(test_images) / np.float32(255.)
  train_labels = _one_hot(train_labels, 10)
  test_labels = _one_hot(test_labels, 10)

  if permute_train:
    perm = np.random.RandomState(0).permutation(train_images.shape[0])
    train_images = train_images[perm]
    train_labels = train_labels[perm]

  return train_images, train_labels, test_images, test_labels

train_images, train_labels, test_images, test_labels = mnist()

def select_images(digit):
    idx = train_labels[:, digit] == 1.
    sub_images = train_images[idx]
    sub_labels = train_labels[idx]
    return sub_images, sub_labels

def plot_images(sub_images, random=True):
    _, axes = plt.subplots(nrows=3, ncols=5, figsize=(5, 3))
    if random:
        draw_idx = np.random.choice(sub_images.shape[0], len(axes.flatten()))
    else:
        draw_idx = range(sub_images.shape[0])
    plot_images = sub_images[draw_idx]
    for ax, image in zip(axes.flatten(), plot_images):
        ax.set_axis_off()
        image = image.reshape(28, 28)
        ax.imshow(image, cmap=plt.cm.gray_r, interpolation="nearest")

def add_noise(images, std):
    noise = np.random.normal(loc=0., scale=std, size=images.shape)
    images = images + noise
    images = np.clip(images, 0., 1.)
    return images

def create_mix_data(images1, images2, labels1, labels2, eps):
    n = images1.shape[0]
    n2 = images2.shape[0]

    idx = np.random.choice(n2, n, replace=True)
    images2 = images2[idx].copy()

    idx_mask = np.random.binomial(n=1, p=eps, size=n).astype(bool).reshape((-1, 1))
    mix_images = np.where(idx_mask, images2, images1.copy())
    mix_labels = np.where(idx_mask, labels2[idx], labels1)
    return mix_images, mix_labels

def create_experiment_data(digit1, digit2, digit3, eps, n, m, nrep):
    Xs = np.empty((nrep, n, 28 * 28))
    Ys = np.empty((nrep, m, 28 * 28))
    X_labels = np.empty((nrep, n, 10))
    Y_labels = np.empty((nrep, m, 10))

    all_data1, all_labels1 = select_images(digit1)
    all_data2, all_labels2 = select_images(digit2)
    all_data3, all_labels3 = select_images(digit3)

    for i in trange(nrep):
        # draw_idx1 = np.random.choice(all_data1.shape[0], n)
        # data1 = all_data1[draw_idx1]
        # draw_idx2 = np.random.choice(all_data2.shape[0], m)
        # data2 = all_data2[draw_idx2]
        # draw_idx3 = np.random.choice(all_data3.shape[0], m)
        # data3 = all_data3[draw_idx3]
        # img_mix, labels_mix = create_mix_data(data2, data3, all_labels2[draw_idx2], all_labels3[draw_idx3], eps=eps)

        # Xs[i] = data1
        # Ys[i] = img_mix

        # X_labels[i] = all_labels1[draw_idx1]
        # Y_labels[i] = labels_mix

        draw_idx1 = np.random.choice(all_data1.shape[0], n)
        Xs[i] = all_data1[draw_idx1]

        m_data3 = np.random.binomial(n=m, p=eps)
        draw_idx2 = np.random.choice(all_data2.shape[0], m - m_data3)
        draw_idx3 = np.random.choice(all_data3.shape[0], m_data3)
        Ys[i] = np.concatenate([all_data2[draw_idx2], all_data3[draw_idx3]], axis=0)

        X_labels[i] = all_labels1[draw_idx1]
        Y_labels[i] = np.concatenate(
          [all_labels2[draw_idx2], all_labels3[draw_idx3]], axis=0
        )

    return Xs, Ys, X_labels, Y_labels

