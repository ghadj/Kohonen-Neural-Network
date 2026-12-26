# Kohonen Neural Network

A self-organising map (Kohonen network) in Java, trained on the UCI letter-recognition data and refined with learning vector quantisation.

**Course project** · 2019 · Java · Python · MIT · Archived

## Overview

A self-organising map (SOM) [1, 2] is an unsupervised neural network that maps high-dimensional data onto a two-dimensional grid of neurons, keeping similar inputs close together. This project implements a SOM from scratch and applies it to letter recognition: each of the 20,000 samples in the dataset describes a capital letter with 16 numeric features [3].

The goals were to understand the algorithm in depth, see how its parameters affect performance, track that performance with clear metrics, and preprocess the dataset.

## Method

### Training

For each input, the winning neuron is the one whose weight vector is closest. Every neuron then moves toward the input by

$$\Delta w = \eta(t)\, h(t)\, (x - w)$$

- **Neighbourhood** $h(t)$: a Gaussian of the grid distance to the winner.
- **Learning rate** $\eta(t)$ and the neighbourhood width both decay exponentially over the iterations.

The error of each epoch is the mean distance between each input and its winning neuron, for the training and the test set.

### Labelling and LVQ

After training, each neuron is labelled with the letter it responds to most. The map is then refined with learning vector quantisation (LVQ) [1] on the training data and labelled again.

### Data

`Preprocessing/Preprocessing.ipynb` normalises the features and splits each letter 70/30 into training and test sets.

## Getting started

### Requirements

- A Java JDK
- For the preprocessing notebook: Python 3 with NumPy, pandas and Jupyter

### Run

From the repository root:

```bash
javac -d ./bin ./src/io/github/ghadj/kohonenneuralnetwork/*.java
java -cp ./bin io.github.ghadj.kohonenneuralnetwork.KohonenNNDriver Parameters/parameters.txt
```

`Parameters/parameters.txt` sets the grid size, learning rate, neighbourhood standard deviation, data dimension, number of iterations and the training and test files. The errors per epoch are written to `errors.txt` and the final labelled map to `clustering.txt`.

## Repository structure

```
src/io/github/ghadj/kohonenneuralnetwork/
  KohonenNN.java         the SOM: training, labelling, LVQ
  KohonenNNDriver.java   reads parameters, runs, writes results
Parameters/              parameters file and prepared training/test sets
Preprocessing/           raw dataset and the preprocessing notebook
```

## Context

Developed in 2019 as a course project.

## References

1. T. Kohonen. The self-organizing map. *Proceedings of the IEEE*, 78(9):1464–1480, 1990. [doi:10.1109/5.58325](https://doi.org/10.1109/5.58325)
2. T. Kohonen. The self-organizing map. *Neurocomputing*, 21(1–3):1–6, 1998. [doi:10.1016/S0925-2312(98)00030-7](https://doi.org/10.1016/S0925-2312(98)00030-7)
3. P. W. Frey and D. J. Slate. Letter recognition using Holland-style adaptive classifiers. *Machine Learning*, 6:161–182, 1991. [doi:10.1023/A:1022606404104](https://doi.org/10.1023/A:1022606404104). Dataset: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/59/letter+recognition).

## License

[MIT](LICENSE) © 2019 Georgios Hadjiantonis
