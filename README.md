# 🧪 PyTorch Optimizer Bake-Off: SGD vs Adam on MNIST

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License](https://img.shields.io/badge/License-MIT-green)

A small, reproducible experiment that compares two of the most popular PyTorch
optimizers, **SGD (with momentum)** and **Adam**, by training the same neural
network on the MNIST handwritten-digit dataset.

> Built as part of the *Generative AI Fundamentals* program (Udacity / CARIAD Academy),
> module *Implementing Neural Networks using PyTorch*, then refactored into a
> modular, tested project.

---

## 🎯 What this project shows

- Building an **MLP** with `torch.nn`
- Loading and normalizing **MNIST** with `torchvision`
- A clean **train / validation / test** split
- The 5-step PyTorch **training loop**
- A **fair, reproducible** comparison (same seed, same initial weights, same data order)
- Model selection on **validation** data and a single, unbiased **test** evaluation

---

## 🧠 Model

```
Input image 28x28  ->  Flatten (784)  ->  Linear(784,128) + ReLU  ->  Linear(128,10)  ->  logits
```

| Optimizer | Hyperparameters          |
|-----------|--------------------------|
| SGD       | `lr=0.01`, `momentum=0.9` |
| Adam      | `lr=0.001`               |

Loss function: `CrossEntropyLoss`

---

## 📊 Results (3 epochs, seed 1234, CPU)

| Optimizer | Val Acc (Epoch 1) | Val Acc (Epoch 2) | Val Acc (Epoch 3) |
|-----------|------------------:|------------------:|------------------:|
| SGD       | 0.9495 | 0.9652 | **0.9682** |
| Adam      | 0.9520 | 0.9625 | 0.9675 |

**Winner by validation accuracy:** SGD
**Final test accuracy (SGD):** **0.9717**

Adam learns slightly faster in epoch 1, but SGD with momentum ends marginally
ahead. The difference is small: the right optimizer depends on the model,
data, and hyperparameters, which is exactly why it should be measured.

After running the project, the plot is saved to `results/optimizer_comparison.png`:

![Optimizer comparison](results/optimizer_comparison.png)

> Exact numbers may vary slightly between hardware and PyTorch versions.

---

## 🗂️ Project structure

```
pytorch-optimizer-bakeoff/
├── main.py                 # Runs the full experiment end-to-end
├── src/
│   ├── config.py           # All hyperparameters in one place
│   ├── utils.py            # Seeding + device selection
│   ├── data.py             # MNIST download, split, DataLoaders
│   ├── model.py            # SimpleMLP definition
│   ├── optimizers.py       # Optimizer factory (SGD / Adam)
│   ├── train.py            # train_one_epoch, evaluate, accuracy
│   └── plot.py             # Validation accuracy / loss plots
├── notebooks/
│   └── optimizer_bakeoff.ipynb  # Step-by-step interactive walkthrough
├── tests/
│   └── test_core.py        # Fast unit tests (no download needed)
├── results/                # Generated plot + metrics.json
├── .github/workflows/ci.yml
├── requirements.txt
└── README.md
```

---

## 🚀 Getting started

```bash
git clone https://github.com/<your-username>/pytorch-optimizer-bakeoff.git
cd pytorch-optimizer-bakeoff

python -m venv .venv
# Windows:      .venv\Scripts\Activate.ps1
# Linux / macOS: source .venv/bin/activate

pip install -r requirements.txt
```

Run the experiment:

```bash
python main.py                         # default: 3 epochs
python main.py --epochs 5 --batch-size 128
```

Run the tests:

```bash
pytest -v
```

---

## 🔁 The training loop in 5 lines

```python
optimizer.zero_grad()          # 1. clear old gradients
logits = model(x)              # 2. forward pass
loss = criterion(logits, y)    # 3. compute loss
loss.backward()                # 4. backpropagation
optimizer.step()               # 5. update weights
```

---

## 💡 Key takeaways

- **Reproducibility matters:** resetting the seed before each run makes the comparison fair.
- **Never select on the test set:** the winner is chosen on validation data; the test set is used once.
- **No universal best optimizer:** Adam is a strong default, but tuned SGD + momentum can match or beat it.

## 🔮 Possible extensions

- Add more optimizers (RMSprop, AdamW) and learning-rate schedulers
- Run multiple seeds and report mean ± std
- Try a CNN instead of an MLP

## 📄 License

MIT
