import numpy as np
import matplotlib.pyplot as plt

# ── 1. BCE vs Linear penalty ──────────────────────────────────────────
p = np.linspace(0.01, 0.99, 200)

bce_y1 = -np.log(p)          # y=1 case: punish low confidence
linear  = 1 - p               # linear equivalent

plt.figure(figsize=(12,4))
plt.subplot(1,3,1)
plt.plot(p, bce_y1, label='BCE (y=1): -log(p)', color='red')
plt.plot(p, linear,  label='Linear: 1-p',        color='blue')
plt.xlabel('Predicted probability'); plt.ylabel('Loss')
plt.title('BCE vs Linear (y=1)')
plt.legend(); plt.grid()

# ── 2. SGD vs Full GD on f(w) = w² ───────────────────────────────────
def grad(w): return 2*w

# Full GD
w_gd = 3.0; lr = 0.1; path_gd = [w_gd]
for _ in range(20):
    w_gd -= lr * grad(w_gd)
    path_gd.append(w_gd)

# SGD — same gradient but with noise added (simulates single-sample variance)
w_sgd = 3.0; path_sgd = [w_sgd]
np.random.seed(42)
for _ in range(20):
    noisy_grad = grad(w_sgd) + np.random.randn() * 1.5
    w_sgd -= lr * noisy_grad
    path_sgd.append(w_sgd)

plt.subplot(1,3,2)
plt.plot(path_gd,  label='Full GD',  color='blue', marker='o', markersize=3)
plt.plot(path_sgd, label='SGD',      color='red',  marker='o', markersize=3)
plt.xlabel('Iteration'); plt.ylabel('w')
plt.title('GD vs SGD — weight path')
plt.legend(); plt.grid()

# ── 3. Momentum vs No Momentum on ravine: f(w1,w2) = w1² + 10·w2² ───
def grad_ravine(w): return np.array([2*w[0], 20*w[1]])

# No momentum
w = np.array([2.0, 2.0]); path_no_mom = [w.copy()]
for _ in range(30):
    w -= 0.05 * grad_ravine(w)
    path_no_mom.append(w.copy())
path_no_mom = np.array(path_no_mom)

# With momentum
w = np.array([2.0, 2.0]); v = np.zeros(2); path_mom = [w.copy()]
for _ in range(30):
    v = 0.9*v - 0.05*grad_ravine(w)
    w += v
    path_mom.append(w.copy())
path_mom = np.array(path_mom)

# contour background
w1 = np.linspace(-2.5, 2.5, 200)
w2 = np.linspace(-2.5, 2.5, 200)
W1, W2 = np.meshgrid(w1, w2)
Z = W1**2 + 10*W2**2

plt.subplot(1,3,3)
plt.contour(W1, W2, Z, levels=20, cmap='gray')
plt.plot(path_no_mom[:,0], path_no_mom[:,1], 'r-o', markersize=3, label='No momentum')
plt.plot(path_mom[:,0],    path_mom[:,1],    'b-o', markersize=3, label='Momentum')
plt.title('Ravine — momentum vs none')
plt.legend(); plt.grid()

plt.tight_layout()
plt.show()