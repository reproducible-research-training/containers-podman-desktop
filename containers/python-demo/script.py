import sys
import numpy as np

rng = np.random.default_rng()
batch_size = 100_000 # points per iteration  
inside = 0
total = 0

print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}")
for batch in range(10):
    points = rng.random((batch_size, 2))
    inside += np.count_nonzero(np.sum(points**2, axis=1) <= 1)
    total += batch_size
    print(f"After {total:>9,} points: "
          f"pi is approximately {4 * inside / total:.5f}")
