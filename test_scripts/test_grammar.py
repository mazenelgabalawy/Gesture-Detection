import math
import time
import config as cfg
from grammar import COUNT_REVERSALS, STABLE, RISING, FALLING

def make_window(vals, dt=0.1):
    t0 = time.time()
    return [{"t": t0 + i*dt, "x": v} for i, v in enumerate(vals)]

# 1) Oscillation: sine wave
vals = [math.sin(2*math.pi*0.5*i*0.1) for i in range(40)]
w = make_window(vals)
rev = COUNT_REVERSALS(w, lambda f: f["x"])
print("Sine reversals:", rev)

# 2) Monotonic increase
vals = [i*0.01 for i in range(40)]
w = make_window(vals)
print("RISING:", RISING(w, lambda f: f["x"]), "FALLING:", FALLING(w, lambda f: f["x"]))

# 3) Stable signal (small noise)
vals = [1.0 + (0.5 - (i % 2))*0.01 for i in range(40)]
w = make_window(vals)
print("STABLE:", STABLE(w, lambda f: f["x"], tol=0.05))

# 4) Unstable
vals = [1.0]*20 + [2.0]*20
w = make_window(vals)
print("STABLE (should be false):", STABLE(w, lambda f: f["x"], tol=0.05))
