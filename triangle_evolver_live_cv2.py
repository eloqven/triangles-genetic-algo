# triangle_evolver_live_cv2.py
# Genetic algorithm using semi-transparent triangles to approximate a target image.

import cv2
import numpy as np
import sys
import random
from time import time

# ---- config ---------------------------------------------------------
N_TRIANGLES = 75
POP_SIZE    = 30
GENERATIONS = 2000
MUT_RATE    = 0.2
TARGET_PATH = sys.argv[1] if len(sys.argv) > 1 else "your_image.jpg"
DISPLAY_EVERY = 10  # show every n generations
SAVE_EVERY = 200    # save a snapshot every n generations
# --------------------------------------------------------------------

target = cv2.imread(TARGET_PATH)
if target is None:
    raise FileNotFoundError(f"Cannot load image {TARGET_PATH}")

# --- automatic downscale for faster evolution ---
SCALE = 128  # target width in pixels
h, w = target.shape[:2]
scale_factor = SCALE / max(h, w)
target = cv2.resize(target, (int(w*scale_factor), int(h*scale_factor)))

# --- convert BGR -> RGB float in [0,1] ---
target = cv2.cvtColor(target, cv2.COLOR_BGR2RGB)
target_f = target.astype(np.float32) / 255.0
H, W, _ = target.shape


# --------------- utilities ------------------------------------------
def render(genome):
    """Return an RGB image of the triangles drawn onto white background."""
    canvas = np.ones((H, W, 4), np.float32)  # RGBA float
    for pts, color in genome:
        mask = np.zeros((H, W, 4), np.float32)
        cv2.fillConvexPoly(mask, pts.astype(np.int32), color)
        # alpha blend
        alpha = mask[..., 3:4]
        canvas[..., :3] = alpha * mask[..., :3] + (1 - alpha) * canvas[..., :3]
        canvas[..., 3:] = alpha + (1 - alpha) * canvas[..., 3:]
    return np.clip(canvas[..., :3], 0, 1)

def fitness(genome):
    """Negative MSE between target and rendered image."""
    img = render(genome)
    diff = np.mean((img - target_f) ** 2)
    return -diff

def random_genome():
    g = []
    for _ in range(N_TRIANGLES):
        pts = np.random.randint(0, [W, H], (3, 2))
        color = np.random.rand(4)
        color[3] = 0.05 + 0.55 * color[3]  # alpha 0.05–0.6
        g.append((pts, color))
    return g

def jitter_mutate(parent, temp=0.2):
    child = []
    for pts, color in parent:
        if random.random() < MUT_RATE:
            pts = pts + np.random.normal(0, 8 * temp, pts.shape)
            pts = np.clip(pts, 0, [W-1, H-1])
            color = color + np.random.normal(0, 0.05 * temp, 4)
            color = np.clip(color, 0.0, 1.0)
            color[3] = np.clip(color[3], 0.05, 0.6)
        child.append((pts.copy(), color.copy()))
    return child
# --------------------------------------------------------------------

target_f = target.astype(np.float32) / 255.0
population = [random_genome() for _ in range(POP_SIZE)]
fitnesses  = np.array([fitness(g) for g in population])
best = population[np.argmax(fitnesses)]
best_fit = np.max(fitnesses)

t0 = time()
for gen in range(GENERATIONS):
    temp = max(0.05, 1.0 - gen / GENERATIONS)  # simulated annealing temperature
    new_pop = [best]
    for _ in range(POP_SIZE - 1):
        p = random.choice(population)
        c = jitter_mutate(p, temp)
        new_pop.append(c)

    new_fits = np.array([fitness(g) for g in new_pop])
    best_idx = np.argmax(new_fits)
    if new_fits[best_idx] > best_fit:
        best_fit = new_fits[best_idx]
        best = new_pop[best_idx]

    population = new_pop
    fitnesses = new_fits

    if gen % DISPLAY_EVERY == 0:
        disp = (render(best) * 255).astype(np.uint8)
        disp = cv2.cvtColor(disp, cv2.COLOR_RGB2BGR)
        cv2.imshow("Triangle Evolution", disp)
        cv2.setWindowTitle("Triangle Evolution", f"Gen {gen:04d}  Fit {best_fit:.6f}")
        if cv2.waitKey(1) & 0xFF == 27:  # ESC to stop
            break

    if gen % SAVE_EVERY == 0 and gen > 0:
        out = (render(best) * 255).astype(np.uint8)
        cv2.imwrite(f"best_gen_{gen:04d}.png", cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
        print(f"[{gen:04d}] saved best_gen_{gen:04d}.png  fitness={best_fit:.6f}")

cv2.destroyAllWindows()
print(f"Finished {GENERATIONS} gens in {time()-t0:.1f}s  best fitness {best_fit:.6f}")
