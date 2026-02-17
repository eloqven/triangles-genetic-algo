# triangle_evolver_live_fast_mt.py
# Optimized triangle GA with multi-threaded fitness evaluation

import cv2
import numpy as np
import sys
import random
from time import time
from concurrent.futures import ThreadPoolExecutor

# ---------------- CONFIG -------------------
N_TRIANGLES = 75
POP_SIZE    = 30          # can now be bigger, threads speed it up
GENERATIONS = 2000
MUT_RATE    = 0.2
DISPLAY_EVERY = 25
SAVE_EVERY = 100
TARGET_PATH = sys.argv[1] if len(sys.argv) > 1 else "your_image.jpg"
SCALE = 128
THREADS = 2             # adjust to your CPU cores
# ------------------------------------------

# ----------- LOAD AND DOWNSCALE TARGET ------------
target = cv2.imread(TARGET_PATH)
if target is None:
    raise FileNotFoundError(f"Cannot load image {TARGET_PATH}")

h, w = target.shape[:2]
scale_factor = SCALE / max(h, w)
target = cv2.resize(target, (int(w * scale_factor), int(h * scale_factor)))
target = cv2.cvtColor(target, cv2.COLOR_BGR2RGB)
H, W, _ = target.shape
target_f = target.astype(np.float32) / 255.0
# ---------------------------------------------------

# ----------- PRE-ALLOCATE CANVAS ------------------
canvas = np.zeros((H, W, 3), np.float32)
# ---------------------------------------------------

# ----------- GENOME FUNCTIONS ---------------------
def random_genome():
    genome = []
    for _ in range(N_TRIANGLES):
        pts = np.random.randint(0, [W, H], (3, 2), dtype=np.int32)
        color = np.random.rand(4)
        color[3] = 0.05 + 0.55 * color[3]  # alpha
        genome.append((pts, color))
    return genome

def jitter_mutate(parent, temp=0.2):
    child = []
    for pts, color in parent:
        pts_new = pts.copy()
        color_new = color.copy()
        if random.random() < MUT_RATE:
            if random.random() < 0.05:  # occasional full replacement
                pts_new = np.random.randint(0, [W,H], (3,2), dtype=np.int32)
                color_new = np.random.rand(4)
                color_new[3] = 0.05 + 0.55 * color_new[3]
            else:  # jitter points/color
                pts_new = pts_new + np.random.normal(0, 12*temp, pts_new.shape)
                pts_new = np.clip(pts_new, 0, [W-1,H-1]).astype(np.int32)
                color_new += np.random.normal(0, 0.08*temp, 4)
                color_new = np.clip(color_new, 0.0, 1.0)
                color_new[3] = np.clip(color_new[3], 0.05, 0.6)
        child.append((pts_new, color_new))
    return child

# ---------------------------------------------------

# ----------- RENDER FUNCTION ---------------------
def render(genome):
    """Render triangles onto pre-allocated canvas with alpha blending"""
    canvas.fill(1.0)  # white background
    for pts, color in genome:
        overlay = np.zeros((H, W, 4), np.float32)
        cv2.fillConvexPoly(overlay, pts, color)
        alpha = overlay[..., 3:4]
        canvas[:] = alpha * overlay[..., :3] + (1 - alpha) * canvas
    return np.clip(canvas, 0, 1)
# ---------------------------------------------------

# ----------- FITNESS FUNCTION --------------------
def fitness(genome):
    img = render(genome)
    return -np.mean((img - target_f) ** 2)
# ---------------------------------------------------

# ----------- MULTI-THREADED FITNESS ---------------
def evaluate_population(pop):
    with ThreadPoolExecutor(max_workers=THREADS) as executor:
        results = list(executor.map(fitness, pop))
    return np.array(results)
# ---------------------------------------------------

# ----------- INITIAL POPULATION ------------------
population = [random_genome() for _ in range(POP_SIZE)]
fitnesses = evaluate_population(population)
best_idx = np.argmax(fitnesses)
best = population[best_idx]
best_fit = fitnesses[best_idx]
# ---------------------------------------------------

t0 = time()
for gen in range(GENERATIONS):
    temp = max(0.05, 1.0 - gen / GENERATIONS)  # simulated annealing temp
    new_pop = [best]  # elitism

    # mutate rest of population
    for _ in range(POP_SIZE - 1):
        p = random.choice(population)
        c = jitter_mutate(p, temp)
        new_pop.append(c)

    # multi-threaded fitness
    fitnesses = evaluate_population(new_pop)
    best_idx = np.argmax(fitnesses)
    if fitnesses[best_idx] > best_fit:
        best_fit = fitnesses[best_idx]
        best = new_pop[best_idx]

    population = new_pop

    # live preview
    if gen % DISPLAY_EVERY == 0:
        disp = (render(best) * 255).astype(np.uint8)
        disp = cv2.cvtColor(disp, cv2.COLOR_RGB2BGR)
        cv2.imshow("Triangle Evolution", disp)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
            break

    # save snapshots
    if gen % SAVE_EVERY == 0 and gen > 0:
        out = (render(best) * 255).astype(np.uint8)
        cv2.imwrite(f"best_gen_{gen:04d}.png", cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
        print(f"[{gen:04d}] saved best_gen_{gen:04d}.png  fitness={best_fit:.6f}")

cv2.destroyAllWindows()
print(f"Finished {GENERATIONS} gens in {time()-t0:.1f}s  best fitness {best_fit:.6f}")
