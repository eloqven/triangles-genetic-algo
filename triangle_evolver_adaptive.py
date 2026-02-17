# triangle_evolver_adaptive.py
import cv2
import numpy as np
import sys
import random
from time import time
from concurrent.futures import ProcessPoolExecutor

# ---------------- CONFIG -------------------
INITIAL_TRIANGLES = 30
MAX_TRIANGLES = 100
INITIAL_POP = 20
MAX_POP = 50
GENERATIONS = 2000
MUT_RATE = 0.2
DISPLAY_EVERY = 5
SAVE_EVERY = 200
TARGET_PATH = sys.argv[1] if len(sys.argv) > 1 else "your_image.jpg"
SCALE = 128
WORKERS = 4
# ------------------------------------------

def load_target(path, scale):
    target = cv2.imread(path)
    if target is None:
        raise FileNotFoundError(f"Cannot load image {path}")
    h, w = target.shape[:2]
    factor = scale / max(h, w)
    target = cv2.resize(target, (int(w*factor), int(h*factor)))
    target = cv2.cvtColor(target, cv2.COLOR_BGR2RGB)
    return target.astype(np.float32)/255.0

# ----------- GENOME FUNCTIONS ---------------------
def random_genome(n_triangles, W, H):
    genome = []
    for _ in range(n_triangles):
        pts = np.random.randint(0, [W,H], (3,2), dtype=np.int32)
        color = np.random.rand(4)
        color[3] = 0.05 + 0.55 * color[3]
        genome.append((pts, color))
    return genome

def jitter_mutate(parent, W, H, temp=0.2):
    child = []
    for pts, color in parent:
        pts_new = pts.copy()
        color_new = color.copy()
        if random.random() < MUT_RATE:
            if random.random() < 0.05:
                pts_new = np.random.randint(0, [W,H], (3,2), dtype=np.int32)
                color_new = np.random.rand(4)
                color_new[3] = 0.05 + 0.55 * color_new[3]
            else:
                pts_new = pts_new + np.random.normal(0, 12*temp, pts_new.shape)
                pts_new = np.clip(pts_new, 0, [W-1,H-1]).astype(np.int32)
                color_new += np.random.normal(0, 0.08*temp, 4)
                color_new = np.clip(color_new, 0.0, 1.0)
                color_new[3] = np.clip(color_new[3], 0.05, 0.6)
        child.append((pts_new, color_new))
    return child

# ----------- RENDER ---------------------
def render(genome, canvas, H, W):
    canvas.fill(1.0)
    for pts, color in genome:
        overlay = np.zeros((H, W, 4), np.float32)
        cv2.fillConvexPoly(overlay, pts, color)
        alpha = overlay[..., 3:4]
        canvas[:] = alpha * overlay[..., :3] + (1 - alpha) * canvas
    return np.clip(canvas, 0, 1)

def fitness(genome, canvas, target_f, H, W):
    img = render(genome, canvas, H, W)
    return -np.mean((img - target_f) ** 2)

def evaluate_population(pop, canvas, target_f, H, W, workers):
    # Because of Windows, executor must be called inside __main__
    with ProcessPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(lambda g: fitness(g, canvas, target_f, H, W), pop))
    return np.array(results)

# -------------- MAIN ------------------------
if __name__ == "__main__":
    # Windows multiprocessing fix
    import multiprocessing
    multiprocessing.freeze_support()

    target_f = load_target(TARGET_PATH, SCALE)
    H, W, _ = target_f.shape
    canvas = np.zeros((H, W, 3), np.float32)

    t0 = time()
    n_triangles = INITIAL_TRIANGLES
    pop_size = INITIAL_POP

    population = [random_genome(n_triangles, W, H) for _ in range(pop_size)]
    fitnesses = evaluate_population(population, canvas, target_f, H, W, WORKERS)
    best_idx = np.argmax(fitnesses)
    best = population[best_idx]
    best_fit = fitnesses[best_idx]

    for gen in range(GENERATIONS):
        progress = gen / GENERATIONS
        n_triangles = int(INITIAL_TRIANGLES + progress*(MAX_TRIANGLES-INITIAL_TRIANGLES))
        pop_size = int(INITIAL_POP + progress*(MAX_POP-INITIAL_POP))
        temp = max(0.2, 1.0-progress)

        new_pop = [best]
        for _ in range(pop_size-1):
            p = random.choice(population)
            c = jitter_mutate(p, W, H, temp)
            while len(c) < n_triangles:
                c.append(random_genome(1, W, H)[0])
            while len(c) > n_triangles:
                c.pop()
            new_pop.append(c)

        fitnesses = evaluate_population(new_pop, canvas, target_f, H, W, WORKERS)
        best_idx = np.argmax(fitnesses)
        if fitnesses[best_idx] > best_fit:
            best_fit = fitnesses[best_idx]
            best = new_pop[best_idx]

        population = new_pop

        if gen % DISPLAY_EVERY == 0:
            disp = (render(best, canvas, H, W)*255).astype(np.uint8)
            disp = cv2.cvtColor(disp, cv2.COLOR_RGB2BGR)
            cv2.imshow("Triangle Evolution", disp)
            if cv2.waitKey(1) & 0xFF == 27:
                break

        if gen % SAVE_EVERY == 0 and gen > 0:
            out = (render(best, canvas, H, W)*255).astype(np.uint8)
            cv2.imwrite(f"best_gen_{gen:04d}.png", cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
            print(f"[{gen:04d}] saved best_gen_{gen:04d}.png  fitness={best_fit:.6f}  n_triangles={n_triangles}  pop_size={pop_size}")

    cv2.destroyAllWindows()
    print(f"Finished {GENERATIONS} gens in {time()-t0:.1f}s  best fitness {best_fit:.6f}")
