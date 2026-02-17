# triangle_evolver_vectorized.py
import cv2
import numpy as np
import sys
import random
from time import time

# ---------- CONFIG -----------------------
TARGET_PATH = sys.argv[1] if len(sys.argv) > 1 else "your_image.jpg"
SCALE = 128
GENERATIONS = 5000
DISPLAY_EVERY = 25
SAVE_EVERY = 100
POP_SIZE = 30
N_TRIANGLES = 75
MUT_RATE = 0.2
# -----------------------------------------

def load_target(path, scale):
    target = cv2.imread(path)
    if target is None:
        raise FileNotFoundError(f"Cannot load image {path}")
    h, w = target.shape[:2]
    factor = scale / max(h, w)
    target = cv2.resize(target, (int(w*factor), int(h*factor)))
    target = cv2.cvtColor(target, cv2.COLOR_BGR2RGB)
    return target.astype(np.float32)/255.0

# -------- INIT POPULATION ----------------
def init_population(pop_size, n_triangles, W, H):
    points = np.random.randint(0, [W,H], (pop_size, n_triangles, 3,2), dtype=np.int32)
    colors = np.random.rand(pop_size, n_triangles, 4)
    colors[...,3] = 0.05 + 0.55*colors[...,3]
    return points, colors

# -------- MUTATION -----------------------
def jitter_mutate(points, colors, W, H, temp):
    pts = points.copy()
    cols = colors.copy()
    mask = np.random.rand(*pts.shape[:2]) < MUT_RATE
    jitter = np.random.normal(0, 12*temp, pts.shape)
    # pts = np.clip(pts + (mask[...,None] * jitter).astype(np.int32), 0, [W-1,H-1])
    mask_expanded = mask[..., None, None]  # shape: (POP_SIZE, N_TRIANGLES, 1, 1)
    pts = np.clip(pts + (mask_expanded * jitter).astype(np.int32), 0, [W-1,H-1])

    col_jitter = np.random.normal(0, 0.08*temp, cols.shape)
    # cols = np.clip(cols + (mask[...,None] * col_jitter), 0.0, 1.0)
    mask_expanded = mask[..., None]  # shape: (POP_SIZE, N_TRIANGLES, 1)
    cols = np.clip(cols + (mask_expanded * col_jitter), 0.0, 1.0)

    cols[...,3] = np.clip(cols[...,3], 0.05, 0.6)
    return pts, cols

# --------- RENDER ------------------------
def render(points, colors, H, W):
    canvas = np.ones((H, W, 3), np.float32)
    for tri_pts, tri_col in zip(points, colors):
        overlay = np.zeros((H,W,4), np.float32)
        cv2.fillConvexPoly(overlay, tri_pts, tri_col)
        alpha = overlay[...,3:4]
        canvas[:] = alpha*overlay[...,:3] + (1-alpha)*canvas
    return np.clip(canvas,0,1)

# -------- FITNESS -----------------------
def fitness(points, colors, target, H, W):
    img = render(points, colors, H, W)
    return -np.mean((img - target)**2)

# --------- MAIN LOOP --------------------
def main():
    target_f = load_target(TARGET_PATH, SCALE)
    H, W, _ = target_f.shape
    t0 = time()

    points_pop, colors_pop = init_population(POP_SIZE, N_TRIANGLES, W, H)
    fitnesses = np.array([fitness(points_pop[i], colors_pop[i], target_f, H, W) for i in range(POP_SIZE)])
    best_idx = np.argmax(fitnesses)
    best_points, best_colors = points_pop[best_idx], colors_pop[best_idx]
    best_fit = fitnesses[best_idx]

    for gen in range(1, GENERATIONS+1):
        progress = gen/GENERATIONS
        temp = max(0.2, 1.0-progress)
        new_points, new_colors = jitter_mutate(points_pop, colors_pop, W, H, temp)

        fitnesses = np.array([fitness(new_points[i], new_colors[i], target_f, H, W) for i in range(POP_SIZE)])
        best_idx = np.argmax(fitnesses)
        if fitnesses[best_idx] > best_fit:
            best_fit = fitnesses[best_idx]
            best_points, best_colors = new_points[best_idx], new_colors[best_idx]

        points_pop, colors_pop = new_points, new_colors

        if gen % DISPLAY_EVERY == 0:
            disp = (render(best_points, best_colors, H, W)*255).astype(np.uint8)
            cv2.imshow("Triangle Evolution", cv2.cvtColor(disp, cv2.COLOR_RGB2BGR))
            if cv2.waitKey(1) & 0xFF == 27:
                break

        if gen % SAVE_EVERY == 0:
            out = (render(best_points, best_colors, H, W)*255).astype(np.uint8)
            cv2.imwrite(f"best_gen_{gen:04d}.png", cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
            print(f"[{gen:04d}] saved best_gen_{gen:04d}.png  fitness={best_fit:.6f}")

    cv2.destroyAllWindows()
    print(f"Finished {GENERATIONS} generations in {time()-t0:.1f}s  best fitness {best_fit:.6f}")

if __name__ == "__main__":
    main()
