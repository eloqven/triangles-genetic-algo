import sys, os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import cv2

try:
    import cupy as cp
    gpu = True
except ImportError:
    print("CuPy not found, using CPU only")
    gpu = False

# -----------------------------
# SETTINGS
# -----------------------------
N_TRIANGLES = 75
POP_SIZE    = 50
GENERATIONS = 2000
MUT_RATE    = 0.2
DISPLAY_EVERY = 25
SAVE_EVERY = 100
SCALE = 128
TARGET_PATH = sys.argv[1] if len(sys.argv)>1 else "your_image.jpg"
OUT_DIR = "output"
os.makedirs(OUT_DIR, exist_ok=True)

# -----------------------------
# LOAD TARGET IMAGE
# -----------------------------
target = cv2.imread(TARGET_PATH)
H, W = target.shape[:2]
ratio = SCALE / max(H,W)
target = cv2.resize(target, (int(W*ratio), int(H*ratio)))
H, W = target.shape[:2]
target = cv2.cvtColor(target, cv2.COLOR_BGR2RGB) / 255.0

if gpu:
    target_gpu = cp.array(target)
else:
    target_gpu = target
# pick array module
xp = cp if gpu else np

# -----------------------------
# INIT POPULATION
# -----------------------------
def init_population(pop_size, n_triangles, W, H):
    points = xp.random.randint(0, [W,H], size=(pop_size, n_triangles, 3,2), dtype=xp.int32)
    colors = xp.random.rand(pop_size, n_triangles, 4).astype(xp.float32)
    colors[...,3] = xp.clip(colors[...,3], 0.05, 0.6)
    return points, colors

points_pop, colors_pop = init_population(POP_SIZE, N_TRIANGLES, W, H)

# -----------------------------
# MUTATION
# -----------------------------
def jitter_mutate(points, colors, temp):
    pts = points.copy()
    cols = colors.copy()
    
    mask = xp.random.rand(*pts.shape[:2]) < MUT_RATE
    jitter = xp.random.normal(0, 12*temp, pts.shape)
    mask_expanded = mask[..., None, None]
    pts = xp.clip(pts + (mask_expanded * jitter).astype(xp.int32), 0, [W-1,H-1])

    col_jitter = xp.random.normal(0, 0.08*temp, cols.shape)
    mask_col = mask[..., None]
    cols = xp.clip(cols + (mask_col * col_jitter), 0.0, 1.0)
    cols[...,3] = xp.clip(cols[...,3], 0.05,0.6)
    return pts, cols

# -----------------------------
# RENDER (CPU, Matplotlib)
# -----------------------------
def render(genome_pts, genome_cols):
    canvas = np.zeros((H,W,3), dtype=np.float32)
    for pts, col in zip(genome_pts, genome_cols):
        poly = Polygon(pts, closed=True, color=col)
        fig, ax = plt.subplots()
        ax.add_patch(poly)
        ax.set_xlim(0,W)
        ax.set_ylim(H,0)
        ax.axis('off')
        fig.canvas.draw()
        img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        img = img.reshape(H,W,3).astype(np.float32)/255.0
        plt.close(fig)
        canvas = canvas + img*col[3]
    return np.clip(canvas,0,1)

# -----------------------------
# FITNESS
# -----------------------------
def fitness(genome_pts, genome_cols):
    # if using GPU, convert to CPU arrays for rendering
    if gpu:   # gpu = True if CuPy imported
        pts = cp.asnumpy(genome_pts)
        cols = cp.asnumpy(genome_cols)
    else:
        pts = genome_pts
        cols = genome_cols
    canvas.fill(0)  # reuse preallocated canvas
    for i in range(N_TRIANGLES):
        pts_i = pts[i].astype(np.int32)
        col_i = cols[i]
        rr, cc = polygon(pts_i[:,1], pts_i[:,0], canvas.shape)
        alpha = col_i[3]
        for c in range(3):
            canvas[rr,cc,c] = (1-alpha)*canvas[rr,cc,c] + alpha*col_i[c]*255
    return -np.mean((canvas - target_img)**2) / (255.0**2)

# -----------------------------
# EVOLUTION LOOP
# -----------------------------
best_fitness = -np.inf
best_genome = None
temp = 1.0

for gen in range(1,GENERATIONS+1):
    # MUTATE
    new_pts, new_cols = jitter_mutate(points_pop, colors_pop, temp)
    
    # EVALUATE
    fits = np.array([fitness(new_pts[i], new_cols[i]) for i in range(POP_SIZE)])
    
    # SELECT
    for i in range(POP_SIZE):
        if fits[i] > best_fitness:
            best_fitness = fits[i]
            best_genome = (cp.asnumpy(new_pts[i]), cp.asnumpy(new_cols[i]))
    
    # REPLACE
    points_pop, colors_pop = new_pts, new_cols
    
    # COOL DOWN
    temp *= 0.995
    
    # LOG
    if gen % DISPLAY_EVERY == 0:
        print(f"[{gen:04d}] best fitness={best_fitness:.6f}")
    if gen % SAVE_EVERY == 0:
        img_out = render(*best_genome)
        cv2.imwrite(f"{OUT_DIR}/best_gen_{gen:04d}.png", (img_out*255).astype(np.uint8))
