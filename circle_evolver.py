import numpy as np
import cv2
import sys

# ---------- SETTINGS ----------
N_CIRCLES = 200
POP_SIZE = 30
GENERATIONS = 5000
MUT_RATE = 0.2
SCALE = 128
DISPLAY_EVERY = 25
SAVE_EVERY = 100
TARGET_PATH = sys.argv[1] if len(sys.argv) > 1 else "your_image.jpg"
# -------------------------------

# load and downscale target image
target_img = cv2.imread(TARGET_PATH, cv2.IMREAD_GRAYSCALE)
H, W = target_img.shape
target_img = cv2.resize(target_img, (SCALE, int(H * SCALE / W)))
H, W = target_img.shape
target_img = target_img.astype(np.float32)/255.0

# preallocate canvas
canvas = np.zeros_like(target_img, dtype=np.float32)

# ---------- GENOME ----------
# Each circle: x, y, r, alpha
def random_genome():
    return np.column_stack((
        np.random.randint(0, W, N_CIRCLES),
        np.random.randint(0, H, N_CIRCLES),
        np.random.randint(1, min(W,H)//5, N_CIRCLES),
        np.random.rand(N_CIRCLES)
    ))

population = np.array([random_genome() for _ in range(POP_SIZE)])

# ---------- FITNESS ----------
def render(genome):
    canvas.fill(0)
    for x, y, r, alpha in genome:
        rr, cc = np.ogrid[:H, :W]
        mask = (rr - y)**2 + (cc - x)**2 <= r**2
        canvas[mask] = alpha + (1-alpha)*canvas[mask]
    return canvas

def fitness(genome):
    img = render(genome)
    return -np.mean((img - target_img)**2)

# ---------- MUTATION ----------
def jitter_mutate(genome):
    new_genome = genome.copy()
    mask = np.random.rand(*genome.shape) < MUT_RATE
    new_genome[mask] += np.random.randn(*genome.shape)[mask]*5
    new_genome[:,0] = np.clip(new_genome[:,0], 0, W-1)
    new_genome[:,1] = np.clip(new_genome[:,1], 0, H-1)
    new_genome[:,2] = np.clip(new_genome[:,2], 1, min(W,H)//5)
    new_genome[:,3] = np.clip(new_genome[:,3], 0, 1)
    return new_genome

# ---------- EVOLUTION ----------
for gen in range(1, GENERATIONS+1):
    fits = np.array([fitness(g) for g in population])
    best_idx = np.argmax(fits)
    best_fit = fits[best_idx]
    best_genome = population[best_idx]

    if gen % SAVE_EVERY == 0:
        out = (render(best_genome)*255).astype(np.uint8)
        cv2.imwrite(f"best_gen_{gen:04d}.png", out)
        print(f"[{gen:04d}] saved best_gen_{gen:04d}.png  fitness={best_fit:.6f}")

    # create next generation
    new_pop = []
    for _ in range(POP_SIZE):
        parent = best_genome.copy()
        child = jitter_mutate(parent)
        new_pop.append(child)
    population = np.array(new_pop)
