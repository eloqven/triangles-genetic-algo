import numpy as np
import matplotlib
matplotlib.use("Agg")  # ensures offscreen rendering
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from PIL import Image
import random

# ==== CONFIG ====
TARGET_PATH = "target.jpg"  # Your image here
POP_SIZE = 25
N_TRIANGLES = 30
MUT_RATE = 0.1
JITTER_AMOUNT = 10
MAX_GENERATIONS = 50000
ANNEAL_DECAY = 0.9995

# ==== LOAD TARGET ====
target = np.array(Image.open(TARGET_PATH).convert("RGB").resize((128, 128))) / 255.0
H, W, _ = target.shape

# ==== HELPERS ====
def random_triangle():
    pts = np.random.randint(0, min(H, W), (3, 2))
    color = np.random.rand(4)
    color[3] = np.random.uniform(0.05, 0.6)
    return pts, color

def create_genome():
    return [random_triangle() for _ in range(N_TRIANGLES)]

# def render(genome): //old
    fig, ax = plt.subplots(figsize=(2, 2))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.invert_yaxis()
    for pts, color in genome:
        ax.add_patch(Polygon(pts, closed=True, color=color))
    fig.canvas.draw()
    img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    plt.close(fig)
    img = img.reshape((int(fig.bbox.bounds[3]), int(fig.bbox.bounds[2]), 3)) / 255.0
    return img[:H, :W, :]

def render(genome):
    # import matplotlib
    # matplotlib.use("Agg")  # ensures offscreen rendering
    fig, ax = plt.subplots(figsize=(2, 2), dpi=64)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.invert_yaxis()

    for pts, color in genome:
        color = np.clip(color, 0, 1)  # ✅ clamp RGBA between 0–1
        ax.add_patch(Polygon(pts, closed=True, color=color))

    fig.canvas.draw_idle()
    fig.canvas.flush_events()

    # Convert to numpy array safely
    buf = fig.canvas.buffer_rgba()
    img = np.asarray(buf, dtype=np.uint8)[..., :3] / 255.0

    plt.close(fig)
    return img[:H, :W, :]

def fitness(genome):
    img = render(genome)
    diff = np.mean((img - target) ** 2)
    return 1 / (diff + 1e-6)

def crossover(p1, p2):
    cut = random.randint(1, N_TRIANGLES - 1)
    return p1[:cut] + p2[cut:]

def jitter_mutate(genome, temperature):
    child = [t for t in genome]
    for _ in range(int(MUT_RATE * len(child))):
        i = random.randrange(len(child))
        pts, color = child[i]

        # jitter points
        pts = pts + np.random.randint(-JITTER_AMOUNT, JITTER_AMOUNT + 1, pts.shape)
        pts = np.clip(pts, 0, min(H, W))

        # slight color & opacity mutation
        color = np.clip(color, 0.0, 1.0)
        color[3] = np.clip(color[3], 0.05, 0.6)
        child[i] = (pts, color)
    return child

# ==== INITIALIZE ====
population = [create_genome() for _ in range(POP_SIZE)]
fitnesses = np.array([fitness(g) for g in population])
temperature = 1.0

# ==== LIVE PLOT ====
plt.ion()
fig, (ax_img, ax_best) = plt.subplots(1, 2, figsize=(6, 3))
ax_img.set_title("Target")
ax_img.imshow(target)
ax_best.set_title("Evolving...")
im_best = ax_best.imshow(np.zeros_like(target))
plt.tight_layout()

# ==== MAIN LOOP ====
for gen in range(MAX_GENERATIONS):
    new_pop = []
    for _ in range(POP_SIZE):
        p1, p2 = random.choices(population, weights=fitnesses, k=2)
        child = crossover(p1, p2)
        child = jitter_mutate(child, temperature)
        new_pop.append(child)

    new_fits = np.array([fitness(g) for g in new_pop])
    combined = population + new_pop
    combined_fits = np.concatenate([fitnesses, new_fits])
    idx = np.argsort(combined_fits)[-POP_SIZE:]
    population = [combined[i] for i in idx]
    fitnesses = combined_fits[idx]

    # Simulated annealing: occasionally accept worse solution
    if random.random() < temperature * 0.2:
        i = random.randrange(POP_SIZE)
        population[i] = create_genome()
        fitnesses[i] = fitness(population[i])

    best_genome = population[np.argmax(fitnesses)]
    if gen % 10 == 0:
        best_img = render(best_genome)
        im_best.set_data(best_img)
        ax_best.set_title(f"Gen {gen} | Fitness: {max(fitnesses):.4f}")
        plt.pause(0.01)

    temperature *= ANNEAL_DECAY

plt.ioff()
plt.show()
