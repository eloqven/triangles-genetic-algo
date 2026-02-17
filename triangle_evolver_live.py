"""
Triangle Genetic Algorithm — LIVE VERSION
-----------------------------------------
Recreates a target image using semi-transparent triangles.
Displays live evolution with matplotlib.

Run:
    python triangle_evolver_live.py path_to_image.jpg
"""

import sys, os, random, numpy as np
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt

# --- CONFIG ---
TRIANGLES = 100        # number of triangles per individual
POP_SIZE = 30         # population size
GENERATIONS = 20000    # total generations
MUTATION_RATE = 0.1   # mutation probability
IMG_SIZE = (128, 128) # target image resize for speed
PREVIEW_INTERVAL = 10  # how often to update live preview
SAVE_INTERVAL = 100   # how often to save result to disk

# --- GENOME HELPERS ---

def random_triangle(width, height):
    """Create a random triangle with color + opacity."""
    return {
        "points": [(random.randint(0, width), random.randint(0, height)) for _ in range(3)],
        "color": (
            random.randint(0, 255),
            random.randint(0, 255),
            random.randint(0, 255),
            random.randint(20, 200)
        )
    }

def random_individual(width, height, n=TRIANGLES):
    return [random_triangle(width, height) for _ in range(n)]

def render_individual(individual, width, height):
    """Render all triangles to an RGBA image."""
    img = Image.new("RGBA", (width, height), (255, 255, 255, 255))
    draw = ImageDraw.Draw(img, "RGBA")
    for tri in individual:
        draw.polygon(tri["points"], fill=tri["color"])
    return img

def fitness(individual, target_array):
    """Return negative mean pixel difference (higher = better)."""
    img = render_individual(individual, *target_array.shape[:2])
    img_array = np.array(img.convert("RGB"), dtype=np.int16)
    diff = np.abs(target_array - img_array)
    return -np.mean(diff)

# --- GENETIC OPERATORS ---

def crossover(p1, p2):
    """One-point crossover."""
    cut = random.randint(0, len(p1) - 1)
    return p1[:cut] + p2[cut:]

def mutate(individual, width, height):
    """Replace or jitter some triangles."""
    new = []
    for tri in individual:
        if random.random() < MUTATION_RATE:
            if random.random() < 0.3:
                tri = random_triangle(width, height)
            else:
                t = tri.copy()
                pts = []
                for x, y in t["points"]:
                    x = min(max(x + random.randint(-10, 10), 0), width)
                    y = min(max(y + random.randint(-10, 10), 0), height)
                    pts.append((x, y))
                t["points"] = pts
                r, g, b, a = t["color"]
                t["color"] = (
                    min(max(r + random.randint(-15, 15), 0), 255),
                    min(max(g + random.randint(-15, 15), 0), 255),
                    min(max(b + random.randint(-15, 15), 0), 255),
                    min(max(a + random.randint(-20, 20), 20), 255),
                )
                tri = t
        new.append(tri)
    return new

# --- EVOLUTION WITH LIVE PREVIEW ---

def evolve_live(target_img):
    width, height = target_img.size
    target_array = np.array(target_img.convert("RGB"))

    population = [random_individual(width, height) for _ in range(POP_SIZE)]

    # --- setup matplotlib ---
    plt.ion()
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.axis("off")
    img_display = ax.imshow(np.zeros((height, width, 3), dtype=np.uint8))
    fig.canvas.manager.set_window_title("Triangle Evolution")

    for gen in range(GENERATIONS):
        scored = [(fitness(ind, target_array), ind) for ind in population]
        scored.sort(key=lambda x: x[0], reverse=True)
        best_fit, best = scored[0]

        # evolution log
        print(f"Gen {gen:04d} | Best fitness: {best_fit:.2f}")

        # save snapshots
        if gen % SAVE_INTERVAL == 0 or gen == GENERATIONS - 1:
            out = render_individual(best, width, height)
            os.makedirs("evolution_output", exist_ok=True)
            out.save(f"evolution_output/gen_{gen:04d}.png")

        # live preview
        if gen % PREVIEW_INTERVAL == 0:
            img = render_individual(best, width, height)
            img_display.set_data(np.array(img.convert("RGB")))
            fig.canvas.draw()
            fig.canvas.flush_events()

        # next generation
        next_gen = [best]
        while len(next_gen) < POP_SIZE:
            p1, p2 = random.choices(scored[:POP_SIZE // 2], k=2)
            child = crossover(p1[1], p2[1])
            child = mutate(child, width, height)
            next_gen.append(child)
        population = next_gen

    plt.ioff()
    plt.show()

    return best

# --- MAIN ---

def main():
    if len(sys.argv) < 2:
        print("Usage: python triangle_evolver_live.py path_to_image")
        sys.exit(1)

    path = sys.argv[1]
    target = Image.open(path).convert("RGB").resize(IMG_SIZE)
    best = evolve_live(target)
    render_individual(best, *IMG_SIZE).save("final_result.png")
    print("✅ Evolution complete! Check 'evolution_output/' and 'final_result.png'.")

if __name__ == "__main__":
    main()
