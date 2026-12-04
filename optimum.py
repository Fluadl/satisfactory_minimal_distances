
import numpy as np
from ast import literal_eval


def geometric_median(points, epsilon=1e-8, max_iter=10000):

    # Arithmetisches Mittel als Startpunkt
    p = np.mean(points, axis=0)

    for k in range(1, max_iter + 1):

        # Euklidische Distanzen
        distances = np.linalg.norm(points - p, axis=1)

        # Inverse Distanzen (Division durch 0 vermeiden)
        inverse_distances = 1 / np.maximum(distances, 1e-15)

        # Normierung der Gewichte
        weights = inverse_distances / np.sum(inverse_distances)

        # Konvexkombination
        p_new = weights @ points

        # Abbruchbedingung
        if np.linalg.norm(p_new - p) < epsilon:
            return p_new, k, True

        p = p_new

    return p, max_iter, False


# Koordinaten einlesen
points = []

print("Koordinaten in der Form (x,y) eingeben.")
print("Für Abbruch Enter.\n")

while True:

    entry = input(f"Punkt {len(points) + 1}: ")

    if not entry.strip():
        break

    try:
        x, y = literal_eval(entry)
        point = np.array([float(x), float(y)])

        if not np.all(np.isfinite(point)):
            raise ValueError

        points.append(point)

    except (ValueError, SyntaxError, TypeError, OverflowError):
        print("Ungueltige Eingabe. Beispiel: (3,5)")

if len(points) == 0:
    print("Keine Punkte eingegeben.")
    exit()

points = np.array(points)

# Optimum berechnen
optimum, iterations, converged = geometric_median(points)

# Wert der Zielfunktion
distance_sum = np.sum(
    np.linalg.norm(points - optimum, axis=1)
)

print("\n--- Ergebnis ---")
print(f"x_m = {optimum[0]:.8f}")
print(f"y_m = {optimum[1]:.8f}")
print(f"Iterationen = {iterations}")

