import numpy as np

NUM_POINTS = 2000  # points on the exact airfoil, before they are distributed for the mesh

# Position of the camber change r, k1 for a design lift coefficient of 0.3, and k2/k1.
# Key: second and third digit of the airfoil name.
NACA5_CONSTANTS = {
    (1, 0): (0.0580, 361.400, 0.0),
    (2, 0): (0.1260, 51.640, 0.0),
    (3, 0): (0.2025, 15.957, 0.0),
    (4, 0): (0.2900, 6.643, 0.0),
    (5, 0): (0.3910, 3.230, 0.0),
    (2, 1): (0.1300, 51.990, 0.000764),
    (3, 1): (0.2170, 15.793, 0.00677),
    (4, 1): (0.3180, 6.520, 0.0303),
    (5, 1): (0.4410, 3.191, 0.1355),
}


def compute_naca_surfaces(name: str, chord: float) -> tuple[np.ndarray, np.ndarray]:
    """Calculates the upper and lower surface of a NACA 4- or 5-digit airfoil, from leading to trailing edge."""
    digits = name.upper().replace("NACA", "")
    for separator in " _-":
        digits = digits.replace(separator, "")
    if not digits.isdigit() or len(digits) not in (4, 5):
        raise ValueError(f"Unsupported NACA format: {name}")

    # Cosine spacing puts more points at both edges.
    x = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, NUM_POINTS)))
    if len(digits) == 4:
        camber, slope = compute_naca4_camber(digits, x)
    else:
        camber, slope = compute_naca5_camber(digits, x)

    # Thickness is added at a right angle to the camber line.
    half_thickness = compute_thickness_distribution(int(digits[-2:]) / 100, x)
    theta = np.arctan(slope)
    upper = np.column_stack([x - half_thickness * np.sin(theta), camber + half_thickness * np.cos(theta)])
    lower = np.column_stack([x + half_thickness * np.sin(theta), camber - half_thickness * np.cos(theta)])

    # With camber, the point furthest to the front is slightly behind the start of the camber line.
    curve = chord * np.vstack([upper[::-1], lower[1:]])
    leading_edge = np.argmin(curve[:, 0])
    return curve[leading_edge::-1], curve[leading_edge:]


def compute_thickness_distribution(thickness: float, x: np.ndarray) -> np.ndarray:
    """The last coefficient is 0.1036 instead of 0.1015, which closes the trailing edge."""
    return 5.0 * thickness * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)


def compute_naca4_camber(digits: str, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns the camber line and its slope."""
    m = int(digits[0]) / 100  # maximum camber
    p = int(digits[1]) / 10  # its position
    if p == 0:
        return np.zeros_like(x), np.zeros_like(x)

    front = x < p
    camber = np.where(
        front,
        m / p**2 * (2 * p * x - x**2),
        m / (1 - p) ** 2 * (1 - 2 * p + 2 * p * x - x**2),
    )
    slope = np.where(front, 2 * m / p**2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    return camber, slope


def compute_naca5_camber(digits: str, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns the camber line and its slope."""
    key = (int(digits[1]), int(digits[2]))
    if key not in NACA5_CONSTANTS:
        raise ValueError(f"Unsupported NACA 5-digit camber line: {digits}")
    r, k1, k2_k1 = NACA5_CONSTANTS[key]
    k1 = k1 * int(digits[0]) / 2  # the constants are for a first digit of 2

    front = x < r
    if key[1] == 0:
        camber = np.where(front, k1 / 6 * (x**3 - 3 * r * x**2 + r**2 * (3 - r) * x), k1 * r**3 / 6 * (1 - x))
        slope = np.where(front, k1 / 6 * (3 * x**2 - 6 * r * x + r**2 * (3 - r)), -k1 * r**3 / 6)
    else:  # reflexed camber line
        common = -k2_k1 * (1 - r) ** 3 - r**3
        camber = k1 / 6 * (np.where(front, 1.0, k2_k1) * (x - r) ** 3 + common * x + r**3)
        slope = k1 / 6 * (np.where(front, 1.0, k2_k1) * 3 * (x - r) ** 2 + common)
    return camber, slope
