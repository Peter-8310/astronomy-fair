import numpy as np

G = 6.67430e-11
c = 299792458.0
AU = 1.495978707e11
DAY = 86400.0

class Body:
    def __init__(self, name, color, mass, diameter, position_initial, orbital_velocity):
        self.name = name
        self.color = color
        self.m = float(mass)
        self.radius = float(diameter) / 2.0
        self.pos = np.array(position_initial, dtype=float)
        self.v = np.array(orbital_velocity, dtype=float)
        self.a = np.zeros(3, dtype=float)
        self.a_prev = np.zeros(3, dtype=float)

    def update_position(self, dt):
        self.pos += (self.v + 0.5 * self.a * dt) * dt
        self.a_prev = self.a.copy()
        self.a[:] = 0.0

    def update_velocity(self, dt):
        self.v += 0.5 * (self.a_prev + self.a) * dt


def compute_gravity(bodies: list[Body], use_1pn: bool = True):
    n = len(bodies)
    for b in bodies:
        b.a[:] = 0.0

    for i in range(n):
        bi = bodies[i]
        vi2 = np.dot(bi.v, bi.v)

        for j in range(n):
            if i == j:
                continue
            bj = bodies[j]

            # Vector pointing FROM j TO i
            r_vec = bi.pos - bj.pos
            r2 = np.dot(r_vec, r_vec)
            r = np.sqrt(r2)
            if r == 0.0:
                continue

            n_vec = r_vec / r

            # 1. Newtonian acceleration on body i due to body j
            a_newton = -(G * bj.m / r2) * n_vec
            bi.a += a_newton

            # 2. First Post-Newtonian (1PN) EIH correction on body i due to body j
            if use_1pn:
                vj2 = np.dot(bj.v, bj.v)
                vivj = np.dot(bi.v, bj.v)
                n_vi = np.dot(n_vec, bi.v)
                n_vj = np.dot(n_vec, bj.v)

                # Potential sums for N-body 1PN terms
                phi_i = sum(G * bodies[k].m / np.linalg.norm(bi.pos - bodies[k].pos) for k in range(n) if k != i)
                phi_j = sum(G * bodies[k].m / np.linalg.norm(bj.pos - bodies[k].pos) for k in range(n) if k != j)

                radial_coeff = (
                    4.0 * phi_i
                    + phi_j
                    - vi2
                    - 2.0 * vj2
                    + 4.0 * vivj
                    + 1.5 * (n_vj ** 2)
                    - 0.5 * np.dot(bj.pos - bi.pos, np.zeros(3)) # placeholder for O(1/c^4)
                )

                # Standard 1PN pairwise + N-body potential acceleration
                a_1pn = (G * bj.m / (c**2 * r2)) * (
                    (
                        4.0 * G * bj.m / r
                        + 5.0 * G * bi.m / r
                        + 4.0 * sum(G * bodies[k].m / np.linalg.norm(bi.pos - bodies[k].pos) for k in range(n) if k not in (i, j))
                        + sum(G * bodies[k].m / np.linalg.norm(bj.pos - bodies[k].pos) for k in range(n) if k not in (i, j))
                        - vi2
                        - 2.0 * vj2
                        + 4.0 * vivj
                        + 1.5 * (n_vj ** 2)
                    ) * (-n_vec)
                    + (4.0 * n_vi - 3.0 * n_vj) * (bi.v - bj.v)
                )
                bi.a += a_1pn

def compute_potentials(bodies):
    U = []
    for i, bi in enumerate(bodies):
        Ui = 0.0
        for k, bk in enumerate(bodies):
            if i == k:
                continue
            r = np.linalg.norm(bi.pos - bk.pos)
            Ui += G * bk.m / r
        U.append(Ui)
    return U

def simulate(bodies:list[Body], dt):
    for b in bodies:
        b.update_position(dt)

    compute_gravity(bodies)

    for b in bodies:
        b.update_velocity(dt)