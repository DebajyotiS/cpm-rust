"""CC3D port of the morphogenesis engine's growth (and, in cyst mode, its lumen).

Usage: python run_cc3d_grow.py MODE PREFIX SEED STOP_CELLS MAX_MCS CONNECTIVITY OUT_JSON
  MODE: grow | cyst

Ported from crates/cpm-core/src/morphogenesis/mod.rs, every UPDATE = 5 MCS:
  growth    if V > fill * V*: V* = min(V* + dt * birth / (cycle * spread), 2 * birth),
            spread = max(1 + noise * N(0,1), 0.5), drawn per cell cycle
  division  when V* >= 2 birth and V > 1.7 birth: random plane through the centroid;
            both daughters get V* = birth and a fresh spread
  (cyst)    pump: per lumen, faces = epithelium-lumen face contacts, breach = lumen-medium
            faces, n_lining = epithelial cells touching it;
            P = 2 lambda_L (V* - V); flow = rate*drive*faces - (rate*faces + leak*n_lining) P
                - breach_leak * breach; V* += dt * flow
            nucleation: each epithelium-epithelium face between two cells not yet touching
            a lumen opens one with probability dt * nucleation_rate; the new lumen takes the
            sites of either cell within r^2 <= 6 of the chosen face, face-connected
            fusion: lumens that touch merge
Not ported: per-face polarity (contact energies here are per type, apical values used for
epithelium-lumen), polarity-oriented division, interface stiffness, matrix elasticity,
thread trimming, maturation.
"""

import json
import sys
import time

import numpy as np
from cc3d.core.PyCoreSpecs import (
    BoundaryPixelTrackerPlugin,
    CellTypePlugin,
    CenterOfMassPlugin,
    ConnectivityGlobalPlugin,
    ContactPlugin,
    Metadata,
    NeighborTrackerPlugin,
    PIFInitializer,
    PixelTrackerPlugin,
    PottsCore,
    VolumePlugin,
)
from cc3d.core.PySteppables import MitosisSteppableBase
from cc3d.core.simservice.CC3DSimService import CC3DSimService
from cc3d.cpp import CompuCell

mode, prefix, seed, stop_cells, max_mcs, connectivity, out = sys.argv[1:]
seed, stop_cells, max_mcs, connectivity = (
    int(seed),
    int(stop_cells),
    int(max_mcs),
    bool(int(connectivity)),
)
UPDATE = 5
CC3D_J = 1 / ((6 + 12 * np.sqrt(2)) / 4 / 3.0)  # engine J -> 18-neighbour J

if mode == "grow":
    P = dict(
        V=500,
        lambda_v=0.2,
        cycle=400,
        noise=0.2,
        fill=0.9,
        J={("Medium", "Epi"): 2.0, ("Epi", "Epi"): 1.5},
    )
else:  # the engine's 3D cyst preset, engine units converted to the 18-neighbour stencil
    P = dict(
        V=450,
        lambda_v=0.06,
        cycle=800,
        noise=0.25,
        fill=0.86,
        lambda_l=0.01,
        pump_rate=0.02,
        drive=0.8,
        leak=0.02,
        breach_leak=0.5,
        nucleation=0.0005,
        seed_volume=70,
        J={
            ("Medium", "Epi"): 1.15 * CC3D_J,
            ("Epi", "Epi"): 1.2 * CC3D_J,
            ("Epi", "Lumen"): 0.5 * CC3D_J,
            ("Medium", "Lumen"): 15.0 * CC3D_J,
            ("Lumen", "Lumen"): 0.0,
        },
    )
types = ["Epi"] + (["Lumen"] if mode == "cyst" else [])
labels = np.load(prefix + "_labels.npy")
L = labels.shape[0]
work = out[:-5]
rng = np.random.default_rng(seed + 1000)

with open(work + "_init.piff", "w") as f:
    for x, y, z in np.argwhere(labels > 0):
        f.write(f"{labels[x, y, z]} Epi {x} {x} {y} {y} {z} {z}\n")

specs = [
    Metadata(num_processors=1),
    PottsCore(
        dim_x=L,
        dim_y=L,
        dim_z=L,
        steps=max_mcs + 10,
        fluctuation_amplitude=1.0,
        neighbor_order=1,
        random_seed=seed,
    ),
    CellTypePlugin(*types),
    CenterOfMassPlugin(),
    PixelTrackerPlugin(),
    BoundaryPixelTrackerPlugin(neighbor_order=1),
    NeighborTrackerPlugin(),
]
vol = VolumePlugin()  # no type parameters: per-cell targetVolume/lambdaVolume apply
con = ContactPlugin(neighbor_order=2)
names = ["Medium"] + types
for i, a in enumerate(names):
    for b in names[i:]:
        con.param_new(a, b, P["J"].get((a, b), P["J"].get((b, a), 0.0)))
specs += [vol, con, PIFInitializer(pif_name=work + "_init.piff")]
if connectivity:
    specs.append(ConnectivityGlobalPlugin(True, *types))

FACES = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]


class Tissue(MitosisSteppableBase):
    def __init__(self, frequency=UPDATE):
        super().__init__(frequency)
        global TISSUE
        TISSUE = self
        self.growth = {}
        self.birth = {}

    def start(self):
        for cell in self.cell_list:
            self.reset(cell)

    def reset(self, cell):
        cell.targetVolume = P["V"]
        cell.lambdaVolume = P["lambda_v"]
        self.birth[cell.id] = P["V"]
        spread = max(1 + P["noise"] * rng.standard_normal(), 0.5)
        self.growth[cell.id] = P["V"] / (P["cycle"] * spread)

    def epithelium(self):
        return [c for c in self.cell_list if c.type == self.EPI]

    def step(self, mcs):
        dt = UPDATE
        n = len(self.epithelium())
        ready = []
        for cell in self.epithelium():
            if n < stop_cells and cell.volume > P["fill"] * cell.targetVolume:
                cell.targetVolume = min(
                    cell.targetVolume + dt * self.growth[cell.id], 2 * self.birth[cell.id]
                )
            if (
                cell.targetVolume >= 2 * self.birth[cell.id]
                and cell.volume > 1.7 * self.birth[cell.id]
            ):
                ready.append(cell)
        for cell in ready:
            if len(self.epithelium()) >= stop_cells:
                break
            self.divide_cell_random_orientation(cell)
        if mode == "cyst":
            self.fuse()
            self.pump(dt)
            self.nucleate(dt)

    def update_attributes(self):
        self.child_cell.type = self.parent_cell.type
        self.reset(self.parent_cell)
        self.reset(self.child_cell)

    # ---- lumen ----
    def lumens(self):
        return [c for c in self.cell_list if c.type == self.LUMEN]

    def faces_of(self, cell):
        """(lining faces, lining cell ids, breach faces) from the lumen's boundary pixels."""
        lining, cells, breach = 0, set(), 0
        for bp in self.get_cell_boundary_pixel_list(cell):
            p = bp.pixel
            for dx, dy, dz in FACES:
                x, y, z = p.x + dx, p.y + dy, p.z + dz
                if not (0 <= x < L and 0 <= y < L and 0 <= z < L):
                    continue
                other = self.cell_field[x, y, z]
                if other is None:
                    breach += 1
                elif other.type == self.EPI:
                    lining += 1
                    cells.add(other.id)
        return lining, cells, breach

    def pump(self, dt):
        for lum in self.lumens():
            lining, cells, breach = self.faces_of(lum)
            pressure = 2 * P["lambda_l"] * (lum.targetVolume - lum.volume)
            flow = (
                P["pump_rate"] * P["drive"] * lining
                - (P["pump_rate"] * lining + P["leak"] * len(cells)) * pressure
                - P["breach_leak"] * breach
            )
            lum.targetVolume = max(lum.targetVolume + dt * flow, 0.0)
            lum.lambdaVolume = P["lambda_l"]

    def fuse(self):
        for lum in self.lumens():
            for nb, _ in self.get_cell_neighbor_data_list(lum):
                if nb is not None and nb.type == self.LUMEN and nb.id != lum.id:
                    keep, gone = (lum, nb) if lum.volume >= nb.volume else (nb, lum)
                    keep.targetVolume += gone.targetVolume
                    for pp in list(self.get_cell_pixel_list(gone)):
                        self.cell_field[pp.pixel.x, pp.pixel.y, pp.pixel.z] = keep
                    return  # one fusion per update; the lists changed

    def nucleate(self, dt):
        touching = set()
        for lum in self.lumens():
            for nb, _ in self.get_cell_neighbor_data_list(lum):
                if nb is not None:
                    touching.add(nb.id)
        chance = dt * P["nucleation"]
        for a in self.epithelium():
            if a.id in touching or a.volume < 0.3 * P["V"]:
                continue
            for b, area in self.get_cell_neighbor_data_list(a):
                if b is None or b.type != self.EPI or b.id in touching or b.id < a.id:
                    continue
                # Faces counted by the neighbour tracker; each opens with `chance`.
                if rng.random() >= 1 - (1 - chance) ** area:
                    continue
                self.open_lumen(a, b)
                touching.update((a.id, b.id))
                break

    def open_lumen(self, a, b):
        sites = []
        for bp in self.get_cell_boundary_pixel_list(a):
            p = bp.pixel
            for dx, dy, dz in FACES:
                x, y, z = p.x + dx, p.y + dy, p.z + dz
                if 0 <= x < L and 0 <= y < L and 0 <= z < L:
                    o = self.cell_field[x, y, z]
                    if o is not None and o.id == b.id:
                        sites.append((p.x, p.y, p.z))
        if not sites:
            return
        c = sites[rng.integers(len(sites))]
        lum = self.new_cell(self.LUMEN)
        lum.targetVolume = P["seed_volume"]
        lum.lambdaVolume = P["lambda_l"]
        grown, head, seen = [c], 0, {c}
        self.cell_field[c] = lum
        while head < len(grown):
            s = grown[head]
            head += 1
            for dx, dy, dz in FACES:
                q = (s[0] + dx, s[1] + dy, s[2] + dz)
                if q in seen or not all(0 <= v < L for v in q):
                    continue
                seen.add(q)
                o = self.cell_field[q]
                if (
                    o is not None
                    and o.id in (a.id, b.id)
                    and sum((q[i] - c[i]) ** 2 for i in range(3)) <= 6
                ):
                    self.cell_field[q] = lum
                    grown.append(q)


sim = CC3DSimService()
sim.register_specs(specs)
sim.register_steppable(steppable=Tissue, frequency=UPDATE)
sim.run()
sim.init()
sim.start()
import cc3d.CompuCellSetup as CS  # noqa: E402

potts = CS.persistent_globals.simulator.getPotts()
inventory = potts.getCellInventory()


def census():
    cells = lumens = lv = 0
    for c in TISSUE.cell_list:
        if c.type == 1:
            cells += 1
        elif c.type == 2:
            lumens += 1
            lv += c.volume
    return cells, lumens, lv


rows, t, mcs = [], time.perf_counter(), 0
while mcs < max_mcs:
    sim.step()
    mcs += 1
    if mcs % 50 == 0:
        dt = time.perf_counter() - t
        cells, lumens, lv = census()
        rows.append([mcs, cells, lumens, lv, dt])
        if cells >= stop_cells:
            break
        t = time.perf_counter()

field = potts.getCellFieldG()
final = np.zeros((L, L, L), dtype=np.uint32)
kinds = {}
pt = CompuCell.Point3D()
for x in range(L):
    pt.x = x
    for y in range(L):
        pt.y = y
        for z in range(L):
            pt.z = z
            c = field.get(pt)
            if c is not None:
                final[x, y, z] = c.id
                kinds[c.id] = int(c.type)
np.save(work + "_final.npy", final)
np.save(work + "_final_kinds.npy", np.array([kinds.get(i, 0) for i in range(int(final.max()) + 1)]))
json.dump(
    {
        "code": "cc3d",
        "mode": mode,
        "connectivity": connectivity,
        "prefix": prefix,
        "L": L,
        "seed": seed,
        "blocks": rows,
    },
    open(out, "w"),
)
print(
    f"{out}: {rows[-1][1]} cells, {rows[-1][2]} lumens at MCS {rows[-1][0]}, "
    f"{sum(r[4] for r in rows):.0f}s"
)
sim.finish()
