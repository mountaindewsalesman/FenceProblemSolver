"""
Takes a physics-relaxed (approximate) fence-linkage export and refines it
to exact constraint satisfaction:
  - every fence segment has length exactly 1
  - every "sliding" node lies exactly on the line of the segment it's
    connected to
  - endpoints that are meant to be the same hinge point are represented
    by one shared variable, so they end up EXACTLY coincident (not just
    close)

Then it walks the resulting planar mesh to get the exact total enclosed
area, estimates how trustworthy that area is from the solver's leftover
residual, and draws the final linkage as black lines on white.
"""

import os
import numpy as np
from scipy.optimize import least_squares
import matplotlib.pyplot as plt
try:
    from tqdm import tqdm
    HAVE_TQDM = True
except ImportError:
    HAVE_TQDM = False

# save alongside this script, wherever it's actually run from --
# not a path from wherever it happened to be written originally
OUT_DIR = os.path.dirname(os.path.abspath(__file__)) or '.'

# ---- minimal data classes matching the sim's export format ----
class Vec:
    def __init__(self, x, y):
        self.x = x
        self.y = y

class Node:
    def __init__(self, pos, connection):
        self.pos = pos
        self.connection = connection

# ---- paste your exported node dict verbatim here ----
nodes = {
    '0a': Node(Vec(0.3555, 0.9201), None),
    '0b': Node(Vec(1.2390, 0.4428), '1'),
    '1a': Node(Vec(1.2390, 0.4428), '0'),
    '1b': Node(Vec(1.0841, -0.5462), '2'),
    '2a': Node(Vec(1.0841, -0.5462), '1'),
    '2b': Node(Vec(0.2078, -1.0404), '3'),
    '3a': Node(Vec(0.2078, -1.0404), '2'),
    '3b': Node(Vec(-0.7208, -0.6494), '4'),
    '4a': Node(Vec(-0.7208, -0.6494), '3'),
    '4b': Node(Vec(-1.3539, 0.1263), '5'),
    '5a': Node(Vec(-1.3539, 0.1263), '4'),
    '5b': Node(Vec(-0.6348, 0.8190), '6'),
    '6a': Node(Vec(-0.6360, 0.8179), '5'),
    '6b': Node(Vec(0.3609, 0.9172), '0'),
    '7a': Node(Vec(-0.8636, -0.4745), '4'),
    '7b': Node(Vec(0.0557, -0.0665), '9'),
    '8a': Node(Vec(0.0664, -0.0745), '9'),
    '8b': Node(Vec(0.6363, 0.7684), '0'),
    '9a': Node(Vec(0.0557, -0.0665), '7'),
    '9b': Node(Vec(0.8587, -0.6733), '2'),
    '10a': Node(Vec(-0.3363, -0.2404), '7'),
    '10b': Node(Vec(-0.8322, 0.6288), '5'),
}
n_segments = len(nodes) // 2
keys = list(nodes.keys())
positions = {k: np.array([nodes[k].pos.x, nodes[k].pos.y]) for k in keys}

# ---------------------------------------------------------------
# 1. Cluster endpoints into canonical hinge vertices, using the
#    `connection` data itself to decide what's allowed to merge --
#    NOT a blind whole-mesh proximity search. A merge only happens
#    when the connection graph says two endpoints are relationship-
#    linked, and distance is then used only to *scope* that check to
#    the specific segment endpoint(s) implicated:
#
#      (a) mutual hinge: k connects to segment c, and one of c's own
#          endpoints connects back to k's own segment -- exactly the
#          "mutual hinge" the builder tool creates on snap.
#      (b) one-directional coincidence: k connects to segment c (a
#          slide-anywhere-on-the-line constraint) but its position
#          also happens to sit exactly on one specific endpoint of c
#          -- checked only against c's two endpoints, never against
#          unrelated nodes elsewhere in the mesh.
#
# This means a slider that's genuinely meant to float freely along
# its connection line, but happens to be near some UNRELATED node in
# space, will never be wrongly snapped to it -- and a slider that
# really is pinned at its connection segment's endpoint still gets
# merged (removing that one DOF correctly) instead of being left as
# a barely-separated near-duplicate.
# ---------------------------------------------------------------
MERGE_TOL = 0.05
segOf = lambda k: k[:-1]  # "9a" -> "9"

parent = {k: k for k in keys}
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x
def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[ra] = rb

for k in keys:
    c = nodes[k].connection
    if c is None:
        continue
    for other in (f"{c}a", f"{c}b"):
        # (a) mutual hinge
        if nodes[other].connection == segOf(k):
            union(k, other)
        # (b) one-directional coincidence, scoped to this specific endpoint
        elif np.linalg.norm(positions[k] - positions[other]) < MERGE_TOL:
            union(k, other)

groups = {}
for k in keys:
    r = find(k)
    groups.setdefault(r, []).append(k)
clusters = list(groups.values())

canon = {}
for cid, members in enumerate(clusters):
    for k in members:
        canon[k] = cid

n_vertices = len(clusters)
print(f"{len(keys)} endpoints merged into {n_vertices} canonical vertices "
      f"({len(keys) - n_vertices} hinge merges)")
for members in clusters:
    if len(members) > 1:
        print(f"  merged: {members}")

x0 = np.zeros(2 * n_vertices)
for cid, members in enumerate(clusters):
    avg = np.mean([positions[k] for k in members], axis=0)
    x0[2*cid:2*cid+2] = avg

def vertexPos(x, cid):
    return x[2*cid:2*cid+2]

# ---------------------------------------------------------------
# 2. Stage A -- anchor solve. Projects the approximate input onto the
#    nearest exact configuration (least_squares with a tiny pull toward
#    x0 to pick a unique point out of the null space; see the SVD check
#    below). This isn't the final answer -- it exists to (a) confirm the
#    input is even realizable at all, and (b) fix a well-formed planar
#    mesh topology (which faces exist) that stage B will hold fixed while
#    it moves vertices around within that topology to maximize area.
# ---------------------------------------------------------------
progress = tqdm(desc="Anchor solve", unit="eval") if HAVE_TQDM else None
REG_WEIGHT = 1e-5

def hardResidualList(x):
    res = []
    for i in range(n_segments):
        a = vertexPos(x, canon[f"{i}a"])
        b = vertexPos(x, canon[f"{i}b"])
        res.append(np.linalg.norm(a - b) - 1.0)
    for k in keys:
        conn = nodes[k].connection
        if conn is None:
            continue
        connA, connB = canon[f"{conn}a"], canon[f"{conn}b"]
        if canon[k] in (connA, connB):
            # trivially satisfied for all x (this endpoint is already
            # merged onto one of its own connection segment's endpoints)
            # -- skip it so SLSQP doesn't see a redundant equation
            continue
        a = vertexPos(x, connA)
        b = vertexPos(x, connB)
        p = vertexPos(x, canon[k])
        ab = b - a
        abLen = np.linalg.norm(ab)
        if abLen > 1e-9:
            cross = ab[0]*(p[1]-a[1]) - ab[1]*(p[0]-a[0])
            res.append(cross / abLen)
    return res

def anchoredResiduals(x, anchor):
    if progress is not None:
        progress.update(1)
    return hardResidualList(x) + list(REG_WEIGHT * (x - anchor))

anchorSol = least_squares(lambda x: anchoredResiduals(x, x0), x0,
                           method='lm', xtol=1e-14, ftol=1e-14, gtol=1e-14)
if progress is not None:
    progress.close()

nHard = len(hardResidualList(x0))
hardJac = anchorSol.jac[:nHard, :]
# matrix_rank (not raw SVD-on-truncated-columns) is the correct way to get
# null space dimension when there are fewer equations than unknowns --
# a 25x40 Jacobian's SVD only ever returns 25 singular values, which can't
# see the >=15 null directions guaranteed just by shape alone
rank = np.linalg.matrix_rank(hardJac, tol=1e-8)
nullDim = 2 * n_vertices - rank
print(f"Constraint Jacobian: {nHard} independent-ish equations, rank {rank}, "
      f"null space {nullDim} of {2*n_vertices} unknowns "
      f"(3 are harmless global translation/rotation; the rest are real "
      f"internal slack -- this is why 'the' exact solution isn't unique, "
      f"and why we maximize area over it below instead of just projecting "
      f"to the nearest point)")

anchorMaxRes = np.max(np.abs(anchorSol.fun[:nHard]))
print(f"Anchor solve max residual: {anchorMaxRes:.3e} (confirms the input is realizable)")

solvedPos = {cid: vertexPos(anchorSol.x, cid) for cid in range(n_vertices)}

# ---------------------------------------------------------------
# 3. Build the planar mesh from the anchor solution and FREEZE the
#    face topology (which canonical vertices bound which cell). Stage B
#    moves vertex positions but never re-walks the mesh, so the
#    optimizer can't "cheat" by sneaking into a different topology.
# ---------------------------------------------------------------
def buildMeshFrom(posDict):
    index = {}
    for k in keys:
        conn = nodes[k].connection
        if conn is not None:
            index.setdefault(conn, []).append(k)

    segPoints = {}
    for i in range(n_segments):
        keyA, keyB = f"{i}a", f"{i}b"
        a = posDict[canon[keyA]]
        b = posDict[canon[keyB]]
        segDir = b - a
        segLen = np.linalg.norm(segDir)
        pts = list(dict.fromkeys([keyA, keyB] + index.get(str(i), [])))

        def proj(k, a=a, segDir=segDir, segLen=segLen):
            if segLen < 1e-12:
                return 0
            v = posDict[canon[k]] - a
            return np.dot(v, segDir) / segLen

        pts.sort(key=proj)
        segPoints[i] = pts

    adj = {}
    for i in range(n_segments):
        cids = [canon[k] for k in segPoints[i]]
        for u, v in zip(cids, cids[1:]):
            if u == v:
                continue
            adj.setdefault(u, []).append(v)
            adj.setdefault(v, []).append(u)

    def angle(cid, other):
        d = posDict[other] - posDict[cid]
        return np.arctan2(d[1], d[0])

    for cid in adj:
        adj[cid].sort(key=lambda m: angle(cid, m))

    visited, faces = set(), []
    for cid in adj:
        for nxt in adj[cid]:
            if (cid, nxt) in visited:
                continue
            face = [cid]
            prev, curr = cid, nxt
            steps = 0
            while True:
                visited.add((prev, curr))
                face.append(curr)
                lst = adj[curr]
                idx = lst.index(prev)
                nxt2 = lst[(idx - 1) % len(lst)]
                prev, curr = curr, nxt2
                steps += 1
                if (prev, curr) == (cid, nxt) or steps > 2 * len(adj):
                    break
            faces.append(face[:-1])

    scored = []
    for face in faces:
        pts = [posDict[cid] for cid in face]
        m = len(pts)
        area2 = sum(pts[j][0]*pts[(j+1) % m][1] - pts[(j+1) % m][0]*pts[j][1] for j in range(m))
        scored.append((face, area2 / 2))

    outer = min(scored, key=lambda fa: fa[1]) if scored else None
    inner = [fa for fa in scored if fa is not outer and fa[1] > 1e-9]
    return inner, outer

anchorInnerFaces, _ = buildMeshFrom(solvedPos)
FROZEN_FACES = [face for face, _ in anchorInnerFaces]
print(f"Frozen mesh topology: {len(FROZEN_FACES)} interior cells "
      f"(this shape is held fixed for the area-maximization stage below)")

def faceArea(x, face):
    pts = [vertexPos(x, cid) for cid in face]
    m = len(pts)
    area2 = sum(pts[j][0]*pts[(j+1) % m][1] - pts[(j+1) % m][0]*pts[j][1] for j in range(m))
    return area2 / 2

def totalAreaOf(x):
    return sum(faceArea(x, face) for face in FROZEN_FACES)

# ---------------------------------------------------------------
# 4. Stage B -- actually maximize total enclosed area, subject to the
#    real hard constraints, PLUS the problem's actual area cap (no
#    single cell may exceed 1). This is the part that answers "which
#    exact configuration do I want" instead of "the nearest one to my
#    input" -- it directly searches the constraint manifold for the
#    highest-area point on it (within this frozen topology).
# ---------------------------------------------------------------
from scipy.optimize import minimize, NonlinearConstraint

def eqConstraintFun(x):
    return np.array(hardResidualList(x))

# collect the same non-trivial sliders used in hardResidualList, but keep
# their connection endpoints around too so we can bound them properly
sliderList = []
for k in keys:
    conn = nodes[k].connection
    if conn is None:
        continue
    connA, connB = canon[f"{conn}a"], canon[f"{conn}b"]
    if canon[k] in (connA, connB):
        continue
    sliderList.append((canon[k], connA, connB))

def sliderBoundsFun(x):
    # t is this slider's position along its connection segment, as a
    # fraction of the segment: t=0 at one endpoint, t=1 at the other.
    # SLSQP's area-maximization has every incentive to push a slider PAST
    # its segment's real endpoint while staying perfectly collinear
    # (which the eq constraint alone can't catch, since collinearity only
    # checks the infinite line, not the physical extent) -- so t must be
    # explicitly boxed into [0, 1], both bounds, for every slider.
    vals = []
    for cidK, cidA, cidB in sliderList:
        a, b, p = vertexPos(x, cidA), vertexPos(x, cidB), vertexPos(x, cidK)
        ab = b - a
        abLenSq = np.dot(ab, ab)
        if abLenSq > 1e-12:
            t = np.dot(p - a, ab) / abLenSq
            vals.append(t)          # t >= 0
            vals.append(1.0 - t)    # t <= 1
    return np.array(vals)

def ineqConstraintFun(x):
    # SLSQP wants g(x) >= 0, so "area <= 1" becomes "1 - area >= 0"
    areaCaps = [1.0 - faceArea(x, face) for face in FROZEN_FACES]
    return np.concatenate([areaCaps, sliderBoundsFun(x)])

optResult = minimize(
    fun=lambda x: -totalAreaOf(x),
    x0=anchorSol.x,
    method='SLSQP',
    constraints=[
        {'type': 'eq', 'fun': eqConstraintFun},
        {'type': 'ineq', 'fun': ineqConstraintFun},
    ],
    options={'maxiter': 500, 'ftol': 1e-12},
)
print(f"Area-maximization: {'converged' if optResult.success else 'DID NOT CONVERGE -- ' + optResult.message}")

# ---------------------------------------------------------------
# 5. Polish -- SLSQP alone typically leaves eq-constraint residuals at
#    ~1e-8, looser than the anchor solve's ~1e-11. Run one more small
#    anchored least_squares pass, tethered to the SLSQP result this
#    time, to tighten constraint satisfaction back down without giving
#    up the area gain.
# ---------------------------------------------------------------
progress = tqdm(desc="Polishing", unit="eval") if HAVE_TQDM else None
polishSol = least_squares(lambda x: anchoredResiduals(x, optResult.x), optResult.x,
                           method='lm', xtol=1e-14, ftol=1e-14, gtol=1e-14)
if progress is not None:
    progress.close()

maxRes = np.max(np.abs(hardResidualList(polishSol.x)))
solvedPos = {cid: vertexPos(polishSol.x, cid) for cid in range(n_vertices)}
worstLen = max(abs(np.linalg.norm(solvedPos[canon[f"{i}a"]] - solvedPos[canon[f"{i}b"]]) - 1.0)
               for i in range(n_segments))
print(f"After polish: max constraint residual = {maxRes:.3e}, "
      f"worst segment-length deviation = {worstLen:.3e}")

cellAreas = [faceArea(polishSol.x, face) for face in FROZEN_FACES]
worstCell = max(cellAreas)
if worstCell > 1.0 + 1e-6:
    print(f"WARNING: a cell exceeds the area-1 cap after polishing "
          f"({worstCell:.6f}) -- the polish step's tiny tether pulled it "
          f"slightly over. Lower REG_WEIGHT, or re-check by re-running "
          f"the ineq check on optResult.x directly instead of the polish.")

sliderTVals = sliderBoundsFun(polishSol.x)
tOutOfBounds = [v for v in sliderTVals if v < -1e-6]
if tOutOfBounds:
    print(f"WARNING: {len(tOutOfBounds)} slider bound(s) violated after "
          f"polishing (worst: {min(tOutOfBounds):.2e} past the segment's "
          f"actual endpoint) -- a slider drifted off its physical segment "
          f"during the anchor-pull polish step. Consider lowering "
          f"REG_WEIGHT or verifying against optResult.x directly.")
else:
    print("All sliders confirmed within their segments' actual extent "
          "(t in [0, 1]) after polishing.")

print("\nSlider positions along their connection segment (t=0 and t=1 "
      "are that segment's own two endpoints):")
for cidK, cidA, cidB in sliderList:
    key = next(k for k in keys if canon[k] == cidK
               and nodes[k].connection is not None
               and canon[f"{nodes[k].connection}a"] in (cidA, cidB))
    a, b, p = vertexPos(polishSol.x, cidA), vertexPos(polishSol.x, cidB), vertexPos(polishSol.x, cidK)
    ab = b - a
    t = np.dot(p - a, ab) / np.dot(ab, ab)
    print(f"  {key} (connection '{nodes[key].connection}'): t = {t:.6f}")

totalArea = sum(cellAreas)
print(f"\nExact total enclosed area: {totalArea:.6f}")
print(f"  ({len(FROZEN_FACES)} interior cells; per-cell areas: "
      + ", ".join(f'{a:.4f}' for a in cellAreas) + ")")

# ---------------------------------------------------------------
# Print the exact edge list: one (a, b) coordinate pair per fence
# segment, using the final (constraint-exact) canonical vertex
# positions -- so a merged hinge shows up as the literal same
# coordinates on every segment that touches it, not near-duplicates.
# ---------------------------------------------------------------
edges = []
for i in range(n_segments):
    a = solvedPos[canon[f"{i}a"]]
    b = solvedPos[canon[f"{i}b"]]
    edges.append(((round(float(a[0]), 6), round(float(a[1]), 6)),
                  (round(float(b[0]), 6), round(float(b[1]), 6))))

print("\nEdges:")
print(edges)

# ---------------------------------------------------------------
# 6. Area uncertainty from leftover constraint residual.
#
# This is a deterministic geometric solve, not measured data, so this
# is NOT a physical measurement error bar. It answers: "if the
# constraints were only satisfied to within the solver's leftover
# residual (maxRes), how much could the area still move?" It's really
# a convergence sanity check -- a properly converged solve gives an
# error near floating-point noise (~1e-10 or smaller), several orders
# of magnitude tighter than the springs alone ever could.
# ---------------------------------------------------------------
rng = np.random.default_rng(0)
N_TRIALS = 500
perturbedAreas = []
for _ in range(N_TRIALS):
    noise = rng.normal(scale=max(maxRes, 1e-14), size=polishSol.x.shape)
    xPerturbed = polishSol.x + noise
    perturbedAreas.append(totalAreaOf(xPerturbed))

areaErr = np.std(perturbedAreas)
print(f"Area = {totalArea:.6f} +/- {areaErr:.2e} "
      f"(sensitivity at the solver's residual level, not a physical uncertainty)")

# ---------------------------------------------------------------
# 7. Draw the exact solved linkage: black lines on white.
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 6))
for i in range(n_segments):
    a = solvedPos[canon[f"{i}a"]]
    b = solvedPos[canon[f"{i}b"]]
    ax.plot([a[0], b[0]], [a[1], b[1]], color='black', linewidth=1.5, solid_capstyle='round')

ax.set_aspect('equal')
ax.axis('off')
fig.patch.set_facecolor('white')
ax.set_facecolor('white')
plt.tight_layout()
pngPath = os.path.join(OUT_DIR, 'fence_exact.png')
svgPath = os.path.join(OUT_DIR, 'fence_exact.svg')
plt.savefig(pngPath, dpi=300, facecolor='white')
plt.savefig(svgPath, facecolor='white')
print(f"\nSaved {pngPath} and {svgPath}")