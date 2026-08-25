#physics stuff
import numpy as np, copy
from shapely.geometry import Point, LineString

np.random.seed(0) #for reproducibility

class Vec:
    def __init__(self, x, y):
        self.x = x
        self.y = y
    def magnitude(self):
        return np.sqrt(self.x**2 + self.y**2)
    def add(self, V):
        return Vec(self.x + V.x, self.y + V.y)
    def diff(self, V):
            return Vec(self.x - V.x, self.y - V.y)
    def multiply(self, s):
        return Vec(self.x * s, self.y * s)
    def rotate(self, t):
        matrix = np.array([[np.cos(t), -np.sin(t)],[np.sin(t), np.cos(t)]])
        vec = np.array([[self.x],[self.y]])
        new_vec = np.dot(matrix, vec)
        return Vec(new_vec[0][0], new_vec[1][0])
    def getAngle(self):
        return np.arctan2(self.y, self.x)

a = Vec(1, 0)

class Node:
    def __init__(self, pos, connection):
        self.pos = pos
        self.vel = Vec(0, 0)
        self.force = Vec(0, 0)
        self.connection = connection
def lerp(a, b, t):
    return a*t+b*(1-t)
def lerpVec(a, b, t):
    return Vec(lerp(a.x, b.x, t), lerp(a.y, b.y, t))

nodes = {
    '0a': Node(Vec(-0.4905, 0.4222), None), '0b': Node(Vec(0.5798, 0.4371), '1'),
    '1a': Node(Vec(0.5798, 0.4371), '0'), '1b': Node(Vec(1.4122, -0.4548), '2'),
    '2a': Node(Vec(1.4122, -0.4548), '1'), '2b': Node(Vec(0.6690, -1.4507), '3'),
    '3a': Node(Vec(0.6690, -1.4507), '2'), '3b': Node(Vec(-0.5648, -1.3318), '4'),
    '4a': Node(Vec(-0.5648, -1.3318), '3'), '4b': Node(Vec(-1.8431, -0.6778), '5'),
    '5a': Node(Vec(-1.8431, -0.6778), '4'), '5b': Node(Vec(-1.5607, 0.4371), '6'),
    '6a': Node(Vec(-1.5607, 0.4371), '5'), '6b': Node(Vec(-0.3718, 0.4239), '0'),
    '7a': Node(Vec(-0.9215, -1.1493), '4'), '7b': Node(Vec(-0.0641, -0.3422), '8'),
    '8a': Node(Vec(-0.0641, -0.3422), '7'), '8b': Node(Vec(0.2718, 0.4328), '0'),
    '9a': Node(Vec(-0.0641, -0.3422), '7'), '9b': Node(Vec(1.0257, -0.9727), '2'),
    '10a': Node(Vec(-0.3123, -0.5758), '7'), '10b': Node(Vec(-1.6772, -0.0229), '5'),
}
springStiffness = 0.2
tooLongMult = 5

pressureStiffness = 0.05 #hookes law according to area, multiplier. volume difference * pressureStiffness * exposed segment length = force, perpendicular to segment
tooBigMult = 2 #since a polygon too big is bad, if it is too big the force gets multiplied by this to make it more likely to shrink

damping = 0.6

#randomness controllers
temperature = 0.00


def getSpringForces():
    for i in range(len(nodes)//2):
        nodeA = nodes[f"{i}a"]
        nodeB = nodes[f"{i}b"]
        springLen = nodeA.pos.diff(nodeB.pos).magnitude()
        #spring length is 1
        springForce = nodeA.pos.diff(nodeB.pos).multiply(springStiffness * (springLen - 1))
        if(springLen > 1):
            springForce = springForce.multiply(tooLongMult)
        #add from one side, subtract from other
        nodeA.force = nodeA.force.diff(springForce)
        nodeB.force = nodeB.force.add(springForce)


#TS is AI
def getPressureForces():
    n = len(nodes) // 2

    # 1. connection index: host segment id -> list of node keys attached to it
    index = {}
    for k, node in nodes.items():
        if node.connection is not None:
            index.setdefault(node.connection, []).append(k)

    # 2. for every segment, get the ordered sequence of points lying along it
    #    (its own two endpoints, plus any sliders attached to it, sorted by
    #    projected distance along the segment)
    segPoints = {}
    for i in range(n):
        keyA, keyB = f"{i}a", f"{i}b"
        nodeA, nodeB = nodes[keyA], nodes[keyB]
        segDir = nodeB.pos.diff(nodeA.pos)
        segLen = segDir.magnitude()
        pts = list(dict.fromkeys([keyA, keyB] + index.get(str(i), [])))

        def proj(k):
            if segLen == 0:
                return 0
            v = nodes[k].pos.diff(nodeA.pos)
            return (v.x * segDir.x + v.y * segDir.y) / segLen

        pts.sort(key=proj)
        segPoints[i] = pts

    # 2.5. group coincident points (hinges) into canonical vertex ids,
    #      WITHOUT touching the real nodes -- purely for this function's graph
    coincideThreshold = 1e-6
    canon = {}       # original key -> canonical id
    members = {}      # canonical id -> list of original keys at that point
    vertexPos = {}     # canonical id -> position to use for angle/area math
    seenPos = {}      # rounded (x, y) -> canonical id

    allKeys = {k for pts in segPoints.values() for k in pts}
    for k in allKeys:
        p = nodes[k].pos
        rk = (round(p.x / coincideThreshold), round(p.y / coincideThreshold))
        if rk in seenPos:
            cid = seenPos[rk]
        else:
            cid = k  # first one seen becomes the representative id
            seenPos[rk] = cid
            vertexPos[cid] = p
            members[cid] = []
        canon[k] = cid
        members[cid].append(k)

    # 3. build mesh graph using canonical ids -- zero-length hinge edges vanish
    adj = {}
    for i in range(n):
        pts = [canon[k] for k in segPoints[i]]
        for a, b in zip(pts, pts[1:]):
            if a == b:
                continue
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)

    for cid in adj:
        p = vertexPos[cid]
        adj[cid].sort(key=lambda m: vertexPos[m].diff(p).getAngle())

    # 4. face walk, O(n) total since each directed edge is used once
    visited = set()
    faces = []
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
                nxt2 = lst[(idx - 1) % len(lst)]  # next clockwise from where we came
                prev, curr = curr, nxt2
                steps += 1
                if (prev, curr) == (cid, nxt) or steps > 2 * len(adj):
                    break
            faces.append(face[:-1])

    # 5. apply pressure, splitting each edge's force across ALL real nodes
    #    that share each canonical vertex, not just one representative
    faceInfo = []
    for face in faces:
        pts = [vertexPos[cid] for cid in face]
        m = len(pts)
        area2 = sum(pts[j].x * pts[(j + 1) % m].y - pts[(j + 1) % m].x * pts[j].y for j in range(m))
        area = area2 / 2
        if area <= 1e-9:
            continue  # skip the outer/unbounded face and degenerate slivers

        diff = 1 - area
        mult = tooBigMult if diff < 0 else 1
        factor = pressureStiffness * diff * mult

        edgeForces = []
        for j in range(m):
            cidA, cidB = face[j], face[(j + 1) % m]
            pA, pB = vertexPos[cidA], vertexPos[cidB]
            edgeVec = pB.diff(pA)
            edgeLen = edgeVec.magnitude()
            if edgeLen == 0:
                continue

            outwardNormal = Vec(edgeVec.y, -edgeVec.x).multiply(1 / edgeLen)
            edgeForce = outwardNormal.multiply(factor * edgeLen)
            half = edgeForce.multiply(0.5)

            groupA, groupB = members[cidA], members[cidB]
            for realKey in groupA:
                nodes[realKey].force = nodes[realKey].force.add(half.multiply(1 / len(groupA)))
            for realKey in groupB:
                nodes[realKey].force = nodes[realKey].force.add(half.multiply(1 / len(groupB)))

            edgeForces.append((cidA, cidB, factor * edgeLen))

        faceInfo.append({'nodes': face, 'area': area, 'factor': factor, 'edges': edgeForces})

    totalArea = sum(f['area'] for f in faceInfo)

    return {'faces': faceInfo, 'totalArea': totalArea}


def distributeConnForces():
    global nodes
    newNodes = copy.deepcopy(nodes)
    for k, node in nodes.items():
        if(node.connection != None):
            #always edit the copy to avoid ordering discrepancy
            keyA = f"{node.connection}a"
            keyB = f"{node.connection}b"
            connA = nodes[keyA]
            connB = nodes[keyB]
            connT = connA.pos.diff(connB.pos).getAngle()
            #get force parallel and perpendicular to the connection
            forceParallel = Vec(node.force.rotate(-connT).x, 0).rotate(connT)
            forcePerpendicular = Vec(0, node.force.rotate(-connT).y).rotate(connT)
            #parallel force retained by the connection, perpendicular force is distributed to the connection
            newNodes[k].force = forceParallel
            #lerping distributing part
            nodeDistA = node.pos.diff(connA.pos).magnitude()
            nodeDistB = node.pos.diff(connB.pos).magnitude()
            totalDist = nodeDistA + nodeDistB
            newNodes[keyA].force = newNodes[keyA].force.add(forcePerpendicular.multiply(nodeDistB/totalDist))
            newNodes[keyB].force = newNodes[keyB].force.add(forcePerpendicular.multiply(nodeDistA/totalDist))
            #add back a lerped force to the node to keep it in place
            newNodes[k].force = newNodes[k].force.add(lerpVec(newNodes[keyA].force, newNodes[keyB].force, nodeDistB/totalDist))
    nodes = newNodes

def addTemperature():
    for node in nodes.values():
        node.force = node.force.add(Vec(np.random.uniform(-temperature, temperature), np.random.uniform(-temperature, temperature)))

def updateVelPos():
    for node in nodes.values():
        node.vel = node.vel.add(node.force)
        node.vel = node.vel.multiply(damping)
        node.pos = node.pos.add(node.vel)
    #resolve connection discrepancies


def resolveHopping():
    for k, node in nodes.items():
            if(node.connection != None):
                keyA = f"{node.connection}a"
                keyB = f"{node.connection}b"
                connA = nodes[keyA]
                connB = nodes[keyB]
                segment = LineString([(connA.pos.x, connA.pos.y), (connB.pos.x, connB.pos.y)])
                point = Point(node.pos.x, node.pos.y)
                projected = segment.interpolate(segment.project(point))
                node.pos = Vec(projected.x, projected.y)

def resetForces():
    for node in nodes.values():
        node.force = Vec(0, 0)

cumulativeCenter = Vec(0, 0)

area = 0
def physicsStep():
    getSpringForces()
    
    pressureData = getPressureForces()
    global area
    area = pressureData['totalArea']

    distributeConnForces()
    addTemperature()
    updateVelPos()
    resolveHopping()
    resetForces()

#mixed pygame-physics stuff
def centerNodes():
    #center the nodes around the origin
    avgX = sum([node.pos.x for node in nodes.values()]) / len(nodes)
    avgY = sum([node.pos.y for node in nodes.values()]) / len(nodes)
    for node in nodes.values():
        node.pos.x -= avgX
        node.pos.y -= avgY
    cumulativeCenter.x += avgX
    cumulativeCenter.y += avgY

# pygame rendering stuff
import pygame
pygame.init()
#resizeable
screen = pygame.display.set_mode((500, 500), pygame.RESIZABLE)
running = True
clock = pygame.time.Clock()

def render(zoom, spacing = 0.5):
    centerNodes()
    screenX, screenY = screen.get_size()

    #render lines to show cumulative center
    centerX = cumulativeCenter.x * zoom + screenX // 2
    centerY = cumulativeCenter.y * zoom + screenY // 2
    lineSpacing = spacing * zoom
    screenXRounded = round(screenX / lineSpacing) * lineSpacing
    screenYRounded = round(screenY / lineSpacing) * lineSpacing
    
    for i in range(int(screenX // lineSpacing + 1)):
        pygame.draw.line(screen, "lightgray", ((i * lineSpacing+centerX)%screenXRounded, 0), ((i * lineSpacing+centerX)%screenXRounded, screenY))
    for i in range(int(screenY // lineSpacing + 1)):
        pygame.draw.line(screen, "lightgray", (0, (i * lineSpacing+centerY)%screenYRounded), (screenX, (i * lineSpacing+centerY)%screenYRounded)) 

    #render nodes, lines then circles
    for i in range(len(nodes)//2):
        nodeA = nodes[f"{i}a"]
        nodeB = nodes[f"{i}b"]
        transformA = (nodeA.pos.x * zoom + screenX // 2, nodeA.pos.y * zoom + screenY // 2)
        transformB = (nodeB.pos.x * zoom + screenX // 2, nodeB.pos.y * zoom + screenY // 2)
        pygame.draw.line(screen, "black", transformA, transformB, width=2)

    for i in range(len(nodes)//2):
        nodeA = nodes[f"{i}a"]
        nodeB = nodes[f"{i}b"]
        transformA = (nodeA.pos.x * zoom + screenX // 2, nodeA.pos.y * zoom + screenY // 2)
        transformB = (nodeB.pos.x * zoom + screenX // 2, nodeB.pos.y * zoom + screenY // 2)
        pygame.draw.circle(screen, "red", transformA, radius=4)
        pygame.draw.circle(screen, "blue", transformB, radius=4)

    #render area
    font = pygame.font.SysFont(None, 24)
    areaText = font.render(f"Area: {area:.4f}", True, "black")
    truefps = clock.get_fps()
    fps = round(truefps)
    tps = round(truefps * stepsPerFrame)
    fpsText = font.render(f"FPS: {fps:.2f}", True, "black")
    tpsText = font.render(f"TPS: {tps:.2f}", True, "black")
    screen.blit(fpsText, (10, 10))
    screen.blit(tpsText, (140, 10))a
    screen.blit(areaText, (10, 40))


simRunning = False

stepsPerFrame = 6

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_SPACE:
                simRunning = not simRunning
            if event.key == pygame.K_RIGHT:
                if(not simRunning):
                    physicsStep()

    if(simRunning):
        for _ in range(stepsPerFrame):
            physicsStep()


    screen.fill("white")
    render(80)
    pygame.display.flip()
    clock.tick(1000000)

pygame.quit()
