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

class Fence:
    def __init__(self, startNodes):
        self.nodes = startNodes


        self.springStiffness = 0.08
        self.tooLongMult = 5

        self.pressureStiffness = 0.007 #hookes law according to area, multiplier. volume difference * pressureStiffness * exposed segment length = force, perpendicular to segment
        self.tooBigMult = 15 #since a polygon too big is bad, if it is too big the force gets multiplied by this to make it more likely to shrink

        self.perimeterStiffness = 0.007  # outward perimeter forcce

        self.damping = 0.2

        #randomness controllers
        self.temperature = 0.0018

        self.hopThreshold = 0.001 #

        self.area = 0
        self.cumulativeCenter = Vec(0, 0)

        self.curStep = 0
        self.steps = 0

    def getSpringForces(self):
        for i in range(len(self.nodes)//2):
            nodeA = self.nodes[f"{i}a"]
            nodeB = self.nodes[f"{i}b"]
            springLen = nodeA.pos.diff(nodeB.pos).magnitude()
            #spring length is 1
            springForce = nodeA.pos.diff(nodeB.pos).multiply(self.springStiffness * (springLen - 1))
            if(springLen > 1):
                springForce = springForce.multiply(self.tooLongMult)
            #add from one side, subtract from other
            nodeA.force = nodeA.force.diff(springForce)
            nodeB.force = nodeB.force.add(springForce)


    #TS is AI
    def buildMesh(self):
        """Builds the planar mesh graph from the current node/segment/connection
        layout and walks its faces. Returns bounded interior faces plus the
        single unbounded outer face (the actual silhouette of the whole shape),
        plus the bookkeeping needed to spread a force back onto real nodes."""
        n = len(self.nodes) // 2

        index = {}
        for k, node in self.nodes.items():
            if node.connection is not None:
                index.setdefault(node.connection, []).append(k)

        segPoints = {}
        for i in range(n):
            keyA, keyB = f"{i}a", f"{i}b"
            nodeA, nodeB = self.nodes[keyA], self.nodes[keyB]
            segDir = nodeB.pos.diff(nodeA.pos)
            segLen = segDir.magnitude()
            pts = list(dict.fromkeys([keyA, keyB] + index.get(str(i), [])))

            def proj(k):
                if segLen == 0:
                    return 0
                v = self.nodes[k].pos.diff(nodeA.pos)
                return (v.x * segDir.x + v.y * segDir.y) / segLen

            pts.sort(key=proj)
            segPoints[i] = pts

        coincideThreshold = 1e-6
        canon, members, vertexPos, seenPos = {}, {}, {}, {}
        allKeys = {k for pts in segPoints.values() for k in pts}
        for k in allKeys:
            p = self.nodes[k].pos
            rk = (round(p.x / coincideThreshold), round(p.y / coincideThreshold))
            if rk in seenPos:
                cid = seenPos[rk]
            else:
                cid = k
                seenPos[rk] = cid
                vertexPos[cid] = p
                members[cid] = []
            canon[k] = cid
            members[cid].append(k)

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
            pts = [vertexPos[cid] for cid in face]
            m = len(pts)
            area2 = sum(pts[j].x * pts[(j+1) % m].y - pts[(j+1) % m].x * pts[j].y for j in range(m))
            scored.append((face, area2 / 2))

        # the outer/unbounded face is wound the opposite way from every real
        # sub-polygon, so it comes out with the most negative signed area
        outer = min(scored, key=lambda fa: fa[1]) if scored else None
        inner = [fa for fa in scored if fa is not outer and fa[1] > 1e-9]

        return {'inner': inner, 'outer': outer, 'vertexPos': vertexPos, 'members': members}

    def getPressureForces(self, mesh):
        vertexPos = mesh['vertexPos']
        members = mesh['members']
        faceInfo = []

        for face, area in mesh['inner']:
            m = len(face)
            diff = 1 - area
            mult = self.tooBigMult if diff < 0 else 1
            factor = self.pressureStiffness * diff * mult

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
                    self.nodes[realKey].force = self.nodes[realKey].force.add(half.multiply(1 / len(groupA)))
                for realKey in groupB:
                    self.nodes[realKey].force = self.nodes[realKey].force.add(half.multiply(1 / len(groupB)))

                edgeForces.append((cidA, cidB, factor * edgeLen))

            faceInfo.append({'nodes': face, 'area': area, 'factor': factor, 'edges': edgeForces})

        totalArea = sum(f['area'] for f in faceInfo)
        return {'faces': faceInfo, 'totalArea': totalArea}

    def getPerimeterForces(self, mesh):
        strength=self.perimeterStiffness
        """Applies a small constant outward push along the silhouette of the
        whole shape. Unlike pressure, this isn't chasing a target area — it's
        a flat anti-tension nudge so folded/skinny local optima get pried back
        open, while the length-1 spring constraint stops it from just
        ballooning outward forever."""
        if mesh['outer'] is None:
            return
        face, _ = mesh['outer']
        vertexPos, members = mesh['vertexPos'], mesh['members']
        m = len(face)

        for j in range(m):
            cidA, cidB = face[j], face[(j + 1) % m]
            pA, pB = vertexPos[cidA], vertexPos[cidB]
            edgeVec = pB.diff(pA)
            edgeLen = edgeVec.magnitude()
            if edgeLen == 0:
                continue

            # outer face winds opposite to inner faces, so flip the sign of
            # the same "outward normal" formula used in getPressureForces
            outwardNormal = Vec(-edgeVec.y, edgeVec.x).multiply(1 / edgeLen)
            edgeForce = outwardNormal.multiply(strength * edgeLen)
            half = edgeForce.multiply(0.5)

            for realKey in members[cidA]:
                self.nodes[realKey].force = self.nodes[realKey].force.add(half.multiply(1 / len(members[cidA])))
            for realKey in members[cidB]:
                self.nodes[realKey].force = self.nodes[realKey].force.add(half.multiply(1 / len(members[cidB])))



    def distributeConnForces(self):
        newNodes = copy.deepcopy(self.nodes)
        for k, node in self.nodes.items():
            if(node.connection != None):
                #always edit the copy to avoid ordering discrepancy
                keyA = f"{node.connection}a"
                keyB = f"{node.connection}b"
                connA = self.nodes[keyA]
                connB = self.nodes[keyB]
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
                if totalDist < 1e-9:
                    continue
                newNodes[keyA].force = newNodes[keyA].force.add(forcePerpendicular.multiply(nodeDistB/totalDist))
                newNodes[keyB].force = newNodes[keyB].force.add(forcePerpendicular.multiply(nodeDistA/totalDist))
                #add back a lerped force to the node to keep it in place
                newNodes[k].force = newNodes[k].force.add(lerpVec(newNodes[keyA].force, newNodes[keyB].force, nodeDistB/totalDist))
        self.nodes = newNodes

    def addTemperature(self):
        for node in self.nodes.values():
            node.force = node.force.add(Vec(np.random.uniform(-self.temperature, self.temperature), np.random.uniform(-self.temperature, self.temperature)))

    def updateVelPos(self):
        for node in self.nodes.values():
            node.vel = node.vel.add(node.force)
            node.pos = node.pos.add(node.vel)
            node.vel = node.vel.multiply(self.damping)
        #resolve connection discrepancies


    def resolveHopping(self, steps):
#do some hopping
        for k, node in self.nodes.items():
            hops = {}
            if(node.connection != None):
                futurePos = node.pos.add(node.vel)
                for i in range(len(self.nodes)//2):
                    #if(node.connection == str(i)):
                    #    continue
                    if(k[:-1] == str(i)):
                        continue
                    #get the new distances and see
                    nodeA = self.nodes[f"{i}a"]
                    nodeB = self.nodes[f"{i}b"]
                    
                    if(nodeA.pos.diff(futurePos).magnitude() > 1.5 or nodeB.pos.diff(futurePos).magnitude() > 1.5):
                        continue
                    segment = LineString([(nodeA.pos.x, nodeA.pos.y), (nodeB.pos.x, nodeB.pos.y)])
                    point = Point(futurePos.x, futurePos.y)
                    #projected = segment.interpolate(segment.project(point))
                    distance = segment.distance(point)
                    hops[str(i)] = distance
                if(not hops):
                    continue
                lowestKey = min(hops, key=hops.get)
                if(hops[lowestKey] < self.hopThreshold):
                    node.connection = lowestKey
                    #nodeA = self.nodes[f"{lowestKey}a"]
                    #nodeB = self.nodes[f"{lowestKey}b"]
                    #segment = LineString([(nodeA.pos.x, nodeA.pos.y), (nodeB.pos.x, nodeB.pos.y)])
                    #point = Point(futurePos.x, futurePos.y)
                    #projected = segment.interpolate(segment.project(point))
                    #node.pos = Vec(projected.x, projected.y)
        for _ in range(steps):
            for k, node in self.nodes.items():
                    if(node.connection != None):
                        keyA = f"{node.connection}a"
                        keyB = f"{node.connection}b"
                        connA = self.nodes[keyA]
                        connB = self.nodes[keyB]
                        segment = LineString([(connA.pos.x, connA.pos.y), (connB.pos.x, connB.pos.y)])
                        point = Point(node.pos.x, node.pos.y)
                        projected = segment.interpolate(segment.project(point))                
                        node.pos = Vec(projected.x, projected.y)
        


    def resetForces(self):
        for node in self.nodes.values():
            node.force = Vec(0, 0)

    def clampForces(self, maxForce=0.5):
        for node in self.nodes.values():
            mag = node.force.magnitude()
            if mag > maxForce:
                node.force = node.force.multiply(maxForce / mag)

    def updateParams(self, params):
        steps = params['lengthSteps']
        self.steps = steps
        if(self.curStep>steps):
            steps = self.curStep
            #cap values
        physicsParams = params['physics']
        for k, v in physicsParams.items():
            if(isinstance(v, list)):
                value = lerp(v[0], v[1], 1-self.curStep/steps)
            else:
                value = v
            try:
                setattr(self, k, value)
            except:
                print("Broken param key or something", k, v, value)

    def physicsStep(self):
        self.getSpringForces()

        mesh = self.buildMesh()
        pressureData = self.getPressureForces(mesh)
        self.area = pressureData['totalArea']
        self.getPerimeterForces(mesh)
        self.distributeConnForces()
        self.addTemperature()
        self.clampForces()
        self.updateVelPos()
        self.resolveHopping(4)
        self.resetForces()
        self.curStep += 1

    #mixed pygame-physics stuff
    def centerNodes(self):
        #center the nodes around the origin
        avgX = sum([node.pos.x for node in self.nodes.values()]) / len(self.nodes)
        avgY = sum([node.pos.y for node in self.nodes.values()]) / len(self.nodes)
        for node in self.nodes.values():
            node.pos.x -= avgX
            node.pos.y -= avgY
        self.cumulativeCenter.x += avgX
        self.cumulativeCenter.y += avgY

    def render(self, zoom, spacing = 0.5):
        self.centerNodes()
        screenX, screenY = screen.get_size()

        #render lines to show cumulative center
        centerX = self.cumulativeCenter.x * zoom + screenX // 2
        centerY = self.cumulativeCenter.y * zoom + screenY // 2
        lineSpacing = spacing * zoom
        screenXRounded = round(screenX / lineSpacing) * lineSpacing
        screenYRounded = round(screenY / lineSpacing) * lineSpacing
        
        for i in range(int(screenX // lineSpacing + 1)):
            pygame.draw.line(screen, "lightgray", ((i * lineSpacing+centerX)%screenXRounded, 0), ((i * lineSpacing+centerX)%screenXRounded, screenY))
        for i in range(int(screenY // lineSpacing + 1)):
            pygame.draw.line(screen, "lightgray", (0, (i * lineSpacing+centerY)%screenYRounded), (screenX, (i * lineSpacing+centerY)%screenYRounded)) 

        #render nodes, lines then circles, then text
        for i in range(len(self.nodes)//2):
            nodeA = self.nodes[f"{i}a"]
            nodeB = self.nodes[f"{i}b"]
            transformA = (nodeA.pos.x * zoom + screenX // 2, nodeA.pos.y * zoom + screenY // 2)
            transformB = (nodeB.pos.x * zoom + screenX // 2, nodeB.pos.y * zoom + screenY // 2)
            pygame.draw.line(screen, "black", transformA, transformB, width=1)

        for i in range(len(self.nodes)//2):
            nodeA = self.nodes[f"{i}a"]
            nodeB = self.nodes[f"{i}b"]
            transformA = (nodeA.pos.x * zoom + screenX // 2, nodeA.pos.y * zoom + screenY // 2)
            transformB = (nodeB.pos.x * zoom + screenX // 2, nodeB.pos.y * zoom + screenY // 2)
            pygame.draw.circle(screen, "red", transformA, radius=3)
            pygame.draw.circle(screen, "blue", transformB, radius=3)
        
        for i in range(len(self.nodes)//2):
            nodeA = self.nodes[f"{i}a"]
            nodeB = self.nodes[f"{i}b"]
            center = nodeA.pos.add(nodeB.pos).multiply(0.5)
            centerTransform = (center.x * zoom + screenX // 2, center.y * zoom + screenY // 2)
            distance = nodeA.pos.diff(nodeB.pos).magnitude()
            digits = 4
            distance = str(distance)[:digits]
            centerText = smallFont.render(distance, True, "black")
            screen.blit(centerText, centerTransform)
        

        #render area
        areaText = font.render(f"Area: {self.area:.6f}", True, "black")
        truefps = clock.get_fps()
        fps = round(truefps)
        tps = round(truefps * stepsPerFrame)
        fpsText = font.render(f"FPS: {fps:.2f}", True, "black")
        tpsText = font.render(f"TPS: {tps:.2f}", True, "black")
        screen.blit(fpsText, (10, 10))
        screen.blit(tpsText, (140, 10))
        screen.blit(areaText, (10, 50))

        curStepText = font.render(f"Step "+str(self.curStep)+" of "+str(self.steps) , True, "black")
        screen.blit(curStepText, (10, 30))

# sim stuff
import pygame
pygame.init()
font = pygame.font.SysFont(None, 24)
smallFont = pygame.font.SysFont(None, 14)

startNodes  = nodes = {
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

courseParams = {
    'lengthSteps': 3000,
    'physics': {
        'springStiffness': 0.08, 
        'tooLongMult': 5,
        'pressureStiffness': [0.004, 0.001],
        'tooBigMult': 15,
        'perimeterStiffness': [0.003, 0.0],
        'damping': [0.2, 0.0],
        'temperature': [0.004, 0]
    }
}

curFence = Fence(startNodes)

areaMax = 0
fenceMax = curFence

#resizeable
screen = pygame.display.set_mode((500, 500), pygame.RESIZABLE)
running = True
clock = pygame.time.Clock()

simRunning = False

stepsPerFrame = 10

def nodesToString(nodes):
    lines = ["{"]

    for k, node in nodes.items():
        pos = node.pos
        connection = repr(node.connection)

        lines.append(
            f"    '{k}': Node(Vec({pos.x:.4f}, {pos.y:.4f}), {connection}),"
        )

    lines.append("}")

    return "\n".join(lines)

def simStep():
    global curFence, areaMax, fenceMax

    curFence.physicsStep()
    curFence.updateParams(courseParams)
    if(curFence.area > areaMax and curFence.curStep > curFence.steps/20): #rule out noisy early ones
        areaMax = curFence.area
        fenceMax = copy.deepcopy(curFence)
        fenceMax.curStep = 0

        print(areaMax)
        print(nodesToString(fenceMax.nodes))

    if(curFence.curStep>curFence.steps or curFence.area < areaMax/4):
        curFence = copy.deepcopy(fenceMax) #reset

#simStep()
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_SPACE:
                simRunning = not simRunning

    if(simRunning):
        for _ in range(stepsPerFrame):
            simStep()
            


    screen.fill("white")

    curFence.render(130)

    maxText = font.render(f"Max Area: {areaMax:.6f}", True, "black")
    screen.blit(maxText, (10, 70))

    pygame.display.flip()
    clock.tick()

pygame.quit()
