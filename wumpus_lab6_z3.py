from collections import deque
from collections.abc import Mapping
import z3


class Agent:
    DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))

    def __init__(self, size=4, direction=0):
        self.size = size
        self.start = self.pos = (1, 1)
        self.direction = direction
        self.has_gold = False
        self.has_arrow = True
        self.wumpus_alive = True
        self.visited = set()
        self.pending = None
        self.cells = {(x, y) for x in range(1, size+1)
                      for y in range(1, size+1)}
        self.W = {c: z3.Bool(f'w_{c[0]}_{c[1]}') for c in self.cells}
        self.P = {c: z3.Bool(f'p_{c[0]}_{c[1]}') for c in self.cells}
        self.S = {c: z3.Bool(f's_{c[0]}_{c[1]}') for c in self.cells}
        self.B = {c: z3.Bool(f'b_{c[0]}_{c[1]}') for c in self.cells}
        self.solver = z3.Solver()
        self.solver.add(z3.AtMost(*self.W.values(), 1))
        self.solver.add(z3.Not(self.W[self.start]), z3.Not(self.P[self.start]))
        for c in self.cells:
            ns = self.neighbors(c)
            self.solver.add(self.S[c] == z3.Or(*[self.W[n] for n in ns]))
            self.solver.add(self.B[c] == z3.Or(*[self.P[n] for n in ns]))

    def neighbors(self, c):
        x, y = c
        return [(x+dx, y+dy) for dx, dy in self.DIRECTIONS
                if (x+dx, y+dy) in self.cells]

    def entails(self, proposition):
        # observe() already checks that the knowledge base is consistent after every percept
        self.solver.push()
        try:
            self.solver.add(z3.Not(proposition))
            return self.solver.check() == z3.unsat
        finally:
            self.solver.pop()

    def is_safe(self, c):
        if c not in self.cells:
            return False
        if c in self.visited:   # the agent has been there, so it has no pit and no living Wumpus
            return True
        safe = z3.Not(self.P[c])
        if self.wumpus_alive:
            safe = z3.And(safe, z3.Not(self.W[c]))
        return self.entails(safe)

    def observe(self, stench, breeze):
        c = self.pos
        self.visited.add(c)
        self.solver.add(self.B[c] == breeze, z3.Not(self.P[c]))
        if self.wumpus_alive:
            self.solver.add(self.S[c] == stench, z3.Not(self.W[c]))
        if self.solver.check() != z3.sat:
            raise RuntimeError('Percepts contradict the assumed world rules')

    def path_to(self, goals, allowed):
        queue = deque([(self.pos, [])])
        seen = {self.pos}
        while queue:
            c, path = queue.popleft()
            if c in goals:
                return path
            for n in self.neighbors(c):
                if n in allowed and n not in seen:
                    seen.add(n)
                    queue.append((n, path + [n]))
        return None

    def face(self, target_direction):
        delta = (target_direction - self.direction) % 4
        return 'turn_r' if delta == 3 else 'turn_l' if delta else 'fwd'

    def move_to(self, c):
        dx, dy = c[0]-self.pos[0], c[1]-self.pos[1]
        return self.face(self.DIRECTIONS.index((dx, dy)))

    def ray(self, c, direction):
        dx, dy = self.DIRECTIONS[direction]
        x, y = c
        result = []
        while (x+dx, y+dy) in self.cells:
            x, y = x+dx, y+dy
            result.append((x, y))
        return result

    def act(self, action):
        self.pending = action
        return action

    def decide(self, messages):
        m = {k for k, v in messages.items() if v} if isinstance(messages, Mapping) else set(messages)
        if self.pending == 'fwd' and 'bump' not in m:
            dx, dy = self.DIRECTIONS[self.direction]
            self.pos = (self.pos[0]+dx, self.pos[1]+dy)
        elif self.pending == 'turn_l':
            self.direction = (self.direction+1) % 4
        elif self.pending == 'turn_r':
            self.direction = (self.direction-1) % 4
        elif self.pending == 'grab':
            self.has_gold = True
        if 'scream' in m:
            self.wumpus_alive = False
        elif self.pending == 'shoot':
            self.solver.add(*[z3.Not(self.W[c]) for c in self.ray(self.pos, self.direction)])
        self.pending = None
        self.observe('stench' in m, 'breeze' in m)

        if 'glitter' in m and not self.has_gold:
            return self.act('grab')
        safe = {c for c in self.cells if self.is_safe(c)}
        if not self.has_gold:
            path = self.path_to(safe-self.visited, safe)
            if path:
                return self.act(self.move_to(path[0]))
            if self.has_arrow and self.wumpus_alive:
                for c in sorted(safe):
                    route = self.path_to({c}, safe)
                    if route is None:
                        continue
                    for d in range(4):
                        ray = self.ray(c, d)
                        if ray and self.entails(z3.Or(*[self.W[n] for n in ray])):
                            if route:
                                return self.act(self.move_to(route[0]))
                            if self.direction != d:
                                return self.act(self.face(d))
                            self.has_arrow = False
                            return self.act('shoot')
        if self.pos == self.start:
            return self.act('climb')
        path = self.path_to({self.start}, safe)
        if not path:
            raise RuntimeError('No safe return path')
        return self.act(self.move_to(path[0]))
