from searching_framework.utils import Problem

from roadnet.geometry import edge_cost


class DeliveryPath(Problem):
    def __init__(self, g, start, goal, weight="length", heuristic=None):
        super().__init__(start, goal)
        self.g, self.weight, self.heuristic = g, weight, heuristic
        self.expanded = 0
        self.explored = []

    def successor(self, state):
        return {n: n for n in self.g.successors(state)}

    def actions(self, state):
        self.expanded += 1
        self.explored.append(state)
        return list(self.g.successors(state))

    def result(self, state, action):
        return action

    def goal_test(self, state):
        return state == self.goal

    def path_cost(self, c, state1, action, state2):
        return c + edge_cost(self.g, state1, state2, self.weight)

    def h(self, node):
        return self.heuristic(node.state, self.goal) if self.heuristic else 0
