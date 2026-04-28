import math
import numpy as np
from queue import Queue

def grid2np(grid):
    # convert a* grid to a printable scale
    rows=len(grid)
    cols=len(grid[0])
    gridnp = np.zeros((rows, cols), dtype=float)
    for i in range(rows):
        for j in range(cols):
            if grid[i][j].type=="wall":
                gridnp[i,j]=1
            elif grid[i][j].type=="road":
                gridnp[i,j]=grid[i][j].w/10.0  # scale 1-10 to 0-1
    return gridnp

def path2np(path):
    positions=[]
    for p in path:
        positions.append(np.array([p.x,p.y]))
    positions = np.array(positions)
    return positions

    
class AstarAgent:
    def __init__(self):
        self.grid=None
        self.start=None
        self.end=None
        self.cur=None  # current targat waypoint, not actual position, because we combine steering
        self.waypoints=None
        
    def update_wmap(self,wmap):
        for i in range(len(wmap)):
            row = list(map(float, wmap[i]))
            for j in range(len(row)):
                value = row[j]
                node=self.grid[i][j]
                if value == -1:
                    node.w=10000
                    node.type="wall"
                else:
                    node.w=value
                    node.type="road"
                node.f_score=float('inf')
                node.g_score=float('inf')  
                
    def set_start(self, x,y):
        cur = self.grid[y][x]   # need to get from original grid! if instanciate a new node, the node is not in the grid!
        cur.g_score = float('inf')
        cur.f_score = float('inf')   
        self.start=cur

    def set_end(self, x,y):
        cur = self.grid[y][x]   # need to get from original grid! if instanciate a new node, the node is not in the grid!
        cur.g_score = float('inf')
        cur.f_score = float('inf')   
        self.end=cur

    def replan(self):
        self.waypoints=a_star(self.grid,self.start,self.end)
        if self.waypoints:
            self.cur=self.waypoints[0]

    def set_grid(self, wmap):
        grid = []
        start=None
        end=None
        for i in range(len(wmap)):
            row = list(map(float, wmap[i]))
            row_nodes = []
            for j in range(len(row)):
                value = row[j]
                if value == -1:
                    node = Node( j, i, w=10000,type="wall")
                elif value == -2:
                    node = Node( j, i, w=1,type="road")
                    start = node
                elif value == -3:
                    node = Node( j, i, w=1,type="road")
                    end = node
                else:
                    node = Node( j, i, w=value,type="road")
                    
                row_nodes.append(node)
            grid.append(row_nodes)
        self.grid=grid
        self.start=start
        self.end=end

    def reset_score(self):
        for row in self.grid:
            for node in row:
                node.f_score = float('inf')
                node.g_score = float('inf')

    def clear_waypoints(self):
        self.waypoints=None
        


#########################
class Node:
    def __init__(self, x, y, w=1.0,type="road"):
        self.x = x
        self.y = y
        self.type = type
        self.g_score = float('inf')
        self.f_score = float('inf')
        self.w = w

    def print(self):
        print(self.x,self.y,self.type,self.g_score,self.f_score,self.w)


# g score, estimated distance

# returns distance between two nodes
def distance(node1, node2):
    return math.sqrt(math.pow(node1.x - node2.x, 2) + math.pow(node1.y - node2.y, 2))

# returns weighted distance between two nodes
def cost(node1, node2):
    return math.sqrt(math.pow(node1.x - node2.x, 2) + math.pow(node1.y - node2.y, 2)) * (node1.w + node2.w)/2

# Measures distance from node to endpoint with nodes only being able to travel vertically, horizontally, or diagonally
def h_score(start, end):
    x_dist = abs(end.x - start.x)
    y_dist = abs(end.y - start.y)
    diagonal_steps = min(x_dist, y_dist)
    straight_steps = y_dist + x_dist - 2 * diagonal_steps
    return diagonal_steps * math.sqrt(2) + straight_steps

def reconstruct_path(grid, came_from, current):
    path = [current]
    current_key = str(current.x) + ' ' + str(current.y)
    seen = {current_key}
    while current_key in came_from:
        current = came_from[current_key]
        current_key = str(current.x) + ' ' + str(current.y)
        if current_key in seen:
            # Defensive: came_from has a cycle (e.g. self-edge from a buggy
            # equal-cost relaxation or duplicate-cell endpoints). Bail out
            # with what we have so far instead of looping forever.
            break
        seen.add(current_key)
        path.append(current)
    path.reverse()
    return path

def get_neighbors(node, grid):
    # Collection of arrays representing the x and y displacement
    rows = len(grid)
    cols = len(grid[0])
    directions = [[1, 0], [1, 1], [0, 1], [1, -1], [0, -1], [-1, -1], [-1, 0], [-1, 1]]
    neighbors = []
    for direction in directions:
        neighbor_x = node.x  + direction[0]
        neighbor_y = node.y + direction[1]
        if neighbor_x >= 0 and neighbor_y >= 0 and neighbor_x < cols and neighbor_y < rows:
            neighbors.append(grid[neighbor_y][neighbor_x])
    return neighbors

# Performs the pathfinding algorithm. start are end are (x, y) tuples
# Credit: https://en.wikipedia.org/wiki/A*_search_algorithm
def a_star(grid, start, end):
    open_set = []
    closed_set = []
    came_from = {}

    start.g_score = 0
    start.f_score = h_score(start, end)

    open_set.append(start)

    i = 0
    while len(open_set) > 0:
        i += 1
        current = lowest_f_score(open_set)
        open_set.remove(current)
        closed_set.append(current)

        if current == end:
            return reconstruct_path(grid, came_from, current)

        for neighbor in get_neighbors(current,grid):
            if neighbor in closed_set or neighbor.type == 'wall':
                continue
            # If both adjacent nodes are walls, dont let it be searched
            adj_node_1 = grid[current.y][neighbor.x]
            adj_node_2 = grid[neighbor.y][current.x]
            if adj_node_1.type == 'wall' and adj_node_2.type == 'wall':
                continue
            tentative_g_score = current.g_score + cost(current, neighbor)
            if neighbor not in open_set:
                open_set.append(neighbor)
            elif tentative_g_score > neighbor.g_score:
                # Not a better path
                continue
            # Found a better path
            came_from[str(neighbor.x) + ' ' + str(neighbor.y)] = current
            neighbor.g_score = tentative_g_score
            neighbor.f_score = neighbor.g_score + h_score(neighbor, end)


def lowest_f_score(node_list):
    final_node = None
    for node in node_list:
        if not final_node or node.f_score < final_node.f_score:
            final_node = node
    return final_node
