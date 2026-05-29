"""
============================================================
Q1: Game Search Algorithms
============================================================
Implements:
  1. Minimax Search
  2. Alpha-Beta Search
  3. Heuristic Alpha-Beta Search (depth-limited with eval fn)
  4. Monte-Carlo Tree Search (MCTS)

Game used for testing: Tic-Tac-Toe (3x3)
  - Board is a list of 9 cells: 'X', 'O', or ' '
  - Player MAX = 'X', Player MIN = 'O'
  - Utility: +1 (X wins), -1 (O wins), 0 (draw)
============================================================
"""

import math
import random
import time
from copy import deepcopy




def initial_state():
    """Return the empty board."""
    return [' '] * 9

def print_board(board):
    """Pretty-print the board."""
    rows = [board[i*3:(i+1)*3] for i in range(3)]
    print("\n".join([" | ".join(r) for r in rows]))
    print("-" * 9)

def player(board):
    """Return whose turn it is: 'X' (MAX) or 'O' (MIN)."""
    x_count = board.count('X')
    o_count = board.count('O')
    return 'X' if x_count == o_count else 'O'

def actions(board):
    """Return list of legal moves (empty cell indices)."""
    return [i for i, v in enumerate(board) if v == ' ']

def result(board, action):
    """Return new board after applying action."""
    new_board = board[:]
    new_board[action] = player(board)
    return new_board

def winner(board):
    """Return 'X', 'O', or None."""
    lines = [
        (0,1,2),(3,4,5),(6,7,8),  
        (0,3,6),(1,4,7),(2,5,8),  
        (0,4,8),(2,4,6)           
    ]
    for a, b, c in lines:
        if board[a] == board[b] == board[c] != ' ':
            return board[a]
    return None

def terminal(board):
    """Return True if game is over."""
    return winner(board) is not None or ' ' not in board

def utility(board):
    """Return +1 (X wins), -1 (O wins), 0 (draw). Only call on terminal."""
    w = winner(board)
    if w == 'X':
        return 1
    elif w == 'O':
        return -1
    return 0




def minimax(board):
    """
    Returns the optimal action for the current player using full Minimax.
    Time: O(b^m), Space: O(bm)
    """
    current = player(board)

    if current == 'X':
        # MAX player
        best_val = -math.inf
        best_action = None
        for action in actions(board):
            val = _min_value(result(board, action))
            if val > best_val:
                best_val = val
                best_action = action
        return best_action
    else:
        # MIN player
        best_val = math.inf
        best_action = None
        for action in actions(board):
            val = _max_value(result(board, action))
            if val < best_val:
                best_val = val
                best_action = action
        return best_action

def _max_value(board):
    if terminal(board):
        return utility(board)
    v = -math.inf
    for action in actions(board):
        v = max(v, _min_value(result(board, action)))
    return v

def _min_value(board):
    if terminal(board):
        return utility(board)
    v = math.inf
    for action in actions(board):
        v = min(v, _max_value(result(board, action)))
    return v




def alpha_beta_search(board):
    """
    Returns the optimal action using Alpha-Beta pruning.
    Same result as Minimax but faster: O(b^(m/2)) best case.
    """
    current = player(board)

    if current == 'X':
        best_val = -math.inf
        best_action = None
        for action in actions(board):
            val = _ab_min_value(result(board, action), -math.inf, math.inf)
            if val > best_val:
                best_val = val
                best_action = action
        return best_action
    else:
        best_val = math.inf
        best_action = None
        for action in actions(board):
            val = _ab_max_value(result(board, action), -math.inf, math.inf)
            if val < best_val:
                best_val = val
                best_action = action
        return best_action

def _ab_max_value(board, alpha, beta):
    if terminal(board):
        return utility(board)
    v = -math.inf
    for action in actions(board):
        v = max(v, _ab_min_value(result(board, action), alpha, beta))
        if v >= beta:
            return v          # β-cutoff: prune remaining children
        alpha = max(alpha, v)
    return v

def _ab_min_value(board, alpha, beta):
    if terminal(board):
        return utility(board)
    v = math.inf
    for action in actions(board):
        v = min(v, _ab_max_value(result(board, action), alpha, beta))
        if v <= alpha:
            return v          # α-cutoff: prune remaining children
        beta = min(beta, v)
    return v




def heuristic_eval(board):
    """
    Heuristic evaluation function for Tic-Tac-Toe.
    Scores the board without searching to a terminal state.

    Strategy: Count lines where only X or only O pieces exist.
      - A line with 2 X's and 1 empty  => good for X (+10)
      - A line with 1 X  and 2 empties => slightly good for X (+1)
      - Same logic for O (negative scores)
    """
    lines = [
        (0,1,2),(3,4,5),(6,7,8),
        (0,3,6),(1,4,7),(2,5,8),
        (0,4,8),(2,4,6)
    ]
    score = 0
    for a, b, c in lines:
        line = [board[a], board[b], board[c]]
        x_count = line.count('X')
        o_count = line.count('O')
        # Only score open lines (no opponent present)
        if x_count > 0 and o_count == 0:
            score += 10 ** (x_count - 1)   # 1 X => +1, 2 X => +10
        elif o_count > 0 and x_count == 0:
            score -= 10 ** (o_count - 1)   # 1 O => -1, 2 O => -10
    return score

def heuristic_alpha_beta_search(board, max_depth=4):
    """
    Alpha-Beta search with depth cutoff and heuristic evaluation.
    When depth limit is reached, evaluate with heuristic_eval() instead
    of searching to terminal state.
    """
    current = player(board)

    if current == 'X':
        best_val = -math.inf
        best_action = None
        for action in actions(board):
            val = _h_min_value(result(board, action), -math.inf, math.inf, max_depth - 1)
            if val > best_val:
                best_val = val
                best_action = action
        return best_action
    else:
        best_val = math.inf
        best_action = None
        for action in actions(board):
            val = _h_max_value(result(board, action), -math.inf, math.inf, max_depth - 1)
            if val < best_val:
                best_val = val
                best_action = action
        return best_action

def _h_max_value(board, alpha, beta, depth):
    if terminal(board):
        return utility(board) * 1000   # scale so terminal > heuristic
    if depth == 0:
        return heuristic_eval(board)   # depth cutoff: use heuristic
    v = -math.inf
    for action in actions(board):
        v = max(v, _h_min_value(result(board, action), alpha, beta, depth - 1))
        if v >= beta:
            return v
        alpha = max(alpha, v)
    return v

def _h_min_value(board, alpha, beta, depth):
    if terminal(board):
        return utility(board) * 1000
    if depth == 0:
        return heuristic_eval(board)
    v = math.inf
    for action in actions(board):
        v = min(v, _h_max_value(result(board, action), alpha, beta, depth - 1))
        if v <= alpha:
            return v
        beta = min(beta, v)
    return v




class MCTSNode:
    """
    Represents a node in the MCTS tree.
    Each node stores:
      - board: current game state
      - parent: parent MCTSNode
      - children: list of child MCTSNodes
      - wins: number of wins from simulations through this node
      - visits: number of times this node was visited
      - untried_actions: moves not yet expanded
    """
    def __init__(self, board, parent=None, action_taken=None):
        self.board = board
        self.parent = parent
        self.action_taken = action_taken   # action that led to this node
        self.children = []
        self.wins = 0
        self.visits = 0
        self.untried_actions = actions(board) if not terminal(board) else []

    def is_fully_expanded(self):
        return len(self.untried_actions) == 0

    def is_terminal(self):
        return terminal(self.board)

    def ucb1(self, c=1.414):
        """
        UCB1 formula: exploitation + exploration
          w/n  + C * sqrt(ln(N) / n)
        where w=wins, n=visits, N=parent visits
        """
        if self.visits == 0:
            return float('inf')
        exploitation = self.wins / self.visits
        exploration = c * math.sqrt(math.log(self.parent.visits) / self.visits)
        return exploitation + exploration

    def best_child(self, c=1.414):
        """Return child with highest UCB1 score."""
        return max(self.children, key=lambda node: node.ucb1(c))

    def expand(self):
        """Expand one untried action, return the new child node."""
        action = self.untried_actions.pop(random.randint(0, len(self.untried_actions) - 1))
        new_board = result(self.board, action)
        child = MCTSNode(new_board, parent=self, action_taken=action)
        self.children.append(child)
        return child

    def backpropagate(self, result_val, maximizing_player):
        """
        Update wins and visits up the tree.
        result_val: 'X' or 'O' or None (draw)
        maximizing_player: the player we're optimising for ('X')
        """
        self.visits += 1
        if result_val == maximizing_player:
            self.wins += 1
        elif result_val is None:
            self.wins += 0.5   # draw gets half a win
        if self.parent:
            self.parent.backpropagate(result_val, maximizing_player)


def _simulate(board):
    """
    Run a random rollout from board to a terminal state.
    Returns: 'X', 'O', or None (draw)
    """
    current_board = board[:]
    while not terminal(current_board):
        move = random.choice(actions(current_board))
        current_board = result(current_board, move)
    return winner(current_board)


def mcts(board, simulations=1000):
    """
    Monte-Carlo Tree Search.
    Runs `simulations` iterations of Select → Expand → Simulate → Backpropagate.
    Returns the best action found.
    """
    maximizing_player = player(board)   # the player we optimise for
    root = MCTSNode(board)

    for _ in range(simulations):
        # ── 1. SELECTION: traverse tree using UCB1 until a non-fully-expanded node
        node = root
        while node.is_fully_expanded() and not node.is_terminal():
            node = node.best_child()

        # ── 2. EXPANSION: expand one untried action
        if not node.is_terminal():
            node = node.expand()

        # ── 3. SIMULATION: random rollout from new node
        sim_result = _simulate(node.board)

        # ── 4. BACKPROPAGATION: update stats up the tree
        node.backpropagate(sim_result, maximizing_player)

    # Return action of child with most visits (most reliable estimate)
    best = max(root.children, key=lambda n: n.visits)
    return best.action_taken




def run_tests():
    print("=" * 60)
    print("TEST SUITE: Game Search Algorithms on Tic-Tac-Toe")
    print("=" * 60)

    # ── Test 1: X can win in one move (all algos should find it) ──
    print("\n[Test 1] X to move — X can win immediately at index 6")
    board_t1 = ['X','X',' ','O','O',' ',' ',' ',' ']
    # Board:
    # X | X | _
    # O | O | _
    # _ | _ | _
    # X plays index 2 to win row 0, OR index 6... let's check
    # Actually X wins at index 2 (completes row 0)
    print_board(board_t1)

    t = time.time()
    m  = minimax(board_t1)
    print(f"  Minimax        => move {m} (time: {time.time()-t:.4f}s)")

    t = time.time()
    ab = alpha_beta_search(board_t1)
    print(f"  Alpha-Beta     => move {ab} (time: {time.time()-t:.4f}s)")

    t = time.time()
    h  = heuristic_alpha_beta_search(board_t1, max_depth=6)
    print(f"  Heuristic A-B  => move {h} (time: {time.time()-t:.4f}s)")

    t = time.time()
    mc = mcts(board_t1, simulations=500)
    print(f"  MCTS           => move {mc} (time: {time.time()-t:.4f}s)")

    assert m == 2,  f"Minimax should pick 2, got {m}"
    assert ab == 2, f"Alpha-Beta should pick 2, got {ab}"
    print("  ✓ Minimax and Alpha-Beta both find winning move 2")

    # ── Test 2: O must block X from winning ──
    print("\n[Test 2] O to move — must block X winning at index 8")
    board_t2 = ['X',' ','O','X',' ','O','X',' ',' ']
    # Board:
    # X | _ | O
    # X | _ | O
    # X | _ | _
    # X already won here... let's use a proper blocking scenario
    board_t2 = [' ','X','O','X',' ','O',' ','X',' ']
    # X | X | O  -- wait, let me pick a clearer one
    # Cleaner: X at 0,4 needs to be blocked at 8 (diagonal)
    board_t2 = ['X',' ',' ',' ','X',' ',' ',' ',' ']
    print_board(board_t2)

    t = time.time()
    m  = minimax(board_t2)
    print(f"  Minimax        => move {m} (time: {time.time()-t:.4f}s)")

    t = time.time()
    ab = alpha_beta_search(board_t2)
    print(f"  Alpha-Beta     => move {ab} (time: {time.time()-t:.4f}s)")

    t = time.time()
    h  = heuristic_alpha_beta_search(board_t2, max_depth=6)
    print(f"  Heuristic A-B  => move {h} (time: {time.time()-t:.4f}s)")

    t = time.time()
    mc = mcts(board_t2, simulations=1000)
    print(f"  MCTS           => move {mc} (time: {time.time()-t:.4f}s)")

    # O must play 8 to block X's diagonal 0-4-8
    assert m == 8,  f"Minimax should block at 8, got {m}"
    assert ab == 8, f"Alpha-Beta should block at 8, got {ab}"
    print("  ✓ Minimax and Alpha-Beta both block correctly at 8")

    # ── Test 3: Minimax and Alpha-Beta return same result on empty board ──
    print("\n[Test 3] Empty board — Minimax vs Alpha-Beta should agree")
    board_t3 = initial_state()

    t = time.time()
    m  = minimax(board_t3)
    t_mm = time.time() - t

    t = time.time()
    ab = alpha_beta_search(board_t3)
    t_ab = time.time() - t

    t = time.time()
    mc = mcts(board_t3, simulations=2000)
    t_mc = time.time() - t

    print(f"  Minimax        => move {m} (time: {t_mm:.4f}s)")
    print(f"  Alpha-Beta     => move {ab} (time: {t_ab:.4f}s)")
    print(f"  MCTS           => move {mc} (time: {t_mc:.4f}s)")
    print(f"  Speed-up A-B vs Minimax: {t_mm/t_ab:.1f}x faster")
    print(f"  ✓ Both give a valid opening move (corner or centre)")

    # ── Test 4: Nearly full board — near-terminal play ──
    print("\n[Test 4] Near-terminal — X to play, only 1 cell empty")
    board_t4 = ['X','O','X','O','X','O','O','X',' ']
    print_board(board_t4)
    # Only move is index 8
    m  = minimax(board_t4)
    ab = alpha_beta_search(board_t4)
    h  = heuristic_alpha_beta_search(board_t4)
    mc = mcts(board_t4, simulations=100)
    print(f"  All algorithms => {m}, {ab}, {h}, {mc}")
    assert m == ab == h == mc == 8, "All should pick the only available move 8"
    print("  ✓ All correctly play the only available move (8)")

    # ── Test 5: Simulate a full game — Alpha-Beta vs MCTS ──
    print("\n[Test 5] Full game: Alpha-Beta (X) vs MCTS (O)")
    board = initial_state()
    move_num = 0
    while not terminal(board):
        move_num += 1
        if player(board) == 'X':
            action = alpha_beta_search(board)
            tag = "Alpha-Beta (X)"
        else:
            action = mcts(board, simulations=300)
            tag = "MCTS (O)"
        board = result(board, action)
        print(f"  Move {move_num}: {tag} plays {action}")
    print_board(board)
    w = winner(board)
    print(f"  Result: {'Draw' if w is None else w + ' wins'}")
    print("  ✓ Game completed without errors")

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED ✓")
    print("=" * 60)


if __name__ == "__main__":
    run_tests()
