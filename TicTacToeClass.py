"""
TicTacToeClass.py

Defines the TicTacToe game class and all adversarial‑search algorithms:
  • minimax_decision
  • alpha_beta_search
  • alpha_beta_cutoff_search  (Heuristic Alpha‑Beta)
  • monte_carlo_tree_search   (MCTS)


"""

import math
import random
import time
from collections import defaultdict


# ---------------------------------------------------------------------------
# Lightweight "struct" for game states
# ---------------------------------------------------------------------------

class GameState:
    """Immutable snapshot of a Tic‑Tac‑Toe board position."""

    def __init__(self, to_move, utility, board, moves):
        self.to_move = to_move      # 'X' or 'O'
        self.utility = utility      # +1 X wins, -1 O wins, 0 ongoing/draw
        self.board   = board        # dict  (row, col) -> 'X' | 'O'
        self.moves   = moves        # list of legal (row, col) tuples


# ---------------------------------------------------------------------------
# TicTacToe Game Class
# ---------------------------------------------------------------------------

class TicTacToe:
    """
    A standard 3×3 Tic‑Tac‑Toe game.

    Player 'X' moves first.  Utility values returned by terminal_test /
    utility are:
        +1  → X wins
        -1  → O wins
         0  → draw or game still in progress
    """

    def __init__(self, h=3, v=3, k=3):
        self.h = h          # rows
        self.v = v          # columns
        self.k = k          # how many in a row to win

        moves = [(r, c) for r in range(1, h + 1)
                         for c in range(1, v + 1)]
        self.initial = GameState(
            to_move = 'X',
            utility = 0,
            board   = {},
            moves   = moves,
        )

    # ------------------------------------------------------------------
    # Core game interface
    # ------------------------------------------------------------------

    def actions(self, state):
        """Return list of legal moves in *state*."""
        return state.moves

    def result(self, state, move):
        """Return the state that results from making *move* in *state*."""
        if move not in state.moves:
            return state                        # illegal move → no change

        board = dict(state.board)
        board[move] = state.to_move

        next_player = 'O' if state.to_move == 'X' else 'X'
        moves = [m for m in state.moves if m != move]

        return GameState(
            to_move = next_player,
            utility = self._compute_utility(board, move, state.to_move),
            board   = board,
            moves   = moves,
        )

    def utility(self, state, player):
        """Return the utility value of a terminal state for *player*."""
        return state.utility if player == 'X' else -state.utility

    def terminal_test(self, state):
        """Return True if *state* is a terminal (game‑over) state."""
        return state.utility != 0 or not state.moves

    def to_move(self, state):
        """Return the player whose turn it is in *state*."""
        return state.to_move

    # ------------------------------------------------------------------
    # Display helpers
    # ------------------------------------------------------------------

    def display(self, state):
        """Print the board to stdout."""
        for r in range(1, self.h + 1):
            row_str = ""
            for c in range(1, self.v + 1):
                row_str += state.board.get((r, c), '.') + " "
            print(row_str.rstrip())

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_utility(self, board, move, player):
        """
        Return +1 if *player* just won, -1 if the opponent won, else 0.
        Only checks whether the most recent *move* completed a winning line.
        """
        if (self._k_in_row(board, move, player, (0, 1)) or   # horizontal
                self._k_in_row(board, move, player, (1, 0)) or   # vertical
                self._k_in_row(board, move, player, (1, 1)) or   # diagonal ↘
                self._k_in_row(board, move, player, (1, -1))):   # diagonal ↗
            return +1 if player == 'X' else -1
        return 0

    def _k_in_row(self, board, move, player, delta):
        """
        Count consecutive *player* marks through *move* in direction *delta*
        and its opposite; return True if the count reaches self.k.
        """
        dr, dc = delta
        r, c   = move
        count  = 1

        # Forward direction
        r2, c2 = r + dr, c + dc
        while board.get((r2, c2)) == player:
            count += 1
            r2 += dr
            c2 += dc

        # Backward direction
        r2, c2 = r - dr, c - dc
        while board.get((r2, c2)) == player:
            count += 1
            r2 -= dr
            c2 -= dc

        return count >= self.k

    # ------------------------------------------------------------------
    # Heuristic for alpha_beta_cutoff_search
    # ------------------------------------------------------------------

    def eval_fn(self, state, player):
        """
        Simple heuristic: count "open" lines of length 1 and 2 for each
        player.  A line is open if it contains marks from only one player.

        Score = (lines favoring *player*) - (lines favoring opponent)
        Weighted: length‑2 lines count more than length‑1 lines.
        """
        opponent = 'O' if player == 'X' else 'X'
        score    = 0

        lines = self._all_lines()
        for line in lines:
            p_count = sum(1 for sq in line if state.board.get(sq) == player)
            o_count = sum(1 for sq in line if state.board.get(sq) == opponent)

            if o_count == 0 and p_count > 0:
                score += 10 ** (p_count - 1)   # 1 → 1 point, 2 → 10 points
            elif p_count == 0 and o_count > 0:
                score -= 10 ** (o_count - 1)

        return score

    def _all_lines(self):
        """Return every winning line (row / col / diagonal) as a list of squares."""
        lines = []
        # rows
        for r in range(1, self.h + 1):
            lines.append([(r, c) for c in range(1, self.v + 1)])
        # columns
        for c in range(1, self.v + 1):
            lines.append([(r, c) for r in range(1, self.h + 1)])
        # main diagonal
        lines.append([(i, i) for i in range(1, min(self.h, self.v) + 1)])
        # anti‑diagonal
        lines.append([(i, self.v + 1 - i) for i in range(1, min(self.h, self.v) + 1)])
        return lines


# ===========================================================================
#  ADVERSARIAL SEARCH ALGORITHMS
# ===========================================================================

# ---------------------------------------------------------------------------
# 1. Minimax
# ---------------------------------------------------------------------------

def minimax_decision(state, game):
    """
    Select the move with the highest minimax value for the player to move.
    Reference: AIMA 4e, Figure 5.3
    """
    player = game.to_move(state)

    def max_value(s):
        if game.terminal_test(s):
            return game.utility(s, player)
        v = -math.inf
        for a in game.actions(s):
            v = max(v, min_value(game.result(s, a)))
        return v

    def min_value(s):
        if game.terminal_test(s):
            return game.utility(s, player)
        v = math.inf
        for a in game.actions(s):
            v = min(v, max_value(game.result(s, a)))
        return v

    # Return the action that maximises minimax value
    return max(game.actions(state),
               key=lambda a: min_value(game.result(state, a)))


# ---------------------------------------------------------------------------
# 2. Alpha‑Beta Search (exact, full depth)
# ---------------------------------------------------------------------------

def alpha_beta_search(state, game):
    """
    Select the best move using alpha‑beta pruning (exact minimax value).
    Reference: AIMA 4e, Figure 5.7
    """
    player = game.to_move(state)

    def max_value(s, alpha, beta):
        if game.terminal_test(s):
            return game.utility(s, player)
        v = -math.inf
        for a in game.actions(s):
            v = max(v, min_value(game.result(s, a), alpha, beta))
            if v >= beta:
                return v            # β cutoff
            alpha = max(alpha, v)
        return v

    def min_value(s, alpha, beta):
        if game.terminal_test(s):
            return game.utility(s, player)
        v = math.inf
        for a in game.actions(s):
            v = min(v, max_value(game.result(s, a), alpha, beta))
            if v <= alpha:
                return v            # α cutoff
            beta = min(beta, v)
        return v

    best_score  = -math.inf
    best_action = None
    for a in game.actions(state):
        v = min_value(game.result(state, a), -math.inf, math.inf)
        if v > best_score:
            best_score  = v
            best_action = a
    return best_action


# ---------------------------------------------------------------------------
# 3. Alpha‑Beta Cutoff Search (depth‑limited with heuristic)
# ---------------------------------------------------------------------------

def alpha_beta_cutoff_search(state, game, d=4, cutoff_test=None, eval_fn=None):
    """
    Alpha‑beta search with a depth cutoff and heuristic evaluation function.
    Reference: AIMA 4e, Section 5.4

    Parameters
    ----------
    d           : maximum search depth (default 4)
    cutoff_test : optional callable(state, depth) → bool
    eval_fn     : optional callable(state) → numeric score
    """
    player  = game.to_move(state)
    _eval   = eval_fn if eval_fn else (lambda s: game.eval_fn(s, player))
    _cutoff = cutoff_test if cutoff_test else (lambda s, depth: depth >= d or game.terminal_test(s))

    def max_value(s, alpha, beta, depth):
        if _cutoff(s, depth):
            return _eval(s)
        v = -math.inf
        for a in game.actions(s):
            v = max(v, min_value(game.result(s, a), alpha, beta, depth + 1))
            if v >= beta:
                return v
            alpha = max(alpha, v)
        return v

    def min_value(s, alpha, beta, depth):
        if _cutoff(s, depth):
            return _eval(s)
        v = math.inf
        for a in game.actions(s):
            v = min(v, max_value(game.result(s, a), alpha, beta, depth + 1))
            if v <= alpha:
                return v
            beta = min(beta, v)
        return v

    best_score  = -math.inf
    best_action = None
    for a in game.actions(state):
        v = min_value(game.result(state, a), -math.inf, math.inf, 1)
        if v > best_score:
            best_score  = v
            best_action = a
    return best_action


# ---------------------------------------------------------------------------
# 4. Monte Carlo Tree Search (MCTS)
# ---------------------------------------------------------------------------

class _MCTSNode:
    """A node in the MCTS search tree."""

    def __init__(self, state, parent=None, action=None):
        self.state    = state
        self.parent   = parent
        self.action   = action          # action that led to this node
        self.children = []
        self.N        = 0               # visit count
        self.Q        = 0               # total reward
        self._untried = None            # lazily initialised

    @property
    def untried_actions(self):
        if self._untried is None:
            self._untried = list(self.state.moves)
        return self._untried

    def ucb1(self, c=1.41):
        """Upper Confidence Bound 1 score."""
        if self.N == 0:
            return math.inf
        return self.Q / self.N + c * math.sqrt(math.log(self.parent.N) / self.N)

    def is_fully_expanded(self):
        return len(self.untried_actions) == 0

    def best_child(self, c=1.41):
        return max(self.children, key=lambda ch: ch.ucb1(c))

    def add_child(self, state, action):
        child = _MCTSNode(state, parent=self, action=action)
        self.untried_actions.remove(action)
        self.children.append(child)
        return child


def monte_carlo_tree_search(state, game, n_iter=1000, time_limit=2.0):
    """
    Select a move using Monte Carlo Tree Search.
    Reference: AIMA 4e, Section 5.4 / Algorithm 5.11

    Parameters
    ----------
    n_iter     : maximum number of simulations
    time_limit : wall‑clock time budget in seconds
    """
    player   = game.to_move(state)
    root     = _MCTSNode(state)
    deadline = time.time() + time_limit

    for _ in range(n_iter):
        if time.time() > deadline:
            break

        # 1. Selection
        node = root
        while not game.terminal_test(node.state) and node.is_fully_expanded():
            node = node.best_child()

        # 2. Expansion
        if not game.terminal_test(node.state) and node.untried_actions:
            action = random.choice(node.untried_actions)
            new_state = game.result(node.state, action)
            node = node.add_child(new_state, action)

        # 3. Simulation (random rollout)
        sim_state = node.state
        while not game.terminal_test(sim_state):
            sim_state = game.result(sim_state,
                                    random.choice(game.actions(sim_state)))

        # 4. Back‑propagation
        reward = game.utility(sim_state, player)
        while node is not None:
            node.N += 1
            node.Q += reward
            node    = node.parent

    # Return action of the most‑visited child of root
    if not root.children:
        # No simulations ran; fall back to random
        return random.choice(game.actions(state))
    return max(root.children, key=lambda ch: ch.N).action
