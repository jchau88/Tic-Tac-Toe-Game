"""
TicTacToeGameApp.py
-------------------

Main application for the Tic‑Tac‑Toe game.

Allows the human user to choose any two of the six available players:
    1. Random Player
    2. MiniMax Player
    3. Alpha Beta Player
    4. Heuristic Alpha Beta Player
    5. MCTS Player
    6. Query Player

Each game consists of three rounds.  Win / draw logic:
  • Case 1 – First two rounds won by same player → declare winner immediately.
  • Case 2 – Same player wins any two of the three rounds → declare winner.
  • Case 3 – No player wins two rounds → draw.

Usage:
    py TicTacToeGameApp.py
"""

import random as _random_module

from TicTacToeClass import (
    TicTacToe,
    minimax_decision,
    alpha_beta_search,
    alpha_beta_cutoff_search,
    monte_carlo_tree_search,
)


# ===========================================================================
#  Player functions
#  Each function takes (game, state) and returns a (row, col) action.
# ===========================================================================

def random_player(game, state):
    """Choose a move uniformly at random from the available actions."""
    return _random_module.choice(game.actions(state))


def minimax_player(game, state):
    """Choose a move using full minimax search."""
    return minimax_decision(state, game)


def alpha_beta_player(game, state):
    """Choose a move using alpha‑beta pruning (exact minimax)."""
    return alpha_beta_search(state, game)


def heuristic_alpha_beta_player(game, state):
    """Choose a move using depth‑limited alpha‑beta with a heuristic."""
    return alpha_beta_cutoff_search(state, game, d=4)


def mcts_player(game, state):
    """Choose a move using Monte Carlo Tree Search."""
    return monte_carlo_tree_search(state, game)


def query_player(game, state):
    """Prompt the human user to enter a move."""
    print("\ncurrent state:")
    game.display(state)
    print("available moves:", game.actions(state))
    move = None
    while move not in game.actions(state):
        raw = input("Your move? ").strip()
        try:
            # Accept input like (1, 1) or 1,1 or 1 1
            raw = raw.replace("(", "").replace(")", "")
            parts = raw.replace(",", " ").split()
            move = (int(parts[0]), int(parts[1]))
            if move not in game.actions(state):
                print("Invalid move, try again.")
        except (ValueError, IndexError):
            print("Please enter the move as 'row col' or '(row, col)'.")
    return move


# ---------------------------------------------------------------------------
# Player registry
# ---------------------------------------------------------------------------

PLAYER_MENU = {
    1: ("Random Player",               random_player),
    2: ("MiniMax Player",              minimax_player),
    3: ("Alpha Beta Player",           alpha_beta_player),
    4: ("Heuristic Alpha Beta Player", heuristic_alpha_beta_player),
    5: ("MCTS Player",                 mcts_player),
    6: ("Query Player",                query_player),
}


# ===========================================================================
#  Game‑play helpers
# ===========================================================================

def display_player_menu():
    """Print the numbered player selection menu."""
    print("\nPlayer Selection:")
    for num, (name, _) in PLAYER_MENU.items():
        print(f"{num}. {name}")


def select_player(prompt):
    """
    Prompt until the user enters a valid player number (1‑6).
    Returns (player_name, player_function).
    """
    raw = input(prompt).strip()
    while True:
        try:
            choice = int(raw)
            if choice in PLAYER_MENU:
                return PLAYER_MENU[choice]
        except ValueError:
            pass
        raw = input("Could not find your player, please try again: ").strip()


def play_round(game, x_player_fn, o_player_fn, round_num):
    """
    Play one complete round on a fresh board.
    Returns:
        'X'  – if X won
        'O'  – if O won
        None – if drawn
    """
    print(f"\nRound {round_num}:")
    state  = game.initial
    player_fns = {'X': x_player_fn, 'O': o_player_fn}

    while not game.terminal_test(state):
        current_player = game.to_move(state)
        fn             = player_fns[current_player]

        # Show available actions before the move
        print(f"Available Action by the Player {current_player}: {game.actions(state)}")

        move = fn(game, state)
        state = game.result(state, move)

        # For non‑query players, show the chosen action
        if fn is not query_player:
            print(f"The Action by the Player {current_player} Is {move}")

        # Display the board
        game.display(state)

        # Display utility
        print(f"Player {current_player}'s Utility: {state.utility}")

    # Determine the round outcome
    if state.utility == 1:
        winner = 'X'
        print(f"Player X won the game in Round {round_num}")
    elif state.utility == -1:
        winner = 'O'
        print(f"Player O won the game in Round {round_num}")
    else:
        winner = None
        print(f"Player X and Player O drew the game in Round {round_num}.")

    return winner


def play_game(x_name, x_fn, o_name, o_fn):
    """
    Play a best‑of‑three series and display the final result.
    Implements Cases 1, 2, and 3 from the assignment spec.
    """
    game    = TicTacToe()
    results = []          # list of 'X', 'O', or None per round

    for round_num in range(1, 4):
        winner = play_round(game, x_fn, o_fn, round_num)
        results.append(winner)

        x_wins = results.count('X')
        o_wins = results.count('O')

        # Case 1: first two rounds won by same player → end early
        if round_num == 2:
            if results[0] == results[1] and results[0] is not None:
                champ = results[0]
                print(f"\nPlayer {champ} can win two out of three rounds in the game.")
                print(f"Player {champ} is the winner.")
                return

        # Case 2: any player reaches 2 wins before 3 rounds are over
        #   (only possible after round 3 since we already handled round 2 above)
        if x_wins == 2 or o_wins == 2:
            champ = 'X' if x_wins == 2 else 'O'
            print(f"\nPlayer {champ} can win two out of three rounds in the game.")
            print(f"Player {champ} is the winner.")
            return

    # Case 3: no player won 2 rounds after all 3 rounds
    print("\nNo Player can win two out of three rounds in the game.")
    print("The game was a draw.")


# ===========================================================================
#  Main entry point
# ===========================================================================

def main():
    while True:
        display_player_menu()

        # --- Player X selection -----------------------------------------
        x_name, x_fn = select_player("Please enter your first player: ")

        # --- Player O selection -----------------------------------------
        o_name, o_fn = select_player("Please enter your second player: ")

        # --- Run the game -----------------------------------------------
        play_game(x_name, x_fn, o_name, o_fn)

        # --- Play again? ------------------------------------------------
        again = input("\nWould you like to play the game again? ").strip().lower()
        if again not in ("yes", "y"):
            print("Thank You for Playing Our Game!")
            break


if __name__ == "__main__":
    main()
