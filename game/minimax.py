import numpy as np
import random

class AlphaBetaAgent:
    def __init__(self, depth=4):
        self.depth = depth

    def evaluate_window(self, window, piece):
        """Scores a window of 4 slots to provide a heuristic value."""
        score = 0
        opp_piece = 1 if piece == 2 else 2

        if window.count(piece) == 4:
            score += 100
        elif window.count(piece) == 3 and window.count(0) == 1:
            score += 5
        elif window.count(piece) == 2 and window.count(0) == 2:
            score += 2

        if window.count(opp_piece) == 3 and window.count(0) == 1:
            score -= 4

        return score

    def score_position(self, board, piece):
        """Heuristic evaluation scanning horizontal, vertical, and diagonals."""
        score = 0
        center_array = [int(i) for i in list(board[:, 7//2])]
        center_count = center_array.count(piece)
        score += center_count * 3

        for r in range(6):
            row_array = [int(i) for i in list(board[r,:])]
            for c in range(7-3):
                window = row_array[c:c+4]
                score += self.evaluate_window(window, piece)

        for c in range(7):
            col_array = [int(i) for i in list(board[:,c])]
            for r in range(6-3):
                window = col_array[r:r+4]
                score += self.evaluate_window(window, piece)

        for r in range(6-3):
            for c in range(7-3):
                window = [board[r+i][c+i] for i in range(4)]
                score += self.evaluate_window(window, piece)

        for r in range(6-3):
            for c in range(7-3):
                window = [board[r+3-i][c+i] for i in range(4)]
                score += self.evaluate_window(window, piece)

        return score

    def is_terminal_node(self, board_obj):
        """Checks if the current board state is a terminal win or draw."""
        return board_obj.check_win(1) or board_obj.check_win(2) or len(board_obj.get_legal_moves()) == 0

    def minimax(self, board_obj, depth, alpha, beta, maximizingPlayer):
        """Optimized recursive search using alpha-beta pruning."""
        # Local import to prevent circular import errors
        from game.board import Connect4Board
        
        valid_locations = board_obj.get_legal_moves()
        is_terminal = self.is_terminal_node(board_obj)
        
        if depth == 0 or is_terminal:
            if is_terminal:
                if board_obj.check_win(2): return (None, 10000000)
                elif board_obj.check_win(1): return (None, -10000000)
                else: return (None, 0)
            else:
                return (None, self.score_position(board_obj.board, 2))

        if maximizingPlayer:
            value = -np.inf
            column = random.choice(valid_locations)
            for col in valid_locations:
                temp_board = Connect4Board()
                temp_board.board = board_obj.board.copy()
                temp_board.current_player = 2
                temp_board.make_move(col)
                
                new_score = self.minimax(temp_board, depth-1, alpha, beta, False)[1]
                if new_score > value:
                    value = new_score
                    column = col
                alpha = max(alpha, value)
                if alpha >= beta: break
            return column, value

        else: # Minimizing player
            value = np.inf
            column = random.choice(valid_locations)
            for col in valid_locations:
                temp_board = Connect4Board()
                temp_board.board = board_obj.board.copy()
                temp_board.current_player = 1
                temp_board.make_move(col)
                
                new_score = self.minimax(temp_board, depth-1, alpha, beta, True)[1]
                if new_score < value:
                    value = new_score
                    column = col
                beta = min(beta, value)
                if alpha >= beta: break
            return column, value