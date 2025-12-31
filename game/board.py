import numpy as np

class Connect4Board:
    def __init__(self):
        self.rows = 6
        self.cols = 7
        self.board = np.zeros((self.rows, self.cols), dtype=int)
        self.current_player = 1  # 1 for Red (Human), 2 for Yellow (AI)

    def get_legal_moves(self):
        return [c for c in range(self.cols) if self.board[0][c] == 0]

    def get_next_open_row(self, col):
        for r in range(self.rows - 1, -1, -1):
            if self.board[r][col] == 0:
                return r
        return None

    def make_move(self, col):
        row = self.get_next_open_row(col)
        if row is not None:
            self.board[row][col] = self.current_player
            self.current_player = 3 - self.current_player
            return True
        return False

    def check_win(self, piece):
        """Checks and returns winning coordinates."""
        for r in range(self.rows):
            for c in range(self.cols - 3):
                if all(self.board[r][c+i] == piece for i in range(4)):
                    return [[r, c+i] for i in range(4)]
        for c in range(self.cols):
            for r in range(self.rows - 3):
                if all(self.board[r+i][c] == piece for i in range(4)):
                    return [[r+i, c] for i in range(4)]
        for r in range(self.rows - 3):
            for c in range(self.cols - 3):
                if all(self.board[r+i][c+i] == piece for i in range(4)):
                    return [[r+i, c+i] for i in range(4)]
        for r in range(3, self.rows):
            for c in range(self.cols - 3):
                if all(self.board[r-i][c+i] == piece for i in range(4)):
                    return [[r-i, c+i] for i in range(4)]
        return False

    def is_terminal(self):
        win1 = self.check_win(1)
        if win1: return 1, win1
        win2 = self.check_win(2)
        if win2: return 2, win2
        if len(self.get_legal_moves()) == 0:
            return 0, []
        return None