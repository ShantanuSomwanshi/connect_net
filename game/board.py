import numpy as np

class Connect4Board:
    def __init__(self):
        self.rows = 6
        self.cols = 7
        self.board = np.zeros((self.rows, self.cols), dtype=int)
        self.current_player = 1  # 1 for Red (X), 2 for Yellow (O)

    def get_legal_moves(self):
        """Returns columns (0-6) that are not full."""
        return [c for c in range(self.cols) if self.board[0][c] == 0]

    def get_next_open_row(self, col):
        """Finds the lowest empty row in a column (Gravity)."""
        for r in range(self.rows - 1, -1, -1):
            if self.board[r][col] == 0:
                return r
        return None

    def make_move(self, col):
        """Places a piece and switches players."""
        row = self.get_next_open_row(col)
        if row is not None:
            self.board[row][col] = self.current_player
            self.current_player = 3 - self.current_player  # Switch 1 <-> 2
            return True
        return False

    def check_win(self, piece):
        """Checks horizontal, vertical, and diagonal win conditions."""
        # Horizontal
        for c in range(self.cols - 3):
            for r in range(self.rows):
                if all(self.board[r, c+i] == piece for i in range(4)): return True
        # Vertical
        for c in range(self.cols):
            for r in range(self.rows - 3):
                if all(self.board[r+i, c] == piece for i in range(4)): return True
        # Positive Diagonal
        for c in range(self.cols - 3):
            for r in range(self.rows - 3):
                if all(self.board[r+i, c+i] == piece for i in range(4)): return True
        # Negative Diagonal
        for c in range(self.cols - 3):
            for r in range(3, self.rows):
                if all(self.board[r-i, c+i] == piece for i in range(4)): return True
        return False

    def is_terminal(self):
        """Checks if the game is over (win or draw)."""
        return self.check_win(1) or self.check_win(2) or len(self.get_legal_moves()) == 0

    def __str__(self):
        """Visual representation for the console."""
        return "\n".join([" ".join(map(str, row)) for row in self.board])