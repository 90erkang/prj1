import random
import copy

def is_valid(board, row, col, num):
    # Check row and col
    for i in range(9):
        if board[row][i] == num:
            return False
        if board[i][col] == num:
            return False
            
    # Check 3x3 box
    start_row = row - row % 3
    start_col = col - col % 3
    for i in range(3):
        for j in range(3):
            if board[i + start_row][j + start_col] == num:
                return False
    return True

def find_empty(board):
    for i in range(9):
        for j in range(9):
            if board[i][j] == 0:
                return (i, j)
    return None

def fill_board(board):
    empty = find_empty(board)
    if not empty:
        return True # Board is full
        
    row, col = empty
    numbers = list(range(1, 10))
    random.shuffle(numbers)
    
    for num in numbers:
        if is_valid(board, row, col, num):
            board[row][col] = num
            if fill_board(board):
                return True
            board[row][col] = 0
            
    return False

def count_solutions(board):
    count = [0]
    
    def solve(b):
        empty = find_empty(b)
        if not empty:
            count[0] += 1
            return
            
        row, col = empty
        for num in range(1, 10):
            if is_valid(b, row, col, num):
                b[row][col] = num
                solve(b)
                b[row][col] = 0
                if count[0] > 1: # Optimization: stop early if not unique
                    return
                    
    solve(board)
    return count[0]

def remove_numbers(board, target_holes=60):
    holes = 0
    cells = [(r, c) for r in range(9) for c in range(9)]
    random.shuffle(cells)
    
    for row, col in cells:
        if holes >= target_holes:
            break
            
        if board[row][col] != 0:
            backup = board[row][col]
            board[row][col] = 0
            
            # Count solutions to check uniqueness
            if count_solutions(board) == 1:
                holes += 1
            else:
                board[row][col] = backup
                
    return holes

def generate_sudoku(difficulty='expert'):
    holes_map = {'easy': 35, 'medium': 45, 'hard': 52, 'expert': 58}
    target_holes = holes_map.get(difficulty, 58)
    
    while True:
        board = [[0 for _ in range(9)] for _ in range(9)]
        fill_board(board)
        solution = copy.deepcopy(board)
        
        holes_made = remove_numbers(board, target_holes)
        if holes_made >= target_holes - 4: # Allow some tolerance to speed up generation
            return {
                "puzzle": board,
                "solution": solution,
                "holes": holes_made
            }

if __name__ == "__main__":
    import time
    print("Generating expert Sudoku...")
    start = time.time()
    data = generate_sudoku('expert')
    print(f"Generated puzzle with {data['holes']} holes in {time.time()-start:.2f}s:")
    for row in data['puzzle']:
        print(" ".join(str(n) if n != 0 else "." for n in row))
