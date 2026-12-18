def count_islands(grid):
    n = len(grid)
    if n > 0:
        count = 0
        visited = {}
        dx = [-1, 0, 0, 1]
        dy = [0, 1, -1, 0]
        def dfs(curr_x, curr_y):
            nonlocal visited, grid, dx, dy, n
            visited[(curr_x, curr_y)] = 1
            for k in range(4):
                next_x = curr_x + dx[k]
                next_y = curr_y + dy[k]
                if next_x >= 0 and next_y >= 0 and next_x < n and next_y < n and grid[next_x][next_y] == 1 and (next_x, next_y) not in visited:
                    dfs(next_x, next_y)
        for x in range(n):
            for y in range(n):
                if (x, y) not in visited and grid[x][y] == 1:
                    dfs(x, y)
                    count += 1
        return count
    return 0