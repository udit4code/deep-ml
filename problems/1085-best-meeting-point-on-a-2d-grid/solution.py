# Time Complexity : O(m.n + klogk)
def best_meeting_point(grid):
    # grid is a list of lists containing 0s and 1s
    # return the minimum total Manhattan distance as an int
    m, n = len(grid), len(grid[0])
    # Step 1 : Collect row index and column index into 2 different lists 
    row_indices: list[int] = []
    col_indices: list[int] = []
    # Iterating row-by-row keeps row_indices already sorted
    for i in range(m):
        for j in range(n):
            if grid[i][j] == 1:
                row_indices.append(i)
                col_indices.append(j)
    if not row_indices:
        return 0
    # Step 2 : Sort each list based on value of index and pick the median 
    col_indices.sort()

    median_r = row_indices[len(row_indices) // 2]
    median_c = col_indices[len(col_indices) // 2]

    # Step 3 : Sum the absolute differences from the median for rows, do the same for columns, and add the two results.
    total_distance = 0
    for r in row_indices:
        total_distance += abs(r - median_r)
    for c in col_indices:
        total_distance += abs(c - median_c)

    return total_distance