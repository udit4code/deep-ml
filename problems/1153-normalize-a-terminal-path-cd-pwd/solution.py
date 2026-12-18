def normalize_path_helper(cwd, dest, home, env):
    """Simulate what a shell reports from pwd after a single cd command."""
    env = env or {}

    # Step 1 : Expand leading '~' or '~/' before splitting/normalizing.
    if dest == "~":
        expanded = home
    elif dest.startswith("~/"):
        expanded = f"{home.rstrip('/')}/{dest[2:]}"
    else:
        expanded = dest

    # Step 2 : Expand '$NAME' components before normalization (can contain '/', '.', '..').
    raw_parts = expanded.split("/")
    expanded_parts = []
    for part in raw_parts:
        if len(part) > 1 and part.startswith("$") and part[1:].isidentifier():
            var_name = part[1:]
            val = env.get(var_name, "")
            if val:
                expanded_parts.append(val)
        else:
            expanded_parts.append(part)

    rebuilt = "/".join(expanded_parts)

    # Step 3 : Determine whether the result is anchored at '/' or relative to cwd.
    if rebuilt.startswith("/"):
        base_parts = []
        target_parts = rebuilt.split("/")
    else:
        base_parts = [p for p in cwd.split("/") if p and p != "."]
        target_parts = rebuilt.split("/")

    # Step 4 : Normalize '.', '..', empty segments (collapsed slashes), and root clamping.
    stack = list(base_parts)
    for part in target_parts:
        if part == "" or part == ".":
            continue
        if part == "..":
            if stack:
                stack.pop()
        else:
            stack.append(part)

    return "/" + "/".join(stack)

def normalize_path(cwd, dest, home="/home/user", env=None):
    return normalize_path_helper(cwd, dest, home, env)