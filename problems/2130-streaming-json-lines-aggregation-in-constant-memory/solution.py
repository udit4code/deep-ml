import json


def aggregate_jsonl(lines, group_key, value_key):
    """Aggregate a JSON Lines stream in one pass into per-group count/sum/mean/max plus bad/seen counts."""
    stats = {}  # group_name -> [count, sum, max]
    bad = 0
    seen = 0

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue

        seen += 1

        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            bad += 1
            continue

        if (
            not isinstance(record, dict)
            or group_key not in record
            or value_key not in record
        ):
            bad += 1
            continue

        val = record[value_key]
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            bad += 1
            continue

        group = str(record[group_key])
        if group not in stats:
            stats[group] = [1, val, val]
        else:
            entry = stats[group]
            entry[0] += 1
            entry[1] += val
            if val > entry[2]:
                entry[2] = val

    groups = {
        group: {
            "count": count,
            "sum": round(total, 4),
            "mean": round(total / count, 4),
            "max": round(maximum, 4),
        }
        for group, (count, total, maximum) in sorted(stats.items())
    }

    return {
        "groups": groups,
        "bad": bad,
        "seen": seen,
    }
