def calculate_data_quality_score(data: list, schema: dict) -> dict:
    """
    Calculate data quality metrics for ML pipeline monitoring.
    
    Args:
        data: list of dictionaries representing rows of data
        schema: dictionary defining expected columns and their types
                {'column_name': {'type': 'numeric'|'categorical'|'boolean', 'nullable': True|False}}
    
    Returns:
        dict with keys: 'completeness', 'type_validity', 'uniqueness_ratio', 'overall_score'
        All values as percentages (0-100), rounded to 2 decimal places.
    """
    if not data:
        return {}

    total_records = len(data)
    total_expected_cells = total_records * len(schema)

    if total_expected_cells == 0:
        completeness = 100.0
        type_validity = 100.0
    else:
        non_null_count = 0
        valid_type_count = 0

        for record in data:
            for col, spec in schema.items():
                expected_type = spec["type"]
                is_nullable = spec["nullable"]
                val = record.get(col)

                # Check 1 : Completeness
                if val is not None:
                    non_null_count += 1

                # Check 2 : Type Validity
                if val is None:
                    if is_nullable:
                        valid_type_count += 1
                elif expected_type == "numeric":
                    # Exclude bool because isinstance(True, int) is True in Python
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        valid_type_count += 1
                elif expected_type == "categorical":
                    if isinstance(val, str):
                        valid_type_count += 1
                elif expected_type == "boolean":
                    if isinstance(val, bool):
                        valid_type_count += 1

        completeness = (non_null_count / total_expected_cells) * 100.0
        type_validity = (valid_type_count / total_expected_cells) * 100.0

    # 3. Uniqueness Ratio
    # Sort items so records with identical key/value pairs hash identically regardless of insertion order.
    # Include type(v) in the key to prevent Python equality collisions like 1 == True or 0 == False.
    distinct_records = set()
    for record in data:
        canonical = tuple(
            sorted((k, v, type(v)) for k, v in record.items())
        )
        distinct_records.add(canonical)

    uniqueness_ratio = (len(distinct_records) / total_records) * 100.0

    # 4. Overall Score (computed from unrounded metrics)
    overall_score = (
        0.40 * completeness
        + 0.40 * type_validity
        + 0.20 * uniqueness_ratio
    )

    return {
        "completeness": round(completeness, 2),
        "type_validity": round(type_validity, 2),
        "uniqueness_ratio": round(uniqueness_ratio, 2),
        "overall_score": round(overall_score, 2),
    }