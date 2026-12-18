class ModelRegistry:
    """Versions with lineage, a gated promotion to production, rollback and an append-only event log."""

    def __init__(self):
        self._versions = {}          # version -> {"metrics": dict, "data_hash": str, "schema": list}
        self._prod_history = []      # stack of production versions; top (-1) is current production
        self._by_data_hash = {}      # data_hash -> [version, ...] in registration order
        self._events = []            # list of (seq, action, version)

    def _record_event(self, action, version):
        seq = len(self._events) + 1
        self._events.append((seq, action, version))

    def register(self, version, metrics, data_hash, schema):
        if version in self._versions:
            return False

        # Defensive copies so external mutations cannot affect stored records.
        metrics_copy = dict(metrics)
        schema_copy = [(feat, dtype) for feat, dtype in schema]

        self._versions[version] = {
            "metrics": metrics_copy,
            "data_hash": data_hash,
            "schema": schema_copy,
        }
        self._by_data_hash.setdefault(data_hash, []).append(version)
        self._record_event("register", version)
        return True

    def production(self):
        if not self._prod_history:
            return None
        return self._prod_history[-1]

    def promote(self, version, metric, higher_is_better=True):
        # 1. Unknown version
        if version not in self._versions:
            return (False, "unknown version")

        current_prod = self.production()

        # 2. Already in production
        if version == current_prod:
            return (False, "already in production")

        candidate = self._versions[version]

        # 3. Candidate missing metric
        if metric not in candidate["metrics"]:
            return (False, "missing metric")

        # 4. Checks against current production version
        if current_prod is not None:
            current = self._versions[current_prod]

            if candidate["schema"] != current["schema"]:
                return (False, "schema mismatch")

            if metric not in current["metrics"]:
                return (False, "missing metric")

            cand_val = candidate["metrics"][metric]
            curr_val = current["metrics"][metric]

            is_better = (cand_val > curr_val) if higher_is_better else (cand_val < curr_val)
            if not is_better:
                return (False, "not better")

        # 5. Promote
        self._prod_history.append(version)
        self._record_event("promote", version)
        return (True, "promoted")

    def rollback(self):
        if len(self._prod_history) < 2:
            return None

        self._prod_history.pop()
        restored = self._prod_history[-1]
        self._record_event("rollback", restored)
        return restored

    def trained_on(self, data_hash):
        return list(self._by_data_hash.get(data_hash, ()))

    def events(self):
        return list(self._events)
