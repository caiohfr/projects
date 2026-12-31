"""Identity-only shaping for existing controls; no engineering calculations."""


def record_for_controls(record):
    result = dict(record)
    # Server catalogs support both canonical/legacy identifier columns. The
    # established controls use `id`; the explicit wire identity is authoritative.
    namespace, record_id = result["canonical_identity"].split(":", 1)
    if namespace in {"vde", "fc", "tire"}:
        result["id"] = int(record_id)
    return result


def is_synthetic_record(record):
    origin = str(record.get("record_origin", "")).upper()
    return origin == "QA" or origin.startswith("SYNTHETIC") or record.get("source_name") == "qa_mock_seed"
