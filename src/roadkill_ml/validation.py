# check conditions shared by the temporal analysis entry points.


def require(condition: bool, message: str) -> None:
    """stop the analysis when a scientific or input consistency check fails."""
    if not condition:
        raise ValueError(message)
