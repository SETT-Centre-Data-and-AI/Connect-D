from valediction.progress import Progress as ValeProgress
from valediction.progress import _AlignedTqdm


def _ensure_unknown_time_format() -> None:
    if getattr(_AlignedTqdm, "_connectd_unknown_time_patched", False):
        return

    original_str = _AlignedTqdm.__str__

    def format_unknown_remaining(self: _AlignedTqdm) -> str:
        return original_str(self).replace("<?,", "<??:??,")

    _AlignedTqdm.__str__ = format_unknown_remaining
    _AlignedTqdm._connectd_unknown_time_patched = True


class Progress(ValeProgress):
    def __init__(
        self,
        desc: str = "",
        est_total: int | None = 1,
        smoothing_steps: int = 0,
        unit: str = "step",
        starting_step: str | None = None,
        enabled: bool = True,
    ) -> None:
        _ensure_unknown_time_format()
        super().__init__(
            desc=desc,
            est_total=est_total,
            smoothing_steps=smoothing_steps,
            unit=unit,
            starting_step=starting_step,
            enabled=enabled,
        )
