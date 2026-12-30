"""Per-photo edit settings, bundled for persistence in the catalog.

Edits are always read and written as a complete set, so they serialize to a single
JSON blob rather than being normalized into columns. Deserialization is deliberately
tolerant (missing/unknown keys, corrupt JSON) so a catalog written by an older or
newer build never hard-fails the library view.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace

from core.lens_correction import LensSettings
from core.look_settings import LookSettings
from core.tone_pipeline import ENGINE_CURRENT, ENGINE_LEGACY, ToneSettings

DEFAULT_DENOISE_AMOUNT = 0.75


@dataclass(frozen=True)
class EditState:
    tone: ToneSettings = field(default_factory=ToneSettings)
    lens: LensSettings = field(default_factory=LensSettings)
    look: LookSettings = field(default_factory=LookSettings)
    denoise_enabled: bool = False
    # How much of the denoise result to blend in. Full strength scrubs fine detail
    # along with the noise, so the default holds back a little.
    denoise_amount: float = DEFAULT_DENOISE_AMOUNT  # 0.0 .. 1.0

    def to_json(self) -> str:
        return json.dumps(
            {
                "tone": asdict(self.tone),
                "lens": asdict(self.lens),
                "look": self.look.to_dict(),
                "denoise_enabled": self.denoise_enabled,
                "denoise_amount": self.denoise_amount,
            }
        )

    @classmethod
    def from_json(cls, raw: str | None) -> "EditState":
        """Rebuild an EditState, falling back to defaults for anything missing or unreadable."""
        if not raw:
            return cls()
        try:
            data = json.loads(raw)
        except (ValueError, TypeError):
            return cls()
        if not isinstance(data, dict):
            return cls()

        amount = data.get("denoise_amount", DEFAULT_DENOISE_AMOUNT)
        state = cls(
            tone=_build(ToneSettings, data.get("tone")),
            lens=_build(LensSettings, data.get("lens")),
            look=LookSettings.from_dict(data.get("look")),
            denoise_enabled=bool(data.get("denoise_enabled", False)),
            denoise_amount=_clamp_unit(amount),
        )
        tone_data = data.get("tone")
        has_engine = isinstance(tone_data, dict) and "engine" in tone_data
        current = replace(state, tone=replace(state.tone, engine=ENGINE_CURRENT))
        untouched = replace(current, denoise_amount=DEFAULT_DENOISE_AMOUNT).is_default()
        if untouched:
            # Opened but never edited: no look to protect, so it gets the current engine.
            state = current
        elif not has_engine:
            # Saved before engines were versioned: keep the look the user left it with.
            state = replace(state, tone=replace(state.tone, engine=ENGINE_LEGACY))
        return state

    def without_denoise(self) -> "EditState":
        """The same look, minus denoise.

        Denoise is a per-photo decision — it costs a GPU pass and depends on that
        frame's ISO — so a preset carries the look and leaves denoise alone.
        """
        return replace(self, denoise_enabled=False, denoise_amount=DEFAULT_DENOISE_AMOUNT)

    def merged_with(self, other: "EditState") -> "EditState":
        """This state's look, keeping `other`'s denoise settings and engine."""
        return replace(
            self,
            tone=replace(self.tone, engine=other.tone.engine),
            denoise_enabled=other.denoise_enabled,
            denoise_amount=other.denoise_amount,
        )

    def is_default(self) -> bool:
        """True when nothing has been adjusted — lets the UI show an 'edited' badge."""
        return self == EditState()


def _clamp_unit(value) -> float:
    """A stored amount outside 0..1 means a corrupt or hand-edited catalog."""
    try:
        return min(1.0, max(0.0, float(value)))
    except (TypeError, ValueError):
        return DEFAULT_DENOISE_AMOUNT


def _build(settings_cls, values):
    """Construct a settings dataclass from a dict, ignoring unknown keys and keeping
    defaults for any that are missing or of the wrong type."""
    settings = settings_cls()
    if not isinstance(values, dict):
        return settings

    known = {name: type(getattr(settings, name)) for name in settings.__dataclass_fields__}
    usable = {}
    for key, expected_type in known.items():
        if key not in values:
            continue
        value = values[key]
        if expected_type is bool:
            usable[key] = bool(value)
        elif expected_type is int and isinstance(value, int) and not isinstance(value, bool):
            usable[key] = value
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            usable[key] = float(value)
    return replace(settings, **usable)
