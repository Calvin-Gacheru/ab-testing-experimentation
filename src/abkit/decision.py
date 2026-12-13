"""
Turn statistics into a ship / don't-ship call, with the reasons written out.

The rule is deliberately explicit so it can be agreed BEFORE the test runs
(write it in the experiment brief), not argued about afterwards.

Decision order
1. Data quality: SRM failure -> INVESTIGATE (no decision on broken data).
2. Guardrails: any guardrail significantly worse -> DON'T SHIP.
3. Primary metric:
   - significant and in the desired direction  -> SHIP
     (flagged if the whole CI is below the practical threshold)
   - significant and in the wrong direction    -> DON'T SHIP
   - not significant, CI rules out the MDE     -> DON'T SHIP (no meaningful effect)
   - not significant, CI still includes the MDE -> INCONCLUSIVE (underpowered)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from .inference import TestResult
from .srm import SRMResult

SHIP = "SHIP"
DONT_SHIP = "DON'T SHIP"
INCONCLUSIVE = "INCONCLUSIVE"
INVESTIGATE = "INVESTIGATE"


@dataclass
class Decision:
    call: str
    reasons: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        lines = [f"DECISION: {self.call}"]
        lines += [f"  - {r}" for r in self.reasons]
        if self.caveats:
            lines.append("  Caveats:")
            lines += [f"  ! {c}" for c in self.caveats]
        return "\n".join(lines)

    def to_markdown(self) -> str:
        md = [f"**Decision: {self.call}**", ""]
        md += [f"- {r}" for r in self.reasons]
        if self.caveats:
            md += ["", "Caveats:"] + [f"- {c}" for c in self.caveats]
        return "\n".join(md)


def _fmt(r: TestResult) -> str:
    return (f"{r.metric}: {r.rel_lift:+.2%} relative ({r.abs_diff:+.4g} absolute), "
            f"{1 - r.alpha:.0%} CI {r.abs_ci_low:+.4g} to {r.abs_ci_high:+.4g}")


def decide(
    primary: TestResult,
    practical_threshold: float,
    srm: SRMResult | None = None,
    guardrails: Sequence[TestResult] = (),
    higher_is_better: bool = True,
    guardrail_higher_is_better: Sequence[bool] | None = None,
) -> Decision:
    """Ship decision for one treatment vs control.

    practical_threshold : smallest absolute effect on the primary metric worth
        shipping (usually the MDE from the design). Positive number.
    """
    d = Decision(call="")

    if srm is not None:
        if srm.status == "fail":
            d.call = INVESTIGATE
            d.reasons.append(f"Sample ratio mismatch (p = {srm.p_value:.2g}): randomisation or "
                             "logging is broken, so effect estimates cannot be trusted.")
            return d
        if srm.status == "warn":
            d.caveats.append(f"Borderline sample ratio mismatch (p = {srm.p_value:.3g}). "
                             "Check assignment and logging before acting on the result.")

    sign = 1 if higher_is_better else -1
    gdirs = guardrail_higher_is_better or [True] * len(guardrails)
    for g, up in zip(guardrails, gdirs):
        harmed = g.significant and (g.abs_diff * (1 if up else -1) < 0)
        if harmed:
            d.call = DONT_SHIP
            d.reasons.append(f"Guardrail harmed. {_fmt(g)}")
    if d.call == DONT_SHIP:
        d.reasons.append(f"Primary metric for reference. {_fmt(primary)}")
        return d

    effect = sign * primary.abs_diff
    lo, hi = sorted((sign * primary.abs_ci_low, sign * primary.abs_ci_high))

    if primary.significant and effect > 0:
        d.call = SHIP
        d.reasons.append(f"Primary metric improved significantly. {_fmt(primary)}")
        if hi < practical_threshold:
            d.caveats.append(f"The whole CI is below the practical threshold ({practical_threshold:.4g}): "
                             "real but small. Weigh it against the cost of the change.")
    elif primary.significant and effect < 0:
        d.call = DONT_SHIP
        d.reasons.append(f"Primary metric got significantly worse. {_fmt(primary)}")
    elif hi < practical_threshold:
        d.call = DONT_SHIP
        d.reasons.append(f"No significant effect, and the CI rules out an effect as large as the "
                         f"practical threshold ({practical_threshold:.4g}). {_fmt(primary)}")
    else:
        d.call = INCONCLUSIVE
        d.reasons.append(f"No significant effect, but the CI still includes effects of "
                         f"{practical_threshold:.4g} or more: the test is underpowered. {_fmt(primary)}")

    for g in guardrails:
        if not g.significant:
            d.reasons.append(f"Guardrail held. {_fmt(g)}")
    return d
