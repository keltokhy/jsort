"""Rounds of comparisons: ask a batch of pairs, refit the scale, choose the next batch."""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, field, replace
from numbers import Integral

import numpy as np

from jevkit_runtime import Budget, Client, Image, JevBudgetExceeded, JevError, JevFatal
from jevkit_runtime.cli import run_sync
from .model import Fit, fit, information, reliability, shortfall, standard_errors
from .scale import DEFAULT_ANCHORS, Scale, build, identity, question  # noqa: F401  (question is part of this module's API)
from .schedule import Schedule

SETTLE = 3    # comparisons a text must have before --top may stop asking about it
OUT = 4.0     # and how much worse the fit must get, in log-likelihood, were the text moved up into the top


@dataclass
class Ranking:
    """Scores line up with the texts passed in. A text that was never compared has a score of nan."""
    score: np.ndarray
    se: np.ndarray
    comparisons: np.ndarray
    lean: float = 0.0              # how far the first-shown text's chance sits from 0.5 in an even matchup
    reliability: float | None = None
    asked: int = 0
    rounds: int = 0
    errors: list[str] = field(default_factory=list)
    over_budget: bool = False
    fatal: str | None = None
    gamma: float = 0.0             # the same lean in logits, as the model holds it; a saved scale places with it
    run: dict | None = field(default=None, repr=False)   # what was asked, of whom, about which texts: what scale() saves

    @classmethod
    def unscored(cls, n: int) -> "Ranking":
        return cls(np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, dtype=int))

    def order(self, reverse: bool = False) -> list[int]:
        """Indices from highest score to lowest (lowest first when reversed); unscored texts go last, in input order."""
        scored = [i for i in range(len(self.score)) if not math.isnan(self.score[i])]
        scored.sort(key=lambda i: self.score[i] if reverse else -self.score[i])
        return scored + [i for i in range(len(self.score)) if math.isnan(self.score[i])]

    def scale(self, anchors: int = DEFAULT_ANCHORS, *, unit: str | None = None, field: str | None = None,
              any_model: bool = False) -> Scale:
        """This run's scale, with `anchors` of its texts kept for placing later ones: `r.scale().save(path)`.

        Raises ScaleError when the answers behind the fit do not all name one model, unless any_model is set.
        """
        return build(self, anchors, unit=unit, field=field, any_model=any_model)


DEFAULT_BUDGET = 1.0  # dollars: a command that bills per question needs a seat belt


async def arank(texts: list[str], description: str, jev: Client, *, per_item: int = 10, top: int | None = None,
                lowest: bool = False, seed: int = 0, max_chars: int = 8000, concurrency: int = 32,
                budget: Budget | None = None, progress=None, images: bool = False) -> Ranking:
    """Place texts on a scale by asking Jev about pairs of them.

    per_item is the number of comparisons each text takes part in, so the whole run asks about
    len(texts) * per_item / 2 questions. With top set, texts that are clearly outside the top stop being
    asked about once that is clear, and the remaining questions go to the ones still in contention.
    With lowest as well, it is the bottom of the scale that is wanted, and the hunt runs the other way.
    Identical and blank texts are handled here: duplicates share one score and blanks get none.
    Spending is the client's budget, or `budget` for this run alone: a comparison it has no room for is
    not asked, and the run sorts on the answers it has. With images, the texts are `Image`s and the
    question asks about pictures.
    """
    return (await arank_all(texts, [description], jev, per_item=per_item, top=top, lowest=lowest, seed=seed,
                            max_chars=max_chars, concurrency=concurrency, budget=budget, progress=progress,
                            images=images))[0]


async def arank_all(texts: list[str], descriptions: list[str], jev: Client, *, per_item: int = 10,
                    top: int | None = None, lowest: bool = False, seed: int = 0, max_chars: int = 8000,
                    concurrency: int = 32, budget: Budget | None = None, progress=None,
                    images: bool = False) -> list[Ranking]:
    """Place texts on several scales at once: one Ranking for each description, in the order given.

    Every request shows Jev one pair of texts and asks about all the descriptions, so another scale costs one
    more question per request and not another reading of both texts. The scales share the pairs, and take turns
    choosing them: after the opening ring, each round pairs texts that are close on the next description's
    scale. `top` and `lowest` go by the first description. The other options are arank's.
    """
    if isinstance(descriptions, str):
        raise ValueError("descriptions must be a list of descriptions; arank takes a single one")
    descriptions = list(descriptions)
    if not descriptions or not all(d.strip() for d in descriptions):
        raise ValueError("description must not be empty")
    if len(set(descriptions)) != len(descriptions):
        raise ValueError("two of the descriptions are the same")
    for name, value, minimum in (("per_item", per_item, 2), ("concurrency", concurrency, 1),
                                 ("max_chars", max_chars, 1), ("top", top, 1)):
        if name == "top" and value is None:
            continue
        if not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{name} must be an integer of at least {minimum}")
    shown = [t if isinstance(t, Image) else t[:max_chars] for t in texts]   # a picture is never cut
    unique: dict[str, int] = {}
    member = [unique.setdefault(t, len(unique)) if t.strip() else -1 for t in shown]
    items = list(unique)
    n = len(items)

    questions = {f"q{d or ''}": question(text, images) for d, text in enumerate(descriptions)}
    schedule = Schedule(n, seed)
    first: list[int] = []
    second: list[int] = []
    ys: list[list[float]] = [[] for _ in questions]     # for each description, its answers in the order of the pairs
    out = Ranking.unscored(len(texts))
    sem = asyncio.Semaphore(concurrency)
    total = math.ceil(n * per_item / 2)   # the opening ring alone is two comparisons per text

    async def compare(i: int, j: int):
        async with sem:
            if out.fatal or out.over_budget:
                return None
            try:
                answer = await jev.ask({"A": items[i], "B": items[j]}, questions, budget=budget)
                return i, j, [(q.value(answer[qid]), answer.origins[qid].get("resolved_model"))
                              for qid, q in questions.items()]
            except JevBudgetExceeded:
                out.over_budget = True
            except JevError as e:
                out.errors.append(str(e))
            except JevFatal as e:
                out.fatal = out.fatal or str(e)
            return None

    answered = 0

    async def counted(i: int, j: int):
        nonlocal answered
        try:
            return await compare(i, j)
        finally:
            answered += 1
            if progress:
                progress(answered, total)

    fits = [Fit(np.zeros(n), 0.0, True) for _ in questions]
    # Which model gave each answer a fit uses; None where that is not known.
    responders: list[dict[str | None, int]] = [{} for _ in questions]
    active = np.ones(n, dtype=bool)
    scheduled = 0
    while scheduled < total and not (out.fatal or out.over_budget):
        room = total - scheduled
        if out.rounds == 0:
            pairs = schedule.ring(room)
        else:
            leading = fits[(out.rounds - 1) % len(fits)]
            spread = 1 / np.sqrt(information(n, first, second, leading))
            if top is not None and top < n:
                settled = schedule.count >= SETTLE
                # For the bottom, turn the scale over: negate it and swap the two positions, which leaves
                # every fitted probability as it was.
                fitted = fits[0]
                turned = Fit(-fitted.theta, fitted.gamma, True) if lowest else fitted
                a, b = (second, first) if lowest else (first, second)
                bar = np.sort(turned.theta - 1 / np.sqrt(information(n, first, second, fitted)))[-top]
                active = ~settled | (shortfall(n, a, b, ys[0], turned, bar) < OUT)
            # The questions saved on texts that are out of the running go to the ones still in it.
            cap = per_item if top is None else 2 * per_item
            pairs = schedule.neighbours(leading.theta, spread, active, room, cap)
        if not pairs:
            break
        out.rounds += 1
        scheduled += len(pairs)
        # The client's budget sets each comparison's price aside before it goes out, so the round can go at once.
        for result in await asyncio.gather(*(counted(i, j) for i, j in pairs)):
            if result is not None:
                first.append(result[0])
                second.append(result[1])
                for d, (y, responder) in enumerate(result[2]):
                    ys[d].append(y)
                    responders[d][responder] = responders[d].get(responder, 0) + 1
        fits = [fit(n, first, second, ys[d], start=fits[d]) for d in range(len(fits))]

    out.asked = len(first)
    rankings = [out, *(replace(out, score=out.score.copy(), se=out.se.copy(), comparisons=out.comparisons.copy(),
                               errors=list(out.errors)) for _ in fits[1:])]
    if not first:
        return rankings
    compared = np.bincount(first, minlength=n) + np.bincount(second, minlength=n)
    for d, (ranking, fitted, q) in enumerate(zip(rankings, fits, questions.values())):
        theta = np.where(compared > 0, fitted.theta, np.nan)
        theta -= np.nanmean(theta)
        se = np.where(compared > 0, standard_errors(n, first, second, ys[d], fitted), np.nan)
        for k, m in enumerate(member):
            if m >= 0:
                ranking.score[k], ranking.se[k], ranking.comparisons[k] = theta[m], se[m], compared[m]
        ranking.lean = float(1 / (1 + math.exp(-fitted.gamma)) - 0.5)
        ranking.gamma = float(fitted.gamma)
        ranking.reliability = reliability(n, first, second, ys[d], seed=seed)
        ranking.run = {"description": descriptions[d], "question": q.body(), "model": identity(jev, responders[d]),
                       "max_chars": max_chars, "per_item": per_item, "seed": seed, "top": top, "texts": shown}
    return rankings


def rank(texts: list[str], description: str, *, api: str | None = None, model: str | None = None,
         cache: bool = True, timeout: float = 15.0, budget: float | Budget | None = None, transport=None,
         **options) -> Ranking:
    """The same as the command line, from Python. Keys are found the way the command finds them.

        import jsort
        r = jsort.rank(statements, "more hawkish about inflation")
        for i in r.order()[:5]:
            print(f"{r.score[i]:6.2f} ±{r.se[i]:.2f}  {statements[i]}")

    `budget` is dollars (math.inf for no limit, 0 to answer only from the cache) or a runtime Budget; it
    defaults as the command's does, to $JEV_BUDGET, else 1.00. `r.over_budget` says whether it was reached.
    Other options are arank's.
    """
    return rank_all(texts, [description], api=api, model=model, cache=cache, timeout=timeout, budget=budget,
                    transport=transport, **options)[0]


def rank_all(texts: list[str], descriptions: list[str], *, api: str | None = None, model: str | None = None,
             cache: bool = True, timeout: float = 15.0, budget: float | Budget | None = None, transport=None,
             **options) -> list[Ranking]:
    """Several scales from one run, a Ranking for each description, for little more than the price of one.

        hawkish, confident = jsort.rank_all(statements, ["more hawkish about inflation", "more confident"])

    The options are rank's.
    """
    from jevkit_runtime import resolve
    from .core import PROVIDERS

    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and greater than 0")
    budget = budget if isinstance(budget, Budget) else (
        Budget.from_settings(DEFAULT_BUDGET) if budget is None else Budget(budget))

    async def go() -> list[Ranking]:
        backend = resolve(PROVIDERS, api, model=model)
        jev = Client(backend, timeout=timeout, concurrency=options.get("concurrency", 32),
                     store=cache, budget=budget, transport=transport)
        try:
            return await arank_all(texts, descriptions, jev, **options)
        finally:
            await jev.close()

    return run_sync(go())
