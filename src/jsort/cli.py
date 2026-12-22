"""jsort: put lines in order along a dimension you describe.

    jsort "more urgent" tickets.txt | head
    jsort -o "more hawkish about inflation" statements.txt
    jsort --csv --field narrative -o --name breadth "drew broader military participation" coups.csv
    jsort -o -e "more urgent" -e "angrier" -e "more technical" tickets.txt
    jsort --save-scale hawkish.json "more hawkish about inflation" statements.txt
    tail -f captions.txt | jsort --scale hawkish.json -o --keep-order

Jev is asked which of two texts ranks higher, for a few pairs per text, and a Bradley-Terry scale is
fitted to its answers. The highest text prints first. A saved scale places later texts by comparing
them with its anchors only. Exit status: 0 when sorted, 2 on any error.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import os
import sys
import time

from jevkit_runtime import Budget, Client, JevFatal, Run
from jevkit_runtime.cli import (
    Parser,
    UsageError,
    add_runtime_args,
    budget_from_args,
    providers_help,
    runtime_from_args,
    show_stats as stats_wanted,
    stats_line,
)
from jevkit_runtime.run import warnings as run_warnings
from jevkit_runtime.stream import ordered_map

from . import __version__
from .core import PROVIDERS
from .engine import DEFAULT_BUDGET, Ranking, arank_all
from .inputs import Record, read, records as read_records
from .placement import Placement, Placer, aplace, client_for, collect
from .scale import DEFAULT_ANCHORS, Scale, ScaleError

MAX_ERRORS_SHOWN = 10
SHAKY = 0.8           # below this split-half reliability the order is reported as unsteady


def parser() -> argparse.ArgumentParser:
    ap = Parser(
        prog="jsort", formatter_class=argparse.RawDescriptionHelpFormatter,
        usage="jsort [options] DESCRIPTION [FILE ...]\n       jsort [options] -o -e DESCRIPTION -e DESCRIPTION ... [FILE ...]\n       jsort [options] --scale SCALE [FILE ...]",
        description="Sort lines along a plain-English dimension, from pairwise comparisons judged by TypeSafe's Jev model.",
        epilog='examples:\n'
               '  jsort "more urgent" tickets.txt | head\n'
               '  jsort -o "more hawkish about inflation" statements.txt\n'
               '  jsort --top 5 "a more serious safety problem" complaints.txt\n'
               '  jsort --whole -r "easier for a newcomer to read" abstracts/*.txt\n'
               '  jsort --csv --field narrative -o --keep-order "drew broader participation" events.csv\n'
               '  jsort -o -e "more urgent" -e "angrier" -e "more technical" tickets.txt\n'
               '  jsort --save-scale hawkish.json "more hawkish about inflation" statements.txt\n'
               '  tail -f captions.txt | jsort --scale hawkish.json -o --keep-order\n\n'
               + providers_help(PROVIDERS))
    ap.add_argument("args", nargs="*", help=argparse.SUPPRESS)
    ap.add_argument("-e", dest="descriptions", action="append", metavar="DESCRIPTION",
                    help="a description; repeat it to score several in one run for little more than the price of one. "
                         "The first orders the output, and -o or --json prints every score")
    ap.add_argument("-k", "--per-item", type=int, default=10, metavar="N",
                    help="comparisons each text takes part in (default 10); the run asks about half that many "
                         "questions per text. With --scale, the most comparisons a new text gets, all with anchors")
    ap.add_argument("--top", type=int, metavar="N",
                    help="print only the top N, and stop asking about texts that are clearly out of the running")
    ap.add_argument("-r", "--reverse", action="store_true", help="lowest first")
    ap.add_argument("-o", "--score", action="store_true",
                    help="put the score and its standard error in the first two tab-separated columns; "
                         "with --csv or --jsonl, add them to each record")
    ap.add_argument("--name", dest="names", action="append", metavar="NAME",
                    help="with -o on --csv or --jsonl, call the new fields NAME_score, NAME_se and NAME_n (default jsort). "
                         "With several -e, give one --name for each, or the fields are NAME1_score, NAME2_score and so on")
    ap.add_argument("--keep-order", action="store_true",
                    help="print in input order; with -o this adds scores to a file without rearranging it. "
                         "With --scale, each text prints as soon as it and those before it are placed")
    ap.add_argument("-n", "--line-number", action="store_true", help="prefix each line with its line number")
    ap.add_argument("-H", "--with-filename", action="store_true", help="prefix each line with its file name")
    ap.add_argument("--json", action="store_true", help="print one JSON object per text, with rank, score and standard error")
    formats = ap.add_mutually_exclusive_group()
    formats.add_argument("--jsonl", action="store_true", help="read JSON objects, comparing only --field and returning full records")
    formats.add_argument("--csv", action="store_true", help="read CSV with a header, comparing only --field and returning full rows")
    ap.add_argument("--field", metavar="NAME", help="JSON field (dotted paths supported) or CSV column to compare")
    ap.add_argument("--para", action="store_true", help="sort paragraphs (separated by blank lines), not lines")
    ap.add_argument("--whole", action="store_true", help="sort whole files and print their names")
    ap.add_argument("--seed", type=int, default=0, metavar="N",
                    help="seed for the choice of pairs (default 0); the same seed asks the same questions, so a rerun is cached")
    ap.add_argument("--save-scale", metavar="FILE",
                    help="also write the fitted scale to FILE: the description, the model, and anchor texts stored "
                         "verbatim as shown to Jev, with their scores")
    ap.add_argument("--anchors", type=int, default=None, metavar="N",
                    help=f"with --save-scale, how many texts to keep as anchors (default {DEFAULT_ANCHORS})")
    ap.add_argument("--scale", metavar="FILE",
                    help="place the input on the scale saved in FILE, which supplies the description. Each text is "
                         "compared with the scale's anchors only, so its score does not depend on the rest of the input")
    ap.add_argument("--unordered", action="store_true",
                    help="with --scale, print each text as soon as it is placed, not in input order")
    ap.add_argument("--any-model", action="store_true",
                    help="with --scale, place even though the API, endpoint or model is not the one the scale was built "
                         "with; with --save-scale, save even though the answers do not all name one model")
    ap.add_argument("--max-chars", type=int, default=None, metavar="N",
                    help="show Jev only the first N characters of a text (default 8000; with --scale, the scale's)")
    ap.add_argument("--record", metavar="FILE",
                    help="write the run's record to FILE: what was asked, of which model, at what cost")
    add_runtime_args(ap, PROVIDERS, default_budget=DEFAULT_BUDGET)
    ap.add_argument("--version", action="version", version=f"jsort {__version__}")
    return ap


def _number(x: float, places: int) -> str:
    return "" if math.isnan(x) else f"{x + 0.0:.{places}f}".replace("-0." + "0" * places, "0." + "0" * places)


class Writer:
    """Output, one text at a time, so that a text placed on a saved scale can print the moment it is known."""

    def __init__(self, args, out, placing: bool = False):
        self.args, self.out, self.placing = args, out, placing
        # A placed text also says whether it fell beyond the scale's anchors, where its score is best read as a bound,
        # and whether it was placed on fewer comparisons than planned, where it is not the score a full placement gives.
        parts = ("score", "se", "n") + (("beyond", "partial") if placing else ())
        self.fields = [f"{name}_{part}" for name in args.names for part in parts]
        self.width = len(parts)
        self.header: list[str] | None = None
        self.rows = csv.writer(out, lineterminator="\n") if args.csv and not args.json else None

    def clash(self, names) -> str | None:
        found = set(self.fields) & set(names) if self.args.score else set()
        return sorted(found)[0] if found else None

    def start(self, header: list[str] | None) -> None:
        self.header = header
        if self.rows is not None:
            self.rows.writerow((header or []) + (self.fields if self.args.score else []))

    def text(self, rec: Record, rank: int | None, score: float, se: float, n: int, beyond: int = 0,
             partial: bool = False, others=()) -> None:
        """One text. `others` is its (rank, score, se, n) on each scale after the first, when -e gave several."""
        args = self.args
        values: list = []
        for sc, e, count in ((score, se, n), *(o[1:] for o in others)):
            unscored = math.isnan(sc)
            values += (None if unscored else round(float(sc), 4),
                       None if unscored or (self.placing and math.isnan(e)) else round(float(e), 4), int(count),
                       {1: "above", -1: "below"}.get(int(beyond)), None if unscored else bool(partial))[:self.width]
        s = dict(zip(self.fields, values))
        if args.json:
            obj = {"rank": rank, "score": s[self.fields[0]], "se": s[self.fields[1]], "comparisons": s[self.fields[2]]}
            if self.placing:
                obj["beyond"], obj["partial"] = s[self.fields[3]], s[self.fields[4]]
            if others:
                ranks = (rank, *(o[0] for o in others))
                obj["scales"] = [
                    {"description": d, "rank": r, "score": values[at], "se": values[at + 1], "comparisons": values[at + 2]}
                    for d, r, at in zip(args.descriptions, ranks, range(0, len(values), self.width))]
            obj |= {"file": rec.file, "line": rec.lineno}
            if not args.whole:
                obj["text"] = rec.text if args.csv else rec.original
            if rec.data is not None:
                obj["record"], obj["field"] = rec.data, args.field
            self.out.write(json.dumps(obj, ensure_ascii=False) + "\n")
        elif args.csv:
            row = ["" if rec.data.get(h) is None else rec.data[h] for h in self.header or []]
            if args.score:
                row += ["" if v is None else int(v) if isinstance(v, bool) else v for v in s.values()]
            # A row longer than the header keeps its surplus values, after the named columns.
            self.rows.writerow(row + list(rec.data.get(None) or []))
        else:
            if args.jsonl and args.score and isinstance(rec.data, dict):
                body = json.dumps(rec.data | s, ensure_ascii=False)
            else:
                whole = args.whole or rec.image
                body = ((f"{rec.file}:" if args.with_filename and not whole else "")
                        + (f"{rec.lineno}:" if args.line_number and not whole else "") + rec.original)
                if args.score:
                    scores = ((score, se), *(o[1:3] for o in others))
                    body = "".join(f"{_number(x, 2)}\t{_number(e, 2)}\t" for x, e in scores) + body
            self.out.write(body + ("\n\n" if args.para else "\n"))


def write(records: list[Record], header: list[str] | None, rankings: list[Ranking], order: list[int], args, out) -> None:
    ranking = rankings[0]
    ranks = [{i: place for place, i in enumerate(r.order(), 1) if not math.isnan(r.score[i])}   # 1 is the highest, with or without -r
             for r in rankings]
    placing = isinstance(ranking, Placement)
    writer = Writer(args, out, placing)
    writer.start(header)
    for i in order:
        writer.text(records[i], ranks[0].get(i), ranking.score[i], ranking.se[i], ranking.comparisons[i],
                    ranking.beyond[i] if placing else 0, bool(ranking.partial[i]) if placing else False,
                    [(at.get(i), r.score[i], r.se[i], r.comparisons[i]) for at, r in zip(ranks[1:], rankings[1:])])
    out.flush()


def summary(records: list[Record], rankings: list[Ranking]) -> str:
    ranking = rankings[0]
    parts = [f"{len(records):,} texts, {ranking.asked:,} comparisons in {ranking.rounds} rounds"]
    if len(rankings) > 1:
        parts[0] += f" on {len(rankings)} scales"
    if any(r.reliability is not None for r in rankings):
        parts.append("reliability " + ", ".join("unknown" if r.reliability is None else f"{r.reliability:.2f}"
                                                for r in rankings))
    if ranking.asked:
        parts.append("first-position lean " + ", ".join(f"{r.lean:+.2f}" for r in rankings))
    return "; ".join(parts)


def closing_notes(args, scale: Scale | None, *, truncated: int, ragged: int, over_budget: bool, asked: int,
                  unscored: int, beyond: tuple[int, int], budget: Budget, unverified: int = 0, partial: int = 0,
                  err) -> None:
    """What the user should know about the run, after the output: the same lines whether it sorted or placed."""
    if ragged:
        print(f"jsort: {ragged:,} rows have more values than the header has columns; the surplus is kept at the end "
              "of each row", file=err)
    if truncated:
        print(f"jsort: compared only the first {args.max_chars:,} characters of {truncated:,} texts; raise --max-chars",
              file=err)
    if over_budget and scale:
        print(f"jsort: stopped at the ${budget.limit:.2f} budget after {asked:,} comparisons: it does not cover another "
              "text's placement in full, and a text is placed in full or not at all; raise it with --budget, and the "
              "answers so far come back from the cache", file=err)
    elif over_budget:
        print(f"jsort: stopped asking at the ${budget.limit:.2f} budget after {asked:,} comparisons and sorted on those; "
              "raise it with --budget, and the answers so far come back from the cache", file=err)
    if unscored:
        print(f"jsort: {unscored:,} texts " + ("could not be placed and have no score" if scale else
                                               "were never compared and are listed last"), file=err)
    if partial:
        print(f"jsort: {partial:,} texts were placed on fewer comparisons than -k asked for, because a comparison failed "
              "or the run stopped while they were being placed; their scores are not the ones a full placement gives "
              "(partial in --json, NAME_partial with -o on CSV and JSONL)", file=err)
    if unverified:
        print(f"jsort: {unverified:,} of the {asked:,} answers did not say which model gave them (cache entries written "
              f"before jsort recorded it, or an API that does not name its model), so they could not be checked against "
              f"the scale's, {scale.answered_by}; --no-cache asks again", file=err)
    if sum(beyond):
        low, high = scale.span
        print(f"jsort: {sum(beyond):,} texts fell beyond the scale's anchors ({beyond[0]:,} above {_number(high, 2)}, "
              f"{beyond[1]:,} below {_number(low, 2)}); their scores are best read as bounds toward the scale", file=err)


def main(argv: list[str] | None = None, *, transport=None, out=None, err=None) -> int:
    out, err = out or sys.stdout, err or sys.stderr
    ap = parser()
    try:
        args = ap.parse_intermixed_args(argv)
    except UsageError as e:
        ap.print_usage(err)
        print(f"jsort: {e}", file=err)
        return 2
    scale = None
    if args.scale:
        try:
            scale = Scale.load(args.scale)
        except ScaleError as e:
            print(f"jsort: {e}", file=err)
            return 2
        incomplete = ["over budget"] if scale.fit["over_budget"] else []
        if scale.fit["failed"]:
            incomplete.append(f"{scale.fit['failed']:,} failed comparisons")
        if incomplete:
            print(f"jsort: {args.scale} was saved from an incomplete fit ({'; '.join(incomplete)}); "
                  "its anchors may be less well measured. For a complete fit, rebuild the scale", file=err)
        description, files = scale.description, list(args.args)
        if files and files[0] == description:
            files = files[1:]
        elif files and files[0] != "-" and not os.path.exists(files[0]):
            # The scale is its description. Another one on the command line is a mistake, never an override.
            print(f"jsort: {files[0]!r} is neither a file nor the description of {args.scale}, which is "
                  f"{description!r}; with --scale the description comes from the scale", file=err)
            return 2
        if args.descriptions:
            print("jsort: -e cannot be combined with --scale, which supplies the description", file=err)
            return 2
        args.descriptions = [description]
    elif args.descriptions:
        description, files = args.descriptions[0], args.args
    elif not args.args:
        ap.print_usage(err)
        return 2
    else:
        description, files = args.args[0], args.args[1:]
        args.descriptions = [description]
    several = len(args.descriptions) > 1
    names = args.names or ["jsort"]
    # One name for several scales is a prefix they number: jsort1, jsort2.
    args.names = [f"{names[0]}{d}" for d in range(1, len(args.descriptions) + 1)] if several and len(names) == 1 else names
    try:
        budget = budget_from_args(args)
    except JevFatal as e:
        print(f"jsort: {e}", file=err)
        return 2
    given_max_chars = args.max_chars
    if args.max_chars is None:
        args.max_chars = scale.max_chars if scale else 8000
    for valid, message in (
        (all(d.strip() for d in args.descriptions), "the description is empty"),
        (len(set(args.descriptions)) == len(args.descriptions), "two of the -e descriptions are the same"),
        (not several or args.score or args.json, "several -e need -o or --json to print their scores; only the first "
         "orders the output"),
        (not (several and args.save_scale), "--save-scale saves one scale, so it takes one description"),
        (args.per_item >= 2, "-k takes 2 or more comparisons per text; the first round alone gives every text two"),
        (args.top is None or args.top >= 1, "--top takes 1 or more"),
        (args.seed >= 0, "--seed takes 0 or more"),
        (args.max_chars > 0, "--max-chars must be greater than 0"),
        (not (args.jsonl or args.csv) or bool(args.field), "--jsonl and --csv require --field"),
        (not args.field or args.jsonl or args.csv, "--field requires --jsonl or --csv"),
        (not (args.jsonl or args.csv) or not (args.para or args.whole), "structured input cannot be combined with --para or --whole"),
        (not (args.whole and args.para), "--whole and --para cannot be combined"),
        (not args.whole or bool(files), "--whole sorts files, so it needs file names"),
        (not (args.top and args.keep_order), "--top and --keep-order cannot be combined"),
        (all(name.isidentifier() for name in args.names),
         "--name must be a plain word, since it becomes part of a column name"),
        (len(args.names) == len(args.descriptions), "give one --name for each description, or a single one to number"),
        (len(set(args.names)) == len(args.names), "two of the --name names are the same"),
        (not (args.scale and args.save_scale), "--save-scale saves the scale a run fits, and a --scale run fits none"),
        (not (args.top and args.save_scale), "--save-scale and --top cannot be combined: --top stops asking about texts "
         "that are out of the running, which leaves the far end of the scale too poorly measured to anchor anything"),
        (args.anchors is None or bool(args.save_scale), "--anchors goes with --save-scale"),
        (args.anchors is None or args.anchors >= 2, "--anchors takes 2 or more"),
        (bool(args.scale) or not args.unordered, "--unordered goes with --scale"),
        (bool(args.scale or args.save_scale) or not args.any_model, "--any-model goes with --scale or --save-scale"),
        (not (args.unordered and (args.keep_order or args.top)), "--unordered cannot be combined with --keep-order or --top"),
        (not args.save_scale or os.path.isdir(os.path.dirname(os.path.abspath(args.save_scale))),
         f"--save-scale: no directory to write {args.save_scale} in"),
    ):
        if not valid:
            print(f"jsort: {message}", file=err)
            return 2
    if scale and given_max_chars not in (None, scale.max_chars):
        print(f"jsort: the scale was built showing Jev the first {scale.max_chars:,} characters of a text; this run "
              f"shows {args.max_chars:,}", file=err)
    show_stats = stats_wanted(args, err)
    run = Run("jsort", __version__)

    def client() -> Client:
        """The scale's API and model unless others were named. Made inside the running loop, where it is closed."""
        return Client(client_for(scale, args.api, args.model), timeout=args.timeout, concurrency=args.concurrency,
                      store=not args.no_cache, budget=budget, transport=transport)

    if scale and (args.keep_order or args.unordered):
        return stream(args, scale, files, client, budget, run, show_stats, out, err)

    records, header, problems = read(files, args)
    placing = bool(scale)
    if args.csv and header and (clash := Writer(args, out, placing).clash(header)):
        print(f"jsort: the file already has a column named {clash}; choose another prefix with --name", file=err)
        return 2
    for message in problems[:MAX_ERRORS_SHOWN]:
        print(f"jsort: {message}", file=err)
    if len(problems) > MAX_ERRORS_SHOWN:
        print(f"jsort: and {len(problems) - MAX_ERRORS_SHOWN:,} more input errors", file=err)
    if args.jsonl and (clash := Writer(args, out, placing).clash(k for r in records if isinstance(r.data, dict) for k in r.data)):
        print(f"jsort: the records already have a field named {clash}; choose another prefix with --name", file=err)
        return 2
    if not records:
        if args.csv and header is not None and not args.json:
            try:
                write([], header, [Placement.unscored(0) if placing else Ranking.unscored(0)], [], args, out)     # a header with no rows is still a CSV
            except BrokenPipeError:
                pass
        return 2 if problems else 0

    images = any(r.image for r in records)
    if images and not all(r.image for r in records):
        print("jsort: a run sorts texts or images, not both; give it only image files or only text", file=err)
        return 2
    if images and (placing or args.save_scale):
        print("jsort: --scale and --save-scale do not work with images yet", file=err)
        return 2
    texts = [r.text for r in records]
    shown = [t[:args.max_chars] for t in texts]
    truncated = sum(len(t) > args.max_chars for t in texts)
    jev = None
    t0 = time.perf_counter()

    def progress(done: int, total: int) -> None:
        if show_stats and err.isatty():
            print(f"\rjsort: {done:,} of {total:,} texts placed" if placing else
                  f"\rjsort: {done:,} of about {total:,} comparisons", end="", file=err, flush=True)

    if placing:
        anchored = {a.text for a in scale.anchors}
        if not any(t.strip() and t not in anchored for t in shown):
            work = None       # nothing to ask, so no key is needed either: an anchor's score is in the file
        else:
            async def work() -> list[Ranking]:
                nonlocal jev
                jev = client()
                try:
                    return [await aplace(texts, scale, jev, per_item=args.per_item, seed=args.seed,
                                         max_chars=args.max_chars, concurrency=args.concurrency,
                                         any_model=args.any_model, progress=progress)]
                finally:
                    await jev.close()
    elif len({t for t in shown if t.strip()}) < 2:
        work = None           # nothing to compare, so no key is needed either
    else:
        try:
            jev = runtime_from_args(args, PROVIDERS, budget=budget, transport=transport)
        except JevFatal as e:
            print(f"jsort: {e}", file=err)
            return 2

        async def work() -> list[Ranking]:
            try:
                return await arank_all(texts, args.descriptions, jev, per_item=args.per_item, top=args.top,
                                       lowest=args.reverse, seed=args.seed, max_chars=args.max_chars,
                                       concurrency=args.concurrency, progress=progress, images=images)
            finally:
                await jev.close()

    if work is None and placing:
        known = {a.text: a for a in scale.anchors}
        rankings = [collect([(known[t].score, known[t].se, known[t].comparisons, 0, False) if t in known
                           else (math.nan, math.nan, 0, 0, False) for t in shown], scale)]
    elif work is None:
        rankings = [Ranking.unscored(len(texts)) for _ in args.descriptions]
    else:
        try:
            rankings = asyncio.run(work())
        except (JevFatal, ScaleError) as e:     # no key for the scale's API, or a model the scale was not built with
            print(f"jsort: {e}", file=err)
            return 2
        except KeyboardInterrupt:
            print(f"\njsort: interrupted; {jev.meter.summary()}" if jev else "\njsort: interrupted", file=err)
            return 130
        if show_stats and err.isatty():
            print("\r\033[K", end="", file=err)

    ranking = rankings[0]     # its order is the output's; what the run asked and spent is the same for all of them
    verb = "placed" if placing else "sorted"
    if ranking.fatal:
        print(f"jsort: {ranking.fatal}", file=err)
        if not ranking.asked or (placing and ranking.model_refused):
            return 2
        # Answers that were paid for before the API refused are still worth a sort.
        print(f"jsort: {verb} on the {ranking.asked:,} comparisons answered before that", file=err)
    for message in ranking.errors[:MAX_ERRORS_SHOWN]:
        print(f"jsort: a comparison failed: {message}", file=err)
    if len(ranking.errors) > MAX_ERRORS_SHOWN:
        print(f"jsort: and {len(ranking.errors) - MAX_ERRORS_SHOWN:,} more failed comparisons", file=err)

    saved = None
    if args.save_scale:
        try:
            saved = ranking.scale(args.anchors or DEFAULT_ANCHORS, field=args.field, any_model=args.any_model,
                                  unit="whole" if args.whole else "para" if args.para else "field" if args.field else "line")
            saved.save(args.save_scale)
        except (ScaleError, OSError) as e:
            saved = None
            print(f"jsort: {args.save_scale} was not written: {getattr(e, 'strerror', None) or e}", file=err)

    order = list(range(len(records))) if args.keep_order else ranking.order(args.reverse)
    if args.top:
        if jev is not None or placing:   # failed comparisons are unranked; a singleton or all-identical input is already ordered
            order = [i for i in order if not math.isnan(ranking.score[i])]
        else:
            order = [i for i in order if shown[i].strip()]
        order = order[:args.top]
    try:
        write(records, header, rankings, order, args, out)
    except BrokenPipeError:
        pass

    unscored = sum(math.isnan(s) and bool(t.strip()) for s, t in zip(ranking.score, texts))
    beyond = (int((ranking.beyond > 0).sum()), int((ranking.beyond < 0).sum())) if placing else (0, 0)
    closing_notes(args, scale, truncated=truncated, ragged=sum(1 for r in records if r.data.get(None)) if args.csv else 0,
                  over_budget=ranking.over_budget, asked=ranking.asked,
                  unscored=unscored if jev is not None or placing else 0, beyond=beyond, budget=budget,
                  unverified=ranking.unverified if placing else 0,
                  partial=int(ranking.partial.sum()) if placing else 0, err=err)
    for text, r in zip(args.descriptions, rankings):
        if r.reliability is None or r.reliability >= SHAKY:
            continue
        on = f" on {text!r}" if several else ""
        print(f"jsort: reliability {r.reliability:.2f}{on}: two halves of the comparisons give different orders. "
              "Raise -k, or reword the description so that any two of these texts can be compared on it", file=err)
    if saved is not None and saved.fit["eligible"] < saved.fit["texts"]:
        print(f"jsort: the run stopped early, so only {saved.fit['eligible']:,} of the {saved.fit['texts']:,} texts had the "
              f"{saved.fit['anchor_min_comparisons']} comparisons an anchor needs; the scale in {args.save_scale} is anchored "
              "on those, and ends where they end. Raise --budget and sort again for a scale of the whole run", file=err)
    if saved is not None and show_stats:
        print(f"jsort: saved {len(saved.anchors):,} anchors from {_number(saved.span[0], 2)} to "
              f"{_number(saved.span[1], 2)} in {args.save_scale}", file=err)
    if jev is not None:
        record(run, jev, args, args.descriptions if several else description, err)
    if show_stats and jev is not None:
        line = (f"{len(records):,} texts placed against {len(scale.anchors):,} anchors, {ranking.asked:,} comparisons"
                if placing else summary(records, rankings))
        print(f"jsort: {line}; {stats_line(jev, time.perf_counter() - t0)}", file=err)
    failed = problems or ranking.errors or ranking.over_budget or ranking.fatal or (args.save_scale and saved is None)
    return 2 if failed else 0


def record(run: Run, jev: Client, args, description: str | list[str], err) -> None:
    """The run's record: warnings a person should see, and the file --record asked for."""
    kept = run.record(jev, fields={"description": description, "per_item": args.per_item, "seed": args.seed,
                                   "max_chars": args.max_chars, "top": args.top, "scale": args.scale})
    for warning in run_warnings(kept):
        print(f"jsort: {warning}", file=err)
    if args.record:
        with open(args.record, "w", encoding="utf-8") as f:
            json.dump(kept, f, ensure_ascii=False, indent=2)


def stream(args, scale: Scale, files: list[str], client, budget: Budget, run: Run, show_stats: bool,
           out, err) -> int:
    """--scale with --keep-order or --unordered: read as the input arrives and print each text once it is placed.

    A placed text's score owes nothing to the rest of the input, so nothing has to wait for the end of it. The
    runtime's stream reads on a thread and keeps -j texts in hand; with ordered output a slot stays taken until
    its text has printed, so a slow first text cannot let the rest run ahead.
    """
    writer = Writer(args, out, placing=True)
    known = {a.text: a for a in scale.anchors}
    s = {"seen": 0, "problems": 0, "fatal": None, "truncated": 0, "ragged": 0,
         "unscored": 0, "above": 0, "below": 0, "partial": 0, "jev": None, "placer": None}
    t0 = time.perf_counter()

    def complain(message: str) -> None:
        s["problems"] += 1
        if s["problems"] <= MAX_ERRORS_SHOWN:
            print(f"jsort: {message}", file=err)

    def emit(rec: Record, score: float, se: float, n: int, beyond: int, partial: bool) -> bool:
        """Print a placed text; True when the reader has gone."""
        s["seen"] += 1
        if partial:
            s["partial"] += 1
            if s["partial"] <= MAX_ERRORS_SHOWN:
                print(f"jsort: {rec.file}:{rec.lineno}: placed on {n:,} comparisons, fewer than -k asked for; its score "
                      "is not the one a full placement gives", file=err)
        s["unscored"] += math.isnan(score) and bool(rec.text[:args.max_chars].strip())
        if beyond:
            s["above" if beyond > 0 else "below"] += 1
            if s["above"] + s["below"] <= MAX_ERRORS_SHOWN:   # a live stream has no end at which to say so
                low, high = scale.span
                print(f"jsort: {rec.file}:{rec.lineno}: " + (f"above every anchor (the highest is {_number(high, 2)})"
                      if beyond > 0 else f"below every anchor (the lowest is {_number(low, 2)})")
                      + f"; its score of {_number(score, 2)} is best read as a bound toward the scale", file=err)
        try:
            writer.text(rec, None, score, se, n, beyond, partial)
            out.flush()
        except BrokenPipeError:
            return True
        return False

    async def judge(item):
        if isinstance(item, (str, list)):   # a problem, or a CSV header, reported in its place
            return item
        s["truncated"] += len(item.text) > args.max_chars
        shown = item.text[:args.max_chars]
        if shown in known:              # an anchor's score is in the file
            return known[shown].score, known[shown].se, known[shown].comparisons, 0, False
        if not shown.strip():
            return math.nan, math.nan, 0, 0, False
        if s["placer"] is None:         # the first text worth asking about is what needs a key
            s["jev"] = s["jev"] or client()
            s["placer"] = Placer(scale, s["jev"], per_item=args.per_item, seed=args.seed,
                                 max_chars=args.max_chars, concurrency=args.concurrency, any_model=args.any_model)
        placed = await s["placer"].place(item.text)
        if s["placer"].fatal:   # a bad key or another model: stop at once, ahead of the texts waiting to print
            raise JevFatal(s["placer"].fatal)
        return placed

    async def go() -> None:
        texts = ordered_map(lambda stop: read_records(files, args, stop), judge, concurrency=args.concurrency,
                            ordered=not args.unordered, urgent=(JevFatal, ScaleError))
        try:
            async with texts as results:
                async for outcome in results:
                    item, value, error = outcome.item, outcome.value, outcome.error
                    if item is None:
                        complain(f"input reader: {type(error).__name__}: {error}")
                        break
                    if isinstance(error, (JevFatal, ScaleError)):
                        s["fatal"] = s["fatal"] or str(error)
                        break
                    if error is not None:
                        complain(f"{item.file}:{item.lineno}: {type(error).__name__}: {error}")
                        continue
                    if isinstance(value, str):
                        complain(value)
                        continue
                    if isinstance(value, list):
                        if clash := writer.clash(value):
                            s["fatal"] = f"the file already has a column named {clash}; choose another prefix with --name"
                            break
                        try:
                            writer.start(value)
                            out.flush()
                        except BrokenPipeError:   # the header is output too: a reader that has gone ends the run
                            break
                        continue
                    if args.jsonl and isinstance(item.data, dict) and (clash := writer.clash(item.data)):
                        s["fatal"] = f"the records already have a field named {clash}; choose another prefix with --name"
                        break
                    s["ragged"] += bool(args.csv and item.data.get(None))
                    if emit(item, *value):
                        break
                    placer = s["placer"]
                    if placer is not None and placer.fatal:
                        s["fatal"] = s["fatal"] or placer.fatal
                        break
                    if placer is not None and placer.over_budget:
                        # At the budget the texts in hand are placed on what they have and printed; nothing new is read.
                        texts.finish()
        finally:
            if s["jev"] is not None:
                await s["jev"].close()

    try:
        asyncio.run(go())
    except KeyboardInterrupt:
        print(f"\njsort: interrupted; {s['jev'].meter.summary()}" if s["jev"] else "\njsort: interrupted", file=err)
        return 130

    placer = s["placer"]
    if s["problems"] > MAX_ERRORS_SHOWN:
        print(f"jsort: and {s['problems'] - MAX_ERRORS_SHOWN:,} more input errors", file=err)
    if s["fatal"]:
        print(f"jsort: {s['fatal']}", file=err)
    errors = placer.errors if placer else []
    for message in errors[:MAX_ERRORS_SHOWN]:
        print(f"jsort: a comparison failed: {message}", file=err)
    if len(errors) > MAX_ERRORS_SHOWN:
        print(f"jsort: and {len(errors) - MAX_ERRORS_SHOWN:,} more failed comparisons", file=err)
    closing_notes(args, scale, truncated=s["truncated"], ragged=s["ragged"], over_budget=bool(placer and placer.over_budget),
                  asked=placer.asked if placer else 0, unscored=s["unscored"], beyond=(s["above"], s["below"]),
                  budget=budget, unverified=placer.unverified if placer else 0, partial=s["partial"], err=err)
    if s["jev"] is not None:
        record(run, s["jev"], args, scale.description, err)
    if show_stats and placer is not None:
        print(f"jsort: {s['seen']:,} texts placed against {len(scale.anchors):,} anchors, {placer.asked:,} comparisons; "
              f"{stats_line(s['jev'], time.perf_counter() - t0)}", file=err)
    return 2 if s["problems"] or s["fatal"] or errors or (placer and placer.over_budget) else 0


def cli() -> None:
    code = main()
    try:
        sys.stdout.flush()
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    sys.stderr.flush()
    sys.exit(code)


if __name__ == "__main__":
    cli()
