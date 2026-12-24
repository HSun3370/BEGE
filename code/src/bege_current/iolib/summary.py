"""Terminal and notebook summaries for models and results.

``print(result.summary())`` gives a fixed-width text report, with the model
written in Unicode mathematics. In Jupyter the same summary displays as
HTML, with the equations typeset by MathJax.
"""

import re
import textwrap
import unicodedata
from dataclasses import dataclass, field
from html import escape

import numpy as np
import pandas as pd

_STYLE = """<style>
.bege-summary{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;max-width:100%;overflow-x:auto;line-height:1.45;color:inherit}
.bege-summary h2{font-size:1.15rem;font-weight:650;margin:.2rem 0 .7rem}
.bege-summary h3{font-size:.78rem;font-weight:650;letter-spacing:.06em;text-transform:uppercase;opacity:.75;margin:1.1rem 0 .35rem}
.bege-summary table{border-collapse:collapse;margin:.2rem 0 .4rem;width:100%;font-variant-numeric:tabular-nums}
.bege-summary th,.bege-summary td{padding:.28rem .6rem;text-align:right;border-bottom:1px solid #8a9a9a33;white-space:nowrap}
.bege-summary th:first-child,.bege-summary td:first-child{text-align:left}
.bege-summary td.bege-term{text-align:left;opacity:.8}
.bege-summary thead th{border-bottom:1px solid #8a9a9a99;font-weight:600}
.bege-summary table.bege-stats td{border-bottom:1px solid #8a9a9a22}
.bege-summary table.bege-stats td:nth-child(odd){text-align:left;opacity:.8}
.bege-summary table.bege-stats td:nth-child(3){padding-left:2rem}
.bege-spec{display:grid;grid-template-columns:max-content 1fr;gap:.35rem 1.2rem;align-items:center;margin:.3rem 0 .5rem}
.bege-spec .bege-spec-label{font-size:.82rem;opacity:.75}
.bege-spec .math{overflow-x:auto}
.bege-summary ol{font-size:.85rem;margin:.3rem 0;padding-left:1.4rem}
.bege-summary p.bege-note{font-size:.85rem;opacity:.8;margin:.3rem 0}
</style>"""


def display_width(text):
    """Monospace width, ignoring combining marks such as the bar in p̄."""
    return sum(0 if unicodedata.combining(c) else 1 for c in str(text))


def _ljust(text, width):
    return str(text) + " " * max(width - display_width(text), 0)


def _rjust(text, width):
    return " " * max(width - display_width(text), 0) + str(text)


def format_number(x, digits=4):
    """Fixed decimals, or scientific notation for very small or large values."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not np.isfinite(x):
        return "—"
    if x != 0 and (abs(x) < 10**-digits or abs(x) >= 1e6):
        return f"{x:.{digits - 1}e}"
    return f"{x:.{digits}f}"


def format_pvalue(x):
    """Three decimals, as statsmodels prints p-values (0.000 means below 0.0005)."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    return f"{x:.3f}" if np.isfinite(x) else "—"


def _row_format(values):
    """Choose decimals so that each row of a moment table keeps 4 digits."""
    finite = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    m = float(np.max(np.abs(finite))) if finite.size else 0.0
    if m == 0:
        decimals = 3
    elif m >= 1000:
        decimals = 1
    elif m >= 1:
        decimals = 3
    else:
        decimals = min(8, 3 - int(np.floor(np.log10(m))))
    return lambda v: "—" if not np.isfinite(v) else f"{v:.{decimals}f}"


@dataclass(repr=False)
class ModelSpecification:
    """A model written out as equations, for terminals and notebooks.

    ``rows`` holds (label, Unicode, LaTeX) triples. ``print`` shows the
    Unicode form; Jupyter and the documentation typeset the LaTeX form.
    """

    title: str
    rows: list

    def lines(self):
        width = max((display_width(r[0]) for r in self.rows), default=0) + 3
        return [_ljust(label, width) + text for label, text, _ in self.rows]

    def __str__(self):
        return "\n".join(self.lines())

    __repr__ = __str__

    def as_latex(self):
        body = r" \\[3pt] ".join(
            (rf"\text{{{label}}}" if label else "") + rf" & \displaystyle {latex}"
            for label, _, latex in self.rows
        )
        return r"\begin{array}{ll} " + body + r" \end{array}"

    def _repr_latex_(self):
        return "$$" + self.as_latex() + "$$"

    def html_rows(self):
        cells = []
        for label, _, latex in self.rows:
            cells.append(
                f'<div class="bege-spec-label">{escape(label)}</div>'
                f'<div><span class="math notranslate nohighlight">\\(\\displaystyle '
                f"{escape(latex, quote=False)}\\)</span></div>"
            )
        return '<div class="bege-spec">' + "".join(cells) + "</div>"

    def as_html(self, note=None):
        extra = f'<p class="bege-note">{escape(note)}</p>' if note else ""
        return (
            _STYLE
            + '<section class="bege-summary"><h2>'
            + escape(self.title)
            + "</h2>"
            + self.html_rows()
            + extra
            + "</section>"
        )

    def _repr_html_(self):
        return self.as_html()


@dataclass(repr=False)
class ResultSummary:
    """A result summary printable in a terminal and displayable in a notebook.

    The sections follow one order: the model specification, parameter
    estimates by component, estimation statistics, the distribution of the
    conditional moments over the sample, and notes.
    """

    title: str
    statistics: dict
    parameters: pd.DataFrame
    notes: list
    specification: ModelSpecification | None = None
    groups: list | None = None
    moments: pd.DataFrame | None = None
    terms: dict = field(default_factory=dict)
    symbols: dict = field(default_factory=dict)

    # Parameters are labeled by the symbols of the printed specification.
    # ``symbols`` and ``terms`` map a parameter name to a (Unicode, LaTeX)
    # pair; a term may also be plain text.

    def _symbol(self, name):
        pair = self.symbols.get(str(name))
        return pair[0] if pair else str(name)

    def _term(self, name):
        term = self.terms.get(str(name), "")
        return term[0] if isinstance(term, tuple) else str(term)

    @staticmethod
    def _math(pair):
        return (
            '<span class="math notranslate nohighlight">\\('
            + escape(pair[1], quote=False)
            + "\\)</span>"
        )

    # -- Text ---------------------------------------------------------------

    def _parameter_lines(self, frame):
        names = [self._symbol(i) for i in frame.index]
        terms = [self._term(i) for i in frame.index]
        name_w = max([display_width(n) for n in names] + [4])
        term_w = max([display_width(t) for t in terms] + [0])
        heads = ["coef", "std err", "z", "P>|z|", "[0.025", "0.975]"]
        cols = []
        for _, row in frame.iterrows():
            cols.append(
                [
                    format_number(row["Estimate"]),
                    format_number(row["Std. error"]),
                    format_number(row["z"], 3),
                    format_pvalue(row["p-value"]),
                    format_number(row["Lower 95%"]),
                    format_number(row["Upper 95%"]),
                ]
            )
        minimum = (10, 10, 8, 7, 10, 10)
        widths = [
            max(
                [display_width(h), minimum[i] - 2] + [display_width(c[i]) for c in cols]
            )
            + 2
            for i, h in enumerate(heads)
        ]
        lead = name_w + (term_w + 2 if term_w else 0)
        lines = [" " * lead + "".join(_rjust(h, w) for h, w in zip(heads, widths))]
        for name, term, values in zip(names, terms, cols):
            label = _ljust(name, name_w) + (
                "  " + _ljust(term, term_w) if term_w else ""
            )
            lines.append(label + "".join(_rjust(v, w) for v, w in zip(values, widths)))
        return lines

    def _statistics_lines(self, width):
        items = [(str(k), str(v)) for k, v in self.statistics.items()]
        half = (len(items) + 1) // 2
        left, right = items[:half], items[half:]
        column = (width - 3) // 2
        lines = []
        for i in range(half):
            cells = []
            for side in (left, right):
                if i < len(side):
                    key, value = side[i]
                    gap = column - display_width(key) - 1 - display_width(value)
                    cells.append(key + ":" + " " * max(gap, 1) + value)
                else:
                    cells.append("")
            lines.append(_ljust(cells[0], column) + "   " + cells[1])
        return lines

    def _moment_lines(self):
        frame = self.moments
        label_w = max(display_width(str(i)) for i in frame.index) + 2
        rows = []
        for label, values in frame.iterrows():
            fmt = _row_format(values.to_numpy(dtype=float))
            rows.append((str(label), [fmt(v) for v in values]))
        widths = [
            max([display_width(str(c))] + [display_width(r[1][j]) for r in rows]) + 2
            for j, c in enumerate(frame.columns)
        ]
        lines = [
            " " * label_w + "".join(_rjust(c, w) for c, w in zip(frame.columns, widths))
        ]
        for label, values in rows:
            lines.append(
                _ljust(label, label_w)
                + "".join(_rjust(v, w) for v, w in zip(values, widths))
            )
        return lines

    def as_text(self):
        groups = self.groups or [("Parameter estimates", self.parameters)]
        blocks = []
        if self.specification is not None:
            blocks.append(("Model specification", self.specification.lines()))
        for title, frame in groups:
            if len(frame):
                blocks.append((title, self._parameter_lines(frame)))
        moment_lines = self._moment_lines() if self.moments is not None else None
        content = [line for _, lines in blocks for line in lines]
        if moment_lines:
            content += moment_lines
        width = max([78] + [display_width(line) for line in content])
        blocks.append(("Estimation", self._statistics_lines(width)))
        if moment_lines:
            blocks.append(("Conditional moments over the sample", moment_lines))
        heavy, light = "=" * width, "-" * width
        out = [
            heavy,
            _ljust(
                " " * max((width - display_width(self.title)) // 2, 0) + self.title,
                width,
            ),
            heavy,
        ]
        for title, lines in blocks:
            out += [title, light, *lines, heavy]
        if self.notes:
            out.append("Notes:")
            for i, note in enumerate(self.notes, 1):
                out += textwrap.wrap(
                    f"[{i}] {note}", width, subsequent_indent=" " * (len(str(i)) + 3)
                )
        return "\n".join(line.rstrip() for line in out)

    def __str__(self):
        return self.as_text()

    __repr__ = __str__

    # -- HTML ---------------------------------------------------------------

    def _parameter_html(self, frame, term_head="Variable"):
        has_terms = any(self._term(n) for n in frame.index)
        heads = [
            "",
            *([term_head] if has_terms else []),
            "coef",
            "std err",
            "z",
            "P>|z|",
            "[0.025",
            "0.975]",
        ]
        rows = []
        for name, row in frame.iterrows():
            pair = self.symbols.get(str(name))
            label = self._math(pair) if pair else escape(str(name))
            cells = [f'<td class="bege-symbol">{label}</td>']
            if has_terms:
                term = self.terms.get(str(name), "")
                text = self._math(term) if isinstance(term, tuple) else escape(term)
                cells.append(f'<td class="bege-term">{text}</td>')
            cells += [
                f"<td>{escape(v)}</td>"
                for v in (
                    format_number(row["Estimate"]),
                    format_number(row["Std. error"]),
                    format_number(row["z"], 3),
                    format_pvalue(row["p-value"]),
                    format_number(row["Lower 95%"]),
                    format_number(row["Upper 95%"]),
                )
            ]
            rows.append("<tr>" + "".join(cells) + "</tr>")
        head = "".join(f"<th>{escape(h)}</th>" for h in heads)
        return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"

    def _statistics_html(self):
        items = list(self.statistics.items())
        half = (len(items) + 1) // 2
        left, right = items[:half], items[half:]
        rows = []
        for i in range(half):
            cells = []
            for side in (left, right):
                if i < len(side):
                    k, v = side[i]
                    cells.append(f"<td>{escape(str(k))}</td><td>{escape(str(v))}</td>")
                else:
                    cells.append("<td></td><td></td>")
            rows.append("<tr>" + "".join(cells) + "</tr>")
        return '<table class="bege-stats"><tbody>' + "".join(rows) + "</tbody></table>"

    def _moments_html(self):
        frame = self.moments
        head = "<th></th>" + "".join(
            f"<th>{escape(str(c))}</th>" for c in frame.columns
        )
        rows = []
        for label, values in frame.iterrows():
            fmt = _row_format(values.to_numpy(dtype=float))
            rows.append(
                f"<tr><td>{escape(str(label))}</td>"
                + "".join(f"<td>{escape(fmt(v))}</td>" for v in values)
                + "</tr>"
            )
        return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"

    def as_html(self):
        parts = [
            _STYLE,
            '<section class="bege-summary">',
            f"<h2>{escape(self.title)}</h2>",
        ]
        if self.specification is not None:
            parts += ["<h3>Model specification</h3>", self.specification.html_rows()]
        for title, frame in self.groups or [("Parameter estimates", self.parameters)]:
            if len(frame):
                head = "Variable" if title == "Mean model" else "Description"
                parts += [
                    f"<h3>{escape(title)}</h3>",
                    self._parameter_html(frame, head),
                ]
        parts += ["<h3>Estimation</h3>", self._statistics_html()]
        if self.moments is not None:
            parts += [
                "<h3>Conditional moments over the sample</h3>",
                self._moments_html(),
            ]
        if self.notes:
            parts.append(
                "<h3>Notes</h3><ol>"
                + "".join(f"<li>{escape(n)}</li>" for n in self.notes)
                + "</ol>"
            )
        parts.append("</section>")
        return "".join(parts)

    def _repr_html_(self):
        return self.as_html()


_COMPARE_STYLE = """<style>
.bege-compare{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;max-width:100%;overflow-x:auto;color:inherit;line-height:1.35}
.bege-compare table{border-collapse:collapse;border-top:1.5px solid currentColor;border-bottom:1.5px solid currentColor;font-variant-numeric:tabular-nums lining-nums;margin:.2rem 0 .3rem}
.bege-compare caption{caption-side:top;text-align:left;font-weight:600;padding:0 0 .45rem}
.bege-compare th,.bege-compare td{padding:.1rem .75rem;text-align:right;white-space:nowrap;border:0;vertical-align:baseline}
.bege-compare thead th{border-bottom:1px solid #8a9a9a;font-weight:600;padding:.4rem .75rem .3rem}
.bege-compare thead th:first-child,.bege-compare td.bege-symbol,.bege-compare td.bege-term{text-align:left}
.bege-compare td.bege-term{opacity:.72;padding-left:0}
.bege-compare tr.bege-group td{text-align:left;font-style:italic;font-weight:600;opacity:.75;padding:.65rem .75rem .12rem}
.bege-compare tr.bege-se td{font-size:.86em;opacity:.68;padding-bottom:.32rem}
.bege-compare tr.bege-first-stat td{border-top:1px solid #8a9a9a;padding-top:.35rem}
.bege-compare tr.bege-stat td:first-child{text-align:left}
.bege-compare tr:last-child td{padding-bottom:.35rem}
.bege-compare p.bege-note{font-size:.8em;opacity:.75;margin:.3rem 0 0;white-space:normal;max-width:46rem}
</style>"""

_LATEX_ESCAPES = {
    "&": r"\&",
    "%": r"\%",
    "#": r"\#",
    "_": r"\_",
    "≤": r"$\leq$",
    "≥": r"$\geq$",
    "²": r"$^2$",
    "−": "$-$",
}


_DATED = re.compile(r"([A-Za-z])ₜ")


def _latex_text(text):
    text = "".join(_LATEX_ESCAPES.get(c, c) for c in str(text))
    return _DATED.sub(r"$\1_t$", text)


def _title_html(text):
    """Escape a heading and typeset dated symbols such as pₜ."""
    return _DATED.sub(
        r'<span class="math notranslate nohighlight">\(\1_t\)</span>',
        escape(str(text)),
    )


@dataclass
class EstimatesTable:
    """Estimates of several models side by side, standard errors below.

    The layout of a regression table in a journal: one column per model,
    parameters grouped by component, each estimate with its standard error
    in parentheses on the line below, and the fit statistics at the foot.
    ``print(table)`` gives text, a notebook shows HTML, ``as_latex()``
    gives a booktabs table for a paper. The numbers are in ``estimates``,
    ``std_errors`` and ``statistics``.
    """

    estimates: pd.DataFrame
    std_errors: pd.DataFrame
    statistics: pd.DataFrame
    groups: list
    symbols: dict = field(default_factory=dict)
    descriptions: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    title: str | None = None
    digits: int = 3
    show_descriptions: bool = True

    # Which statistic is best: the highest log likelihood, the lowest criteria.
    _BEST = {"Log likelihood": "max", "AIC": "min", "BIC": "min", "HQIC": "min"}
    _INTEGER = ("Parameters", "Observations")

    def _number(self, x, minus="-"):
        if x is None or not np.isfinite(x):
            return ""
        x = float(x)
        text = f"{x:.{self.digits - 1}e}" if abs(x) >= 1e5 else f"{x:.{self.digits}f}"
        if float(text) == 0:
            text = text.lstrip("-")
        return text.replace("-", minus)

    def _cells(self, name, minus="-", dash="—"):
        """Formatted estimate and standard-error cells of one parameter."""
        estimates, errors = [], []
        for model in self.estimates.columns:
            value = self.estimates.at[name, model]
            if not np.isfinite(value):
                estimates.append("")
                errors.append("")
                continue
            estimates.append(self._number(value, minus))
            se = self.std_errors.at[name, model]
            errors.append(
                f"({self._number(se, minus)})" if np.isfinite(se) else f"({dash})"
            )
        return estimates, errors

    def _statistic(self, row, value, minus="-"):
        if not np.isfinite(value):
            return ""
        if row in self._INTEGER:
            return f"{int(round(value)):d}"
        return self._number(value, minus)

    def _best(self, row):
        rule = self._BEST.get(row)
        values = self.statistics.loc[row]
        if rule is None or values.isna().all() or len(values) < 2:
            return None
        return values.idxmax() if rule == "max" else values.idxmin()

    def _symbol(self, name):
        pair = self.symbols.get(str(name))
        return pair[0] if pair else str(name)

    def _description(self, name):
        term = self.descriptions.get(str(name), "")
        return term[0] if isinstance(term, tuple) else str(term)

    # -- Text ---------------------------------------------------------------

    def as_text(self):
        models = [str(m) for m in self.estimates.columns]
        rows = []  # (label, cells, kind)
        for title, names in self.groups:
            rows.append((title, None, "group"))
            for name in names:
                estimates, errors = self._cells(name)
                label = self._symbol(name)
                if self.show_descriptions and self._description(name):
                    label = (label, self._description(name))
                rows.append((label, estimates, "estimate"))
                rows.append(("", errors, "se"))
        stats = [
            (row, [self._statistic(row, v) for v in self.statistics.loc[row]], "stat")
            for row in self.statistics.index
        ]
        symbol_w = max(
            [
                display_width(r[0][0] if isinstance(r[0], tuple) else r[0])
                for r in rows
                if r[2] == "estimate"
            ]
            + [1]
        )
        labels = []
        for label, _, kind in rows + stats:
            if isinstance(label, tuple):
                labels.append("  " + _ljust(label[0], symbol_w) + "  " + label[1])
            elif kind in ("estimate", "se"):
                labels.append("  " + label)
            else:
                labels.append(label)
        label_w = max(display_width(x) for x in labels) + 2
        widths = [
            max(
                [display_width(m)]
                + [display_width(c[j]) for _, c, _ in rows + stats if c]
            )
            + 2
            for j, m in enumerate(models)
        ]
        width = label_w + sum(widths)
        out = []
        if self.title:
            out.append(self.title)
        out += [
            "=" * width,
            " " * label_w + "".join(_rjust(m, w) for m, w in zip(models, widths)),
            "-" * width,
        ]
        for (label, cells, kind), text in zip(rows + stats, labels):
            if kind == "stat" and label == self.statistics.index[0]:
                out.append("-" * width)
            line = _ljust(text, label_w)
            if cells:
                line += "".join(_rjust(c, w) for c, w in zip(cells, widths))
            out.append(line.rstrip())
        out.append("=" * width)
        for note in self.notes:
            if not note.startswith("Bold"):  # text has no bold type
                out += textwrap.wrap(note, width)
        return "\n".join(out)

    def __str__(self):
        return self.as_text()

    __repr__ = __str__

    # -- HTML ---------------------------------------------------------------

    def as_html(self):
        models = list(self.estimates.columns)
        show = self.show_descriptions and any(
            self._description(n) for _, names in self.groups for n in names
        )
        lead = 2 if show else 1
        span = lead + len(models)
        head = (
            "<th></th>"
            + ("<th></th>" if show else "")
            + "".join(f"<th>{escape(str(m))}</th>" for m in models)
        )
        body = []
        for title, names in self.groups:
            body.append(
                f'<tr class="bege-group"><td colspan="{span}">{_title_html(title)}</td></tr>'
            )
            for name in names:
                estimates, errors = self._cells(name, minus="\u2212")
                pair = self.symbols.get(str(name))
                symbol = ResultSummary._math(pair) if pair else escape(str(name))
                cells = [f'<td class="bege-symbol">{symbol}</td>']
                if show:
                    term = self.descriptions.get(str(name), "")
                    text = (
                        ResultSummary._math(term)
                        if isinstance(term, tuple)
                        else escape(term)
                    )
                    cells.append(f'<td class="bege-term">{text}</td>')
                body.append(
                    '<tr class="bege-estimate">'
                    + "".join(cells)
                    + "".join(f"<td>{escape(c)}</td>" for c in estimates)
                    + "</tr>"
                )
                body.append(
                    '<tr class="bege-se">'
                    + "<td></td>" * lead
                    + "".join(f"<td>{escape(c)}</td>" for c in errors)
                    + "</tr>"
                )
        for i, row in enumerate(self.statistics.index):
            best = self._best(row)
            cells = []
            for model, value in self.statistics.loc[row].items():
                text = escape(self._statistic(row, value, minus="\u2212"))
                cells.append(
                    f"<td><strong>{text}</strong></td>"
                    if model == best
                    else f"<td>{text}</td>"
                )
            css = "bege-stat bege-first-stat" if i == 0 else "bege-stat"
            body.append(
                f'<tr class="{css}"><td colspan="{lead}">{escape(str(row))}</td>'
                + "".join(cells)
                + "</tr>"
            )
        caption = f"<caption>{escape(self.title)}</caption>" if self.title else ""
        notes = "".join(f'<p class="bege-note">{escape(n)}</p>' for n in self.notes)
        return (
            _COMPARE_STYLE
            + '<div class="bege-compare"><table>'
            + caption
            + f"<thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"
            + notes
            + "</div>"
        )

    def _repr_html_(self):
        return self.as_html()

    # -- LaTeX --------------------------------------------------------------

    def as_latex(self, descriptions=False):
        """A booktabs table (``\\usepackage{booktabs}``) for a paper."""
        models = list(self.estimates.columns)
        show = descriptions and any(
            self._description(n) for _, names in self.groups for n in names
        )
        lead = 2 if show else 1
        span = lead + len(models)
        spec = "l" * lead + "r" * len(models)
        lines = [rf"\begin{{tabular}}{{{spec}}}", r"\toprule"]
        lines.append(" & " * lead + " & ".join(_latex_text(m) for m in models) + r" \\")
        for title, names in self.groups:
            lines.append(r"\midrule")
            lines.append(
                rf"\multicolumn{{{span}}}{{l}}{{\textit{{{_latex_text(title)}}}}} \\"
            )
            for name in names:
                estimates, errors = self._cells(name, minus="$-$", dash="--")
                pair = self.symbols.get(str(name))
                label = f"${pair[1]}$" if pair else _latex_text(name)
                cells = [label]
                if show:
                    term = self.descriptions.get(str(name), "")
                    cells.append(
                        f"${term[1]}$" if isinstance(term, tuple) else _latex_text(term)
                    )
                lines.append(" & ".join(cells + estimates) + r" \\")
                lines.append(" & " * lead + " & ".join(errors) + r" \\")
        lines.append(r"\midrule")
        for row in self.statistics.index:
            best = self._best(row)
            cells = []
            for model, value in self.statistics.loc[row].items():
                text = self._statistic(row, value, minus="$-$")
                cells.append(rf"\textbf{{{text}}}" if model == best and text else text)
            first = (
                rf"\multicolumn{{{lead}}}{{l}}{{{_latex_text(row)}}}"
                if lead > 1
                else _latex_text(row)
            )
            lines.append(" & ".join([first] + cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        return "\n".join(lines)
