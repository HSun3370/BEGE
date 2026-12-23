"""Terminal and notebook summaries for models and results.

``print(result.summary())`` gives a fixed-width text report, with the model
written in Unicode mathematics. In Jupyter the same summary displays as
HTML, with the equations typeset by MathJax.
"""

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
