"""Render parameter and variable names as Unicode or LaTeX mathematics."""

import re

_SUBSCRIPT = dict(
    zip(
        "0123456789+-=()aehijklmnoprstuvx",
        "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ",
    )
)
_SUPERSCRIPT = dict(zip("0123456789+-=()in", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁱⁿ"))
GREEK = {
    "alpha": ("α", r"\alpha"),
    "beta": ("β", r"\beta"),
    "gamma": ("γ", r"\gamma"),
    "delta": ("δ", r"\delta"),
    "epsilon": ("ε", r"\varepsilon"),
    "zeta": ("ζ", r"\zeta"),
    "eta": ("η", r"\eta"),
    "theta": ("θ", r"\theta"),
    "kappa": ("κ", r"\kappa"),
    "lambda": ("λ", r"\lambda"),
    "lam": ("λ", r"\lambda"),
    "mu": ("μ", r"\mu"),
    "nu": ("ν", r"\nu"),
    "xi": ("ξ", r"\xi"),
    "pi": ("π", r"\pi"),
    "rho": ("ρ", r"\rho"),
    "sigma": ("σ", r"\sigma"),
    "tau": ("τ", r"\tau"),
    "phi": ("φ", r"\phi"),
    "chi": ("χ", r"\chi"),
    "psi": ("ψ", r"\psi"),
    "omega": ("ω", r"\omega"),
}


def sub(text):
    """Return Unicode subscripts, or ``_text`` when a character has none."""
    text = str(text).replace("−", "-")
    if all(c in _SUBSCRIPT for c in text):
        return "".join(_SUBSCRIPT[c] for c in text)
    return "_" + text


def sup(text):
    text = str(text)
    if all(c in _SUPERSCRIPT for c in text):
        return "".join(_SUPERSCRIPT[c] for c in text)
    return "^" + text


def latex_text(name):
    """Escape a variable name for use inside ``\\mathrm{...}``."""
    escaped = re.sub(r"([_%&#$])", r"\\\1", str(name))
    return escaped.replace("^", r"\^{}").replace("~", r"\~{}").replace(" ", r"\ ")


def variable(name, lag=0):
    """Return a dated variable such as ``SPFₜ₋₁`` and ``\\mathrm{SPF}_{t-1}``."""
    when = "t" if lag == 0 else f"t-{lag}"
    unicode_name = str(name)
    if len(unicode_name) == 1:
        latex = unicode_name
    else:
        latex = r"\mathrm{" + latex_text(unicode_name) + "}"
    return unicode_name + sub(when), latex + "_{" + when + "}"


def symbol(name):
    """Return (Unicode, LaTeX) for a parameter name such as ``phi_p_plus``.

    Names follow the package convention: a Greek or Latin head, optional
    subscripts separated by underscores, then ``plus``, ``minus`` or
    ``bar``. ``p0`` becomes p₀, ``rho_1`` becomes ρ₁ and ``p_bar`` p̄.
    """
    parts = str(name).split("_")
    head, rest = parts[0], [p for p in parts[1:] if p]
    mark = ""
    if rest and rest[-1] in ("plus", "minus"):
        mark = "+" if rest.pop() == "plus" else "-"
    bar = bool(rest and rest[-1] == "bar")
    if bar:
        rest.pop()
    match = re.fullmatch(r"([A-Za-z]+?)(\d+)", head)
    if match:
        head, digits = match.groups()
        rest = [digits, *rest]
    if head.lower() in GREEK:
        u, latex = GREEK[head.lower()]
    elif len(head) == 1:
        u, latex = head, head
    else:
        u, latex = head, r"\mathrm{" + latex_text(head) + "}"
    if bar:
        u, latex = u + "\u0304", r"\bar{" + latex + "}"
    if rest:
        joined = ",".join(rest)
        u += (
            sub(joined) if all(c in _SUBSCRIPT for c in "".join(rest)) else "_" + joined
        )
        latex += "_{" + latex_text(joined) + "}"
    if mark:
        u += sup(mark)
        latex += "^{" + mark + "}"
    return u, latex
