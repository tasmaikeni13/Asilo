"""Generate crisp Cburnett-inspired SVG piece artwork for Rithmomachia.

Produces 8 reusable high-contrast geometric templates in this directory:
  wC.svg, wT.svg, wS.svg, wP.svg  (White / Evens — ivory white, bold black ink)
  bC.svg, bT.svg, bS.svg, bP.svg  (Black / Odds  — deep ebony, crisp ivory inlay)

Each piece is designed on a 100x100 viewBox with bold silhouette, subtle carved
bevel highlight, and a clean unobstructed central face where live numerals sit.
"""

from __future__ import annotations

from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent


def palettes() -> dict[str, dict[str, str]]:
    return {
        "w": {
            "fill": "#ffffff",
            "shade": "#ebe5d8",
            "rim": "#000000",
            "inner": "#1a1816",
            "hi": "rgba(255,255,255,0.92)",
            "plinth": "#e6dfd0",
            "tier_alt": "#dcd4c3",
            "badge": "#ffffff",
            "badge_stroke": "#1a1816",
        },
        "b": {
            "fill": "#141210",
            "shade": "#2b2723",
            "rim": "#000000",
            "inner": "#f0d9b5",
            "hi": "rgba(240,217,181,0.32)",
            "plinth": "#26231f",
            "tier_alt": "#1f1c18",
            "badge": "#1a1714",
            "badge_stroke": "#e9dcc4",
        },
    }


def make_circle(p: dict[str, str], is_white: bool) -> str:
    # Carved classical medallion coin resting on a subtle ground shadow
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
  <ellipse cx="50" cy="87" rx="31" ry="6" fill="rgba(0,0,0,0.22)"/>
  <circle cx="50" cy="50" r="39" fill="{p['shade']}" stroke="{p['rim']}" stroke-width="3.6"/>
  <circle cx="50" cy="48.5" r="34" fill="{p['fill']}" stroke="{p['inner']}" stroke-width="1.8" stroke-opacity="{'0.32' if is_white else '0.82'}"/>
  <circle cx="50" cy="48.5" r="28" fill="none" stroke="{p['inner']}" stroke-width="1.2" stroke-opacity="{'0.18' if is_white else '0.45'}"/>
  <path d="M 24 38 A 28 28 0 0 1 66 24" fill="none" stroke="{p['hi']}" stroke-width="3" stroke-linecap="round"/>
</svg>
"""


def make_triangle(p: dict[str, str], is_white: bool) -> str:
    # Gothic/Renaissance triangular shield crest on a stepped plinth with finial dot
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
  <ellipse cx="50" cy="88" rx="37" ry="5.5" fill="rgba(0,0,0,0.22)"/>
  <path d="M 50 11 L 90 79 Q 92 84 86 85 L 14 85 Q 8 84 10 79 Z"
        fill="{p['shade']}" stroke="{p['rim']}" stroke-width="3.6" stroke-linejoin="round"/>
  <path d="M 50 17 L 83 75 L 17 75 Z"
        fill="{p['fill']}" stroke="{p['inner']}" stroke-width="1.7" stroke-linejoin="round" stroke-opacity="{'0.30' if is_white else '0.85'}"/>
  <path d="M 20 79 L 80 79" stroke="{p['inner']}" stroke-width="1.6" stroke-linecap="round" stroke-opacity="{'0.25' if is_white else '0.68'}"/>
  <path d="M 46 25 L 28 57" fill="none" stroke="{p['hi']}" stroke-width="2.6" stroke-linecap="round"/>
  <circle cx="50" cy="11" r="4.2" fill="{p['fill']}" stroke="{p['rim']}" stroke-width="2.6"/>
</svg>
"""


def make_square(p: dict[str, str], is_white: bool) -> str:
    # Rook-inspired chamfered bastion tablet with stepped foundation plinth
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
  <ellipse cx="50" cy="89" rx="38" ry="5.5" fill="rgba(0,0,0,0.24)"/>
  <path d="M 14 86 L 86 86 L 86 78 L 81 74 L 81 24 L 85 18 L 85 12 L 15 12 L 15 18 L 19 24 L 19 74 L 14 78 Z"
        fill="{p['plinth']}" stroke="{p['rim']}" stroke-width="3.4" stroke-linejoin="round"/>
  <rect x="21" y="21" width="58" height="53" rx="3"
        fill="{p['fill']}" stroke="{p['inner']}" stroke-width="1.8" stroke-opacity="{'0.32' if is_white else '0.85'}"/>
  <rect x="26" y="26" width="48" height="43" rx="1.5"
        fill="none" stroke="{p['inner']}" stroke-width="1.1" stroke-opacity="{'0.18' if is_white else '0.45'}"/>
  <path d="M 22 18 L 78 18" stroke="{p['inner']}" stroke-width="1.5" stroke-opacity="{'0.25' if is_white else '0.72'}"/>
  <path d="M 19 80 L 81 80" stroke="{p['inner']}" stroke-width="1.5" stroke-opacity="{'0.25' if is_white else '0.72'}"/>
  <path d="M 24 27 L 24 66" stroke="{p['hi']}" stroke-width="2.6" stroke-linecap="round"/>
</svg>
"""


def make_pyramid(p: dict[str, str], is_white: bool) -> str:
    # Stepped 3D ziggurat / crown pyramid with clean central medallion plaque for live value
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
  <ellipse cx="50" cy="90" rx="41" ry="5.5" fill="rgba(0,0,0,0.26)"/>
  <!-- Tier 1 (wide base) -->
  <rect x="10" y="70" width="80" height="17" rx="2.5" fill="{p['plinth']}" stroke="{p['rim']}" stroke-width="3.3"/>
  <!-- Tier 2 -->
  <rect x="16" y="55" width="68" height="16" rx="2" fill="{p['tier_alt']}" stroke="{p['rim']}" stroke-width="3.2"/>
  <!-- Tier 3 -->
  <rect x="23" y="40" width="54" height="16" rx="2" fill="{p['plinth']}" stroke="{p['rim']}" stroke-width="3.1"/>
  <!-- Tier 4 -->
  <rect x="31" y="26" width="38" height="15" rx="2" fill="{p['tier_alt']}" stroke="{p['rim']}" stroke-width="3"/>
  <!-- Tier 5 (cap) -->
  <path d="M 38 26 L 50 11 L 62 26 Z" fill="{p['fill']}" stroke="{p['rim']}" stroke-width="3" stroke-linejoin="round"/>
  <circle cx="50" cy="10" r="4.2" fill="{p['fill']}" stroke="{p['rim']}" stroke-width="2.4"/>
  <!-- Inner engraved tier lines -->
  <line x1="15" y1="74" x2="85" y2="74" stroke="{p['inner']}" stroke-width="1.2" stroke-opacity="{'0.24' if is_white else '0.68'}"/>
  <line x1="21" y1="59" x2="79" y2="59" stroke="{p['inner']}" stroke-width="1.2" stroke-opacity="{'0.24' if is_white else '0.68'}"/>
  <line x1="28" y1="44" x2="72" y2="44" stroke="{p['inner']}" stroke-width="1.2" stroke-opacity="{'0.24' if is_white else '0.68'}"/>
  <line x1="36" y1="30" x2="64" y2="30" stroke="{p['inner']}" stroke-width="1.2" stroke-opacity="{'0.24' if is_white else '0.68'}"/>
  <!-- Central heraldic plaque for crystal-clear total value (covers step ridges cleanly) -->
  <rect x="19" y="42" width="62" height="34" rx="5" fill="{p['badge']}" stroke="{p['badge_stroke']}" stroke-width="2.4"/>
</svg>
"""


def main() -> None:
    pal = palettes()
    for code, p in pal.items():
        is_w = (code == "w")
        (OUT_DIR / f"{code}C.svg").write_text(make_circle(p, is_w), encoding="utf-8")
        (OUT_DIR / f"{code}T.svg").write_text(make_triangle(p, is_w), encoding="utf-8")
        (OUT_DIR / f"{code}S.svg").write_text(make_square(p, is_w), encoding="utf-8")
        (OUT_DIR / f"{code}P.svg").write_text(make_pyramid(p, is_w), encoding="utf-8")
    print(f"Generated 8 SVG piece templates in {OUT_DIR}")


if __name__ == "__main__":
    main()
