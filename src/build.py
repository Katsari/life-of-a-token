"""Assemble dist/index.html from src/ templates and data/ JSON files."""
import hashlib, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
DATA = ROOT / "data"
DIST = ROOT / "dist"


def versioned(rel_path: str) -> str:
    """Append an 8-char SHA-256 query string so immutable CDN/browser caches bust on change."""
    asset = DIST / rel_path
    if not asset.exists():
        return rel_path
    digest = hashlib.sha256(asset.read_bytes()).hexdigest()[:8]
    return f"{rel_path}?v={digest}"

data_raw = (DATA / "data.min.json").read_text()
interp_raw = (DATA / "interp.json").read_text()
sae_path = DATA / "sae-full.json"
sae_raw = sae_path.read_text()

suite_data = json.loads((DATA / "suite.json").read_text())["pairs"]
joint_data = json.loads((DATA / "joint.json").read_text())["pairs"]
assert len(suite_data) == len(joint_data)
suite_rows = []
for p, jp in zip(suite_data, joint_data):
    assert p["subject"] == jp["subject"] and p["corrupt"] == jp["corrupt"]
    suite_rows.append([
        p["subject"],
        p["corrupt"],
        p["p_clean"],
        p["p_corrupt"],
        [round(g[c] * 1000) for g in p["grid"] for c in (2, 3, 4, 5)],
        [round(v * 1000) for v in jp["grid"]["up+into+a"]],
    ])

poster_tpl = (SRC / "poster.template.html").read_text()
poster_script = re.search(r"<script>\n(.*)</script>", poster_tpl, re.S).group(1)
poster_script = poster_script.replace("const D = __DATA__;", "const D = window.__TOKEN_DATA__;")
poster_script = poster_script.replace("'hedgehog.webp'", f"'{versioned('hedgehog.webp')}'")
poster_script = poster_script.replace("document.title = 'DONE';", "")

anim_js = (SRC / "anim.js").read_text()
poster_scripts = f"<script>\n{anim_js}</script>\n<script>\n{poster_script}</script>"
shared_data_script = (
    f"<script>window.__TOKEN_DATA__={data_raw};"
    "window.__LOAT__={"
    "esc:s=>String(s).replace(/[&<>\"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;'}[c])),"
    "depthOf:k=>{const l=+k.split('.')[1];return k.includes('post')?l+1:l;}"
    "};</script>"
)

stage_css = """#stage { position: relative; width: 100%; aspect-ratio: 2 / 3; background: #f2f1ec; }
#stage canvas { position: absolute; inset: 0; width: 100%; height: 100%; display: block; }
#hog { mix-blend-mode: multiply; }
#loading[hidden] { display: none; }
#loading { position: absolute; inset: 0; display: grid; place-items: center; margin: 0; font-family: "Caveat", cursive; font-size: 1.6rem; color: #525c57; }"""

suite_html = (SRC / "suite.part.html").read_text().replace(
    "__SUITE__", json.dumps(suite_rows, separators=(",", ":"))
)
explorer_html = (SRC / "explorer.part.html").read_text()
for k, v in [("__INTERP__", interp_raw), ("__SAE__", sae_raw)]:
    explorer_html = explorer_html.replace(k, v)

regions = json.loads((SRC / "regions.json").read_text())
for items in regions.values():
    for r in items:
        r["img"] = versioned(r["img"])
regions_raw = json.dumps(regions, separators=(",", ":"))
stage = (
    f"<style>\n{stage_css}\n</style>\n"
    f'<div id="stage" data-fallback="{versioned("poster.webp")}" role="img" aria-label="Animated pencil poster of the token a flowing through GPT-2 small">'
    '<canvas id="c"></canvas><canvas id="hog"></canvas><canvas id="marker"></canvas>'
    '<p id="loading">Drawing the poster…</p></div>'
)

html = (SRC / "page.template.html").read_text()
html = html.replace("__ASSET_PREFIX__plate2.webp", f"__ASSET_PREFIX__{versioned('plate2.webp')}")
html = html.replace("__ASSET_PREFIX__og.jpg", f"__ASSET_PREFIX__{versioned('og.jpg')}")
html = html.replace("__ASSET_PREFIX__", "")
html = html.replace("<!--STAGE-->", stage)
html = html.replace("<!--SUITE-->", suite_html)
html = html.replace("<!--EXPLORER-->", explorer_html)
html = html.replace("<!--SHARED_DATA-->", shared_data_script)
html = html.replace("__REGIONS__", regions_raw)
html = html.replace("<!--POSTER_SCRIPTS-->", poster_scripts)

DIST.mkdir(exist_ok=True)
(DIST / "index.html").write_text(html)
print(f"Built dist/index.html ({round(len(html) / 1024)} KB) using {sae_path.name}")
