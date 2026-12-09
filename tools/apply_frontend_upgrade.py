from pathlib import Path
from datetime import datetime
import shutil
import re

root = Path.cwd()
template = root / "src" / "app" / "templates" / "index.html"
if not template.exists():
    raise FileNotFoundError(f"Dashboard template not found: {template}")

app_dir = template.parent.parent
static_dir = app_dir / "static"
css_dir = static_dir / "css"
css_dir.mkdir(parents=True, exist_ok=True)

css_file = css_dir / "upgrade.css"

# Preserve the original files before making any modifications.
backup_dir = root / "backups" / ("frontend_upgrade_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
backup_dir.mkdir(parents=True, exist_ok=True)
shutil.copy2(template, backup_dir / "index.html")

original_css = css_dir / "style.css"
if original_css.exists():
    shutil.copy2(original_css, backup_dir / "style.css")

if css_file.exists():
    shutil.copy2(css_file, backup_dir / "upgrade.css")

css = r"""
:root {
    --bg: #f4f7fc;
    --surface: #ffffff;
    --surface-soft: #f8faff;
    --text: #17243b;
    --muted: #718096;
    --line: #e6ebf3;
    --primary: #5269e8;
    --primary-dark: #3e52ce;
    --success: #159b75;
    --warning: #d99432;
    --danger: #dc5c69;
    --sidebar: #17243b;
    --shadow: 0 12px 35px rgba(32, 48, 82, .07);
    --radius: 17px;
}

* { box-sizing: border-box; }

html { scroll-behavior: smooth; }

body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: Inter, "Segoe UI", Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
}

.app-container {
    min-height: 100vh;
}

.sidebar {
    background: linear-gradient(180deg, #17243b 0%, #202f4c 100%);
    color: #fff;
    box-shadow: 8px 0 30px rgba(17, 30, 54, .08);
}

.brand {
    padding: 27px 22px;
    gap: 13px;
}

.brand-icon {
    display: grid;
    place-items: center;
    width: 43px;
    height: 43px;
    border-radius: 14px;
    background: linear-gradient(135deg, #7889ff, #5269e8);
    color: white;
    font-size: 21px;
    font-weight: 800;
    box-shadow: 0 7px 18px rgba(82, 105, 232, .35);
}

.brand h2 {
    color: white;
    font-size: 19px;
    letter-spacing: -.4px;
}

.brand span,
.sidebar-bottom span {
    color: #aab8d1;
    font-size: 11px;
}

.nav-label {
    padding: 20px 23px 9px;
    color: #8393b0;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.4px;
}

.sidebar nav {
    padding: 0 12px;
}

.nav-item {
    display: flex;
    align-items: center;
    min-height: 43px;
    margin: 4px 0;
    padding: 10px 13px;
    border: 1px solid transparent;
    border-radius: 11px;
    color: #c2cce0;
    font-size: 13px;
    font-weight: 600;
    text-decoration: none;
    transition: .2s ease;
}

.nav-item:hover {
    background: rgba(255,255,255,.08);
    color: white;
    transform: translateX(2px);
}

.nav-item.active {
    background: linear-gradient(100deg, rgba(105, 125, 255, .28), rgba(105, 125, 255, .10));
    border-color: rgba(151, 164, 255, .2);
    color: #fff;
}

.sidebar-bottom {
    margin: 20px 15px;
    padding: 14px;
    border: 1px solid rgba(255,255,255,.1);
    border-radius: 13px;
    background: rgba(255,255,255,.055);
}

.system-indicator,
.green-dot {
    background: #28c995;
    box-shadow: 0 0 0 4px rgba(40, 201, 149, .12);
}

.main-content {
    min-width: 0;
    padding: 27px clamp(16px, 3vw, 38px);
}

.topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 18px;
    margin-bottom: 27px;
}

.topbar h1 {
    margin: 0 0 6px;
    color: var(--text);
    font-size: clamp(23px, 2.2vw, 30px);
    font-weight: 750;
    letter-spacing: -.9px;
}

.topbar p {
    margin: 0;
    color: var(--muted);
    font-size: 13px;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    padding: 9px 13px;
    border: 1px solid #dcefe8;
    border-radius: 30px;
    background: #f0faf6;
    color: #17835f;
    font-size: 11px;
    font-weight: 700;
}

.green-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
}

.welcome-section {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 22px;
    margin-bottom: 23px;
    padding: clamp(22px, 3vw, 34px);
    border: 1px solid rgba(255,255,255,.35);
    border-radius: 20px;
    background: linear-gradient(115deg, #536be9 0%, #7185f2 58%, #8797f5 100%);
    box-shadow: 0 14px 32px rgba(82, 105, 232, .2);
    color: white;
}

.welcome-section h2 {
    margin: 0 0 9px;
    color: white;
    font-size: clamp(21px, 2vw, 27px);
    letter-spacing: -.5px;
}

.welcome-section p {
    max-width: 540px;
    margin: 0;
    color: rgba(255,255,255,.83);
    font-size: 13px;
    line-height: 1.7;
}

button,
.primary-button,
.secondary-button {
    cursor: pointer;
    transition: transform .18s ease, box-shadow .18s ease, background .18s ease;
}

button:hover,
.primary-button:hover,
.secondary-button:hover {
    transform: translateY(-2px);
}

.primary-button {
    min-height: 44px;
    padding: 12px 20px;
    border: 0;
    border-radius: 11px;
    background: white;
    color: #435bd7;
    font-size: 12px;
    font-weight: 800;
    box-shadow: 0 7px 18px rgba(24, 38, 90, .15);
}

.primary-button:hover {
    box-shadow: 0 10px 22px rgba(24, 38, 90, .23);
}

.secondary-button {
    padding: 10px 16px;
    border: 1px solid var(--line);
    border-radius: 10px;
    background: white;
    color: var(--text);
    font-weight: 700;
}

.stats-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 16px;
    margin-bottom: 22px;
}

.stat-card,
.card,
.panel,
.chart-card,
.analysis-card {
    min-width: 0;
    padding: 21px;
    border: 1px solid var(--line);
    border-radius: var(--radius);
    background: var(--surface);
    box-shadow: var(--shadow);
}

.stat-card {
    position: relative;
    overflow: hidden;
}

.stat-card::before {
    position: absolute;
    top: 0;
    left: 0;
    width: 100%;
    height: 3px;
    background: linear-gradient(90deg, #536be9, #8b9aff);
    content: "";
}

.stat-label {
    color: var(--muted);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: .25px;
}

.stat-card h2 {
    margin: 13px 0 7px;
    color: var(--text);
    font-size: clamp(20px, 2vw, 27px);
    font-weight: 750;
    overflow-wrap: anywhere;
}

.stat-description {
    color: #8995a9;
    font-size: 11px;
}

h2, h3, h4 { letter-spacing: -.25px; }

.card h3,
.panel h3,
.chart-card h3,
.analysis-card h3 {
    margin-top: 0;
    color: var(--text);
    font-size: 15px;
}

input,
select,
textarea {
    max-width: 100%;
    border: 1px solid #dfe5ef;
    border-radius: 9px;
    background: white;
    color: var(--text);
    font: inherit;
}

input:focus,
select:focus,
textarea:focus {
    outline: 3px solid rgba(82, 105, 232, .13);
    border-color: var(--primary);
}

table {
    width: 100%;
    border-collapse: collapse;
}

th {
    background: #f6f8fc;
    color: #697890;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: .6px;
    text-transform: uppercase;
}

td, th {
    padding: 12px 13px;
    border-bottom: 1px solid var(--line);
    text-align: left;
}

td {
    color: #42516a;
    font-size: 12px;
}

video,
canvas,
img {
    max-width: 100%;
    border-radius: 12px;
}

video {
    background: #111b2d;
}

.page-view {
    animation: pageEnter .3s ease both;
}

@keyframes pageEnter {
    from { opacity: 0; transform: translateY(5px); }
    to { opacity: 1; transform: translateY(0); }
}

@media (max-width: 1100px) {
    .stats-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

@media (max-width: 760px) {
    .app-container {
        display: block;
    }

    .sidebar {
        position: relative;
        width: 100%;
        height: auto;
    }

    .brand {
        padding: 15px 18px;
    }

    .sidebar nav {
        display: flex;
        gap: 5px;
        overflow-x: auto;
        padding: 0 12px 12px;
    }

    .nav-label,
    .sidebar-bottom {
        display: none;
    }

    .nav-item {
        flex: 0 0 auto;
        white-space: nowrap;
        font-size: 11px;
    }

    .main-content {
        padding: 19px 14px;
    }

    .welcome-section {
        align-items: flex-start;
        flex-direction: column;
    }

    .topbar {
        align-items: flex-start;
        flex-direction: column;
    }

    .stats-grid {
        gap: 11px;
    }

    .stat-card {
        padding: 16px;
    }
}

@media (max-width: 420px) {
    .stats-grid {
        grid-template-columns: 1fr;
    }

    .status-pill {
        font-size: 10px;
    }
}

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        scroll-behavior: auto !important;
        animation-duration: .01ms !important;
        transition-duration: .01ms !important;
    }
}
"""

css_file.write_text(css, encoding="utf-8")

html = template.read_text(encoding="utf-8")
link = '<link rel="stylesheet" href="{{ url_for(\'static\', filename=\'css/upgrade.css\') }}">'

if "css/upgrade.css" not in html:
    match = re.search(r"</head\s*>", html, re.I)
    if not match:
        raise RuntimeError("Could not find closing head tag in dashboard template.")
    html = html[:match.start()] + "    " + link + "\n" + html[match.start():]
    template.write_text(html, encoding="utf-8")

print("Frontend upgrade applied.")
print("Template:", template)
print("Stylesheet:", css_file)
print("Backup:", backup_dir)
