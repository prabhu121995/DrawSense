"""DrawSense: Singapore TOTO + 4D (Streamlit app, mobile first).

Run:  uv run streamlit run app.py      (opens http://localhost:8501)

* Header (every page) - is the data up to date? + Update button: scrape TOTO + 4D -> CSV -> drawsense.db -> model
* Home                - latest TOTO and 4D results, your next move, recent draws, links to the detail pages
* TOTO  (/toto)       - all results, your next move, number guide, Axis & Mirror, add results, history, model
* 4D    (/4d)         - any draw with Axis & Mirror metrics, number check, history filters, stats, the chart
* My numbers (/my-numbers) - type numbers like 817, 230 -> 6 + 1 TOTO numbers the 4D way, 2 green + 1 gold strong
* Data  (/data)       - daily auto-update setting, what is stored in drawsense.db, ETL log, download
"""
from __future__ import annotations

import html
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from datetime import time as dtime
from pathlib import Path

# Use the package code in this repo, not the copy installed when the host last built the app: Streamlit Cloud
# does not reinstall the package on a code-only push, so the installed toto_ml can be older than app.py.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd
import streamlit as st

from toto_ml import db, fourd_inspired, retrain, strength
from toto_ml.artifact import DEFAULT_ARTIFACT_DIR, load_artifact, next_draw_date
from toto_ml.evaluation.repeats import p_any_earlier, p_share_at_least, past_matches, repeat_report
from toto_ml.metrics import metrics
from toto_ml.nextmove import is_current, load_next_move, refresh_next_move
from toto_ml.store import STORE_PATH, add_draw, backup_path, delete_last, load_store, merge_upload, validate_new_draw

MODEL_FILE = DEFAULT_ARTIFACT_DIR / "model.joblib"
FOURD_DAYS = {2, 5, 6}  # 4D draws: Wednesday, Saturday, Sunday
TOTO_DAYS = {0, 3}      # TOTO draws: Monday, Thursday
SGT = timezone(timedelta(hours=8))                      # Singapore time (no daylight saving)
RESULTS_OUT = {"toto": dtime(22, 0), "4d": dtime(19, 0)}  # results are online ~30 min after the draw
HOME_HIDE_TOTO = frozenset({2, 4})   # Home next-move panels: set ranks not shown (display only)
HOME_HIDE_FOURD = frozenset({2, 3})
DRAW_TIME = {"toto": "9:30pm", "4d": "6:30pm"}
SETTINGS_FILE = DEFAULT_ARTIFACT_DIR.parent / "ui_settings.json"
PRIZE_LABEL = {"1st": "1st Prize", "2nd": "2nd Prize", "3rd": "3rd Prize", "starter": "Starter",
               "consolation": "Consolation", "main": "Winning", "additional": "Additional"}

st.set_page_config(page_title="DrawSense", page_icon="🎯", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""<style>
/* ---- mobile first: use the whole screen ---- */
[data-testid="stHeader"],[data-testid="stDecoration"],footer,#MainMenu{display:none!important}
.block-container,[data-testid="stMainBlockContainer"]{padding:.6rem .7rem 4rem!important;max-width:100%!important}
@media(min-width:768px){.block-container,[data-testid="stMainBlockContainer"]{padding:1rem 1.6rem 4rem!important}}
@media(min-width:1400px){.block-container,[data-testid="stMainBlockContainer"]{padding:1.2rem 3rem 4rem!important}}
h1,h2,h3{margin-top:.2rem!important}
.stTabs [data-baseweb="tab-list"]{gap:0;overflow-x:auto;scrollbar-width:none;flex-wrap:nowrap}
.stTabs [data-baseweb="tab-list"]::-webkit-scrollbar{display:none}
.stTabs [data-baseweb="tab"]{padding:8px 12px;white-space:nowrap;font-size:15px}
[data-testid="stMetric"]{background:rgba(128,128,128,.07);border-radius:12px;padding:10px 12px}
/* ---- brand bar + freshness ---- */
.brand{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap;margin-bottom:2px}
.brand b{font-size:clamp(22px,6vw,30px);letter-spacing:-.01em}
.brand span{opacity:.7;font-size:14px}
.status{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:6px 0 6px}
.status div{background:rgba(128,128,128,.08);border-radius:12px;padding:8px 10px;font-size:13px;line-height:1.4;
  border-left:4px solid #1f9d55}
.status div.due{border-left-color:#d97706;background:rgba(217,119,6,.10)}
.status b{font-size:15px}
.status .st-ok{color:#1f9d55;font-weight:700} .status .st-due{color:#d97706;font-weight:700}
/* ---- navigation bar ---- */
[data-testid="stPageLink"] a{border:1px solid rgba(128,128,128,.25);border-radius:999px;padding:2px 12px}
[data-testid="stPageLink"] a:hover{border-color:#2a78d6}
.navnote{font-size:13px;opacity:.75;margin:-2px 0 6px}
/* ---- home ---- */
.h2{font-size:18px;font-weight:800;margin:18px 0 6px}
.home-grid{display:grid;grid-template-columns:1fr;gap:10px}
@media(min-width:900px){.home-grid{grid-template-columns:1fr 1fr}}
.prize{font-size:13px;opacity:.9;margin-top:8px;line-height:1.6}
.prize b{font-size:15px}
/* ---- balls and set cards ---- */
.ball{display:inline-flex;align-items:center;justify-content:center;width:clamp(34px,10vw,44px);
  height:clamp(34px,10vw,44px);border-radius:50%;background:#2a78d6;color:#fff;font-weight:700;
  font-size:clamp(14px,4.2vw,17px);margin:2px 3px 2px 0;font-variant-numeric:tabular-nums}
.ball.sm{width:28px;height:28px;font-size:12px}
.ball.add{background:transparent;color:inherit;border:2px dashed #2a78d6}
.ball.strong{background:#c98a00;box-shadow:0 0 0 3px rgba(201,138,0,.35);position:relative}
.ball.strong::after{content:'★';position:absolute;top:-7px;right:-5px;font-size:12px;color:#c98a00}
/* best pick: ★ in both TOTO and 4D -> light green blinking ring */
/* subtle, like the gold ring: a soft green ring that slowly fades in and out */
@keyframes bestblink{0%,100%{box-shadow:0 0 0 3px rgba(74,222,128,.55)}50%{box-shadow:0 0 0 3px rgba(74,222,128,.12)}}
.ball.best,.sets.one .ball.best{animation:bestblink 1.8s ease-in-out infinite}
.ball.best{position:relative}
.ball.best::after{content:'✓';position:absolute;top:-7px;right:-5px;font-size:12px;color:#16a34a;font-weight:900}
.bestbox{border:2px solid rgba(74,222,128,.75);background:rgba(74,222,128,.12);border-radius:14px;
  padding:8px 12px;margin:6px 0 8px;display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.bestbox .lbl{color:#16a34a}
.bestbox .why{font-size:12.5px;opacity:.85;flex-basis:100%}
@media(prefers-reduced-motion:reduce){.ball.best{animation:none;box-shadow:0 0 0 4px rgba(74,222,128,.9)}}
.strongnote{font-size:13px;opacity:.85;margin:4px 0 8px}
.stronggrid{display:grid;grid-template-columns:1fr;gap:10px;margin:6px 0 8px}
@media(min-width:700px){.stronggrid{grid-template-columns:1fr 1fr}}
.plus{font-weight:700;opacity:.6;margin:0 4px 0 2px;vertical-align:middle}
.sets.one{grid-template-columns:1fr!important;gap:6px;margin:4px 0 6px}
/* compact cards on Home: rank · balls · tag on one line, details underneath */
.sets.one .card{display:grid;grid-template-columns:auto 1fr auto;align-items:center;column-gap:10px;row-gap:2px;
  padding:6px 10px;border-radius:12px}
.sets.one .cardhead{display:contents}
.sets.one .rank{font-size:15px;grid-column:1;grid-row:1}
.sets.one .tag{grid-column:3;grid-row:1;justify-self:end;font-size:11px;padding:1px 7px;white-space:nowrap}
.sets.one .card>div:nth-child(2){grid-column:2;grid-row:1}
.sets.one .setmeta{grid-column:1/-1;grid-row:2;font-size:12px;margin-top:0;line-height:1.4}
.sets.one .value{padding:0 6px}
.sets.one .ball{width:clamp(28px,8vw,34px);height:clamp(28px,8vw,34px);font-size:clamp(12px,3.6vw,14px);margin:1px 2px 1px 0}
.sets.one .ball.strong{box-shadow:0 0 0 2px rgba(201,138,0,.35)}
.sets.one .ball.strong::after{font-size:10px;top:-6px;right:-4px}
.stronggrid .strongbox{padding:8px 12px}
.stronggrid .strongline{font-size:clamp(22px,6vw,28px);margin:0 0 4px}
.stronggrid .strongbox .ball{width:30px;height:30px;font-size:13px}
.movehead{font-size:18px;font-weight:800;margin:10px 0 0}
.movesub{font-size:13px;opacity:.75;margin:0 0 6px}
.strongbox{border:2px solid rgba(201,138,0,.55);background:rgba(201,138,0,.08);border-radius:14px;padding:10px 12px}
.strongbox .lbl,.lbl{font-size:12px;font-weight:700;opacity:.8;text-transform:uppercase;letter-spacing:.05em}
.strongline{font-size:clamp(26px,8vw,36px);font-weight:800;letter-spacing:.04em;color:#c98a00;font-variant-numeric:tabular-nums;margin:2px 0 6px}
.sets{display:grid;grid-template-columns:1fr;gap:10px;margin:6px 0 10px}
@media(min-width:1000px){.sets{grid-template-columns:1fr 1fr}}
.card{border:1px solid rgba(128,128,128,.25);border-radius:14px;padding:12px 12px 10px}
.cardhead{display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;flex-wrap:wrap}
.rank{font-size:20px;font-weight:800;opacity:.8}
.setmeta{font-size:13px;opacity:.9;margin-top:6px;line-height:1.6}
.value{display:inline-block;padding:2px 8px;border-radius:999px;background:rgba(31,157,85,.16);color:#1f9d55;font-weight:700}
.tag{display:inline-block;padding:2px 8px;border-radius:999px;background:rgba(42,120,214,.12);color:#2a78d6;font-weight:600}
/* ---- metrics chips ---- */
.ram{display:flex;gap:4px;flex-wrap:wrap;justify-content:center;font-size:11.5px;margin-top:3px}
.ram i{font-style:normal;padding:1px 6px;border-radius:999px;background:rgba(128,128,128,.13);font-variant-numeric:tabular-nums}
.ram i.r{background:rgba(180,110,0,.15)} .ram i.a{background:rgba(200,40,40,.13)} .ram i.m{background:rgba(42,120,214,.14)}
.legend{font-size:12px;opacity:.8;margin:4px 0 8px}
/* ---- 4D draw ---- */
.fd-top{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
.fd-tile{border-radius:12px;padding:10px 4px 8px;text-align:center;background:rgba(232,120,20,.10)}
.fd-tile .lbl{font-size:12px;font-weight:700;opacity:.75;text-transform:uppercase;letter-spacing:.05em}
.fd-num{font-size:clamp(24px,7.5vw,38px);font-weight:800;letter-spacing:.06em;font-variant-numeric:tabular-nums;line-height:1.15}
.sec{font-size:13px;font-weight:700;opacity:.75;margin:12px 0 6px;text-transform:uppercase;letter-spacing:.05em}
.fd-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:6px}
@media(min-width:560px){.fd-grid{grid-template-columns:repeat(5,1fr)}}
.fd-cell{border-radius:10px;padding:6px 2px;text-align:center;background:rgba(128,128,128,.07)}
.fd-cell .n{font-size:clamp(18px,5.5vw,22px);font-weight:700;letter-spacing:.05em;font-variant-numeric:tabular-nums}
.tm{display:grid;grid-template-columns:repeat(auto-fill,minmax(64px,1fr));gap:6px}
.tm div{text-align:center}
.fd-grid.sm .fd-cell{padding:3px 2px} .fd-grid.sm .n{font-size:16px}
@media(min-width:560px){.fd-grid.sm{grid-template-columns:repeat(5,1fr)}}
.big{font-size:clamp(30px,10vw,44px);font-weight:800;letter-spacing:.06em;font-variant-numeric:tabular-nums}
</style>""", unsafe_allow_html=True)


# ============================================================================ helpers
def balls(nums, cls="", strong=(), tips=None, pad=False, best=()):
    """Number balls; numbers in ``strong`` get the gold strong style, ``best`` the green blink, ``tips`` hover text."""
    tips = tips or {}
    out = []
    for n in nums:
        n = int(n)
        c = f"{cls} strong" if n in strong else cls
        c = f"{c} best" if n in best else c
        t = html.escape(tips.get(n, ""), quote=True)
        label = f"{n:02d}" if pad else n
        out.append(f'<span class="ball {c}" title="{t}">{label}</span>' if t else f'<span class="ball {c}">{label}</span>')
    return "".join(out)


def ram(number, width) -> str:
    m = metrics(number, width)
    return (f'<div class="ram"><i class="r">R {m["root"]}</i><i class="a">A {m["axis"]}</i>'
            f'<i class="m">M {m["mirror"]}</i></div>')


LEGEND = ('<div class="legend"><b>R</b> root (digit sum to one digit) · <b>A</b> axis (0↔5 1↔6 2↔7 3↔8 4↔9) · '
          '<b>M</b> mirror (digits reversed)</div>')


def nice(d) -> str:
    return pd.Timestamp(d).strftime("%a %d %b %Y")


def next_fourd_date(last) -> pd.Timestamp:
    d = pd.Timestamp(last) + timedelta(days=1)
    while d.weekday() not in FOURD_DAYS:
        d += timedelta(days=1)
    return d


def db_key() -> float:
    """Changes whenever the database file is rewritten, so cached queries refresh."""
    return db.DB_PATH.stat().st_mtime if db.DB_PATH.exists() else 0.0


@st.cache_data(show_spinner=False)
def q_summary(key):
    return db.summary()


@st.cache_data(show_spinner=False)
def q_fourd(key):
    return db.fourd_draws()


@st.cache_data(show_spinner=False)
def q_numbers(key, game):
    return db.draw_numbers(game)


@st.cache_data(show_spinner=False)
def q_chart(key):
    return db.chart()


@st.cache_resource(show_spinner=False)
def get_bundle(mtime: float):
    return load_artifact(DEFAULT_ARTIFACT_DIR)


def bundle_or_none():
    if not MODEL_FILE.exists():
        return None
    return get_bundle(MODEL_FILE.stat().st_mtime)  # reloads automatically after an update


def toto_changed(draws) -> bool:
    """After a TOTO change made in the app: refresh the database, then refit the model (seconds)."""
    db.sync_toto()
    from toto_ml.artifact import refit
    b = bundle_or_none()
    if b is None:
        st.error("No model yet. Run the full benchmark once (Model tab).")
        return False
    with st.spinner("Updating the model and building your next move…"):
        b = refit(b, draws)
        refresh_next_move(b, draws)
    st.cache_resource.clear()
    return True


def start_retrain() -> None:
    if retrain.start():
        st.session_state["watch_retrain"] = True
        st.session_state["seen_finish"] = None
    else:
        st.info("The full benchmark is already running. Its progress is shown at the top of the page.")


@st.fragment(run_every=2)
def retrain_panel():
    """Live status of the background benchmark; refreshes itself every 2 s without reloading the page."""
    s = retrain.read_status()
    if s.get("state") == "running":
        elapsed = retrain.fmt_elapsed(time.time() - s.get("started_at", time.time()))
        detail = f" · {s['detail']}" if s.get("detail") else ""
        st.progress(min(float(s.get("progress", 0)), 1.0), text=f"**Full benchmark** · {s.get('step', '')}{detail} · {elapsed}")
        st.caption("Running in the background (about 3 minutes). You can keep using the app.")
        st.session_state["watch_retrain"] = True
        return
    finished = s.get("finished_at")
    if st.session_state.get("watch_retrain") and finished and st.session_state.get("seen_finish") != finished:
        st.session_state["seen_finish"] = finished
        st.session_state["just_finished"] = s
        st.cache_resource.clear()
        st.rerun(scope="app")


def number_check(game: str, number: str):
    """Metrics of a number plus every past draw of the number, its axis, its mirror (and 4D permutations)."""
    width = db.GAMES[game][1]
    res = db.lookup(game, number)
    m = res["metrics"]
    st.markdown(f'<div class="card" style="text-align:center"><div class="big">{m["number"]}</div>'
                f'{ram(m["number"], width)}</div>', unsafe_allow_html=True)
    parts = [("Same number", "number"), (f"Axis {m['axis']}", "axis"), (f"Mirror {m['mirror']}", "mirror")]
    if game == "4d":
        parts.append(("Any order (permutation)", "permutation"))
    cols = st.columns(len(parts))
    for c, (label, key) in zip(cols, parts):
        df = res[key]
        last = f"last {pd.Timestamp(df['draw_date'].iloc[0]):%d %b %y}" if len(df) else "never drawn"
        c.metric(label, f"{len(df)}×", last, delta_color="off", delta_arrow="off")
    for label, key in parts:
        df = res[key]
        if len(df):
            with st.expander(f"{label}: {len(df)} time(s)"):
                show = df.assign(prize=df["prize"].map(PRIZE_LABEL).fillna(df["prize"]))
                st.dataframe(show, hide_index=True, width="stretch")


def chart_tab():
    st.markdown("**Axis & Mirror Numbers Reference Chart (01 – 89)**")
    st.markdown(LEGEND, unsafe_allow_html=True)
    ch = q_chart(db_key())
    find = st.text_input("Find a number in the chart", max_chars=2, placeholder="e.g. 27", key="chart_find")
    if find.strip().isdigit():
        ch = ch[(ch["number"] == find.zfill(2)) | (ch["axis"] == find.zfill(2)) | (ch["mirror"] == find.zfill(2))]
    st.dataframe(ch, hide_index=True, width="stretch", height=420)
    st.caption("Stored in the database table `number_metrics` (00–99; `in_chart` marks 01–89 from the document). "
               "The same rules are applied to every drawn number in `draw_numbers`.")


# ============================================================================ header: freshness + Update
def load_settings() -> dict:
    try:
        return {"auto_update": True, **json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))}
    except (OSError, ValueError):
        return {"auto_update": True}


def save_settings(**kw) -> None:
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps({**load_settings(), **kw}, indent=2), encoding="utf-8")


def next_game_draw(game: str, last) -> pd.Timestamp:
    days = TOTO_DAYS if game == "toto" else FOURD_DAYS
    d = pd.Timestamp(last) + timedelta(days=1)
    while d.weekday() not in days:
        d += timedelta(days=1)
    return d


def freshness(game: str) -> dict:
    """Latest saved draw, the next regular draw, and whether its result should already be online."""
    r = summ.loc[game]
    if not r["draws"]:
        return {"last": None, "next": None, "missing": True}
    nxt = next_game_draw(game, r["last_date"])
    out_at = datetime.combine(nxt.date(), RESULTS_OUT[game], SGT)
    return {"last": r["last_date"], "next": nxt, "missing": datetime.now(SGT) >= out_at}


def ago(ts: str | None) -> str:
    if not ts:
        return "never"
    mins = (datetime.now(timezone.utc) - pd.Timestamp(ts).to_pydatetime()).total_seconds() / 60
    if mins < 1:
        return "just now"
    if mins < 60:
        return f"{mins:.0f} min ago"
    if mins < 48 * 60:
        return f"{mins / 60:.0f} h ago"
    return f"{mins / 1440:.0f} days ago"


def last_checked() -> str | None:
    h = db.etl_history(1)
    return str(h["started_at"].iloc[0]) if len(h) else None


def run_update(auto: bool = False) -> None:
    """ETL for both games: scrape only new draws -> CSV files -> drawsense.db -> TOTO model + next move."""
    from toto_ml.etl import run_etl
    label = "New results are out: getting them now…" if auto else "Getting the latest results…"
    with st.status(label, expanded=True) as status:
        box = st.empty()
        shown: list[str] = []

        def on_line(line: str):
            shown.append(line)
            box.code("\n".join(shown[-10:]), language=None)

        res = run_etl(on_line=on_line)
        f = res["fourd"]
        msg = f"TOTO +{res['added']} (to {nice(res['last_draw_date'])}) · 4D +{f['added']}" + (
            f" (to {nice(f['last_draw_date'])})" if f["last_draw_date"] else "")
        if res["ok"] and f["ok"]:
            status.update(label=msg, state="complete", expanded=False)
            if res["added"] or f["added"]:
                kind, text = "success", f"New results saved: {msg}. Your next move is updated."
            else:
                kind, text = "info", ("Singapore Pools has not published a newer result yet. "
                                      "Try again a little later." if any_missing else
                                      "You already have the latest TOTO and 4D results.")
        else:
            status.update(label="Could not reach Singapore Pools for every game", state="error", expanded=True)
            kind, text = "warning", (f"{msg}. Part of the download failed; try again in a few minutes. "
                                     "Your saved results are unchanged.")
        st.session_state["flash"] = (kind, text)
    st.cache_resource.clear()
    st.cache_data.clear()
    st.rerun()


def status_box(game: str, f: dict) -> str:
    name = "TOTO" if game == "toto" else "4D"
    if f["last"] is None:
        return f'<div class="due"><b>{name}</b><br><span class="st-due">● No results yet</span></div>'
    latest = f"latest {pd.Timestamp(f['last']):%a %d %b}"
    if f["missing"]:
        return (f'<div class="due"><b>{name}</b> · {latest}<br>'
                f'<span class="st-due">● New result out</span> for {pd.Timestamp(f["next"]):%a %d %b}</div>')
    return (f'<div><b>{name}</b> · {latest}<br><span class="st-ok">✓ Up to date</span> · '
            f'next {pd.Timestamp(f["next"]):%a %d %b}, {DRAW_TIME[game]}</div>')


db.ensure_db()
retrain_panel()
running = retrain.is_running()
summ = q_summary(db_key()).set_index("game")
fresh = {g: freshness(g) for g in ("toto", "4d")}
any_missing = any(f["missing"] for f in fresh.values())
checked = last_checked()

st.markdown('<div class="brand"><b>🎯 DrawSense</b><span>Singapore TOTO &amp; 4D</span></div>'
            f'<div class="status">{status_box("toto", fresh["toto"])}{status_box("4d", fresh["4d"])}</div>',
            unsafe_allow_html=True)

# Daily auto-update: when a draw's result should be online but is not saved yet, fetch it once on opening the app
# (at most every 30 minutes, so a result Singapore Pools has not published yet is not retried on every click).
_settings = load_settings()
_tried = st.session_state.get("auto_tried", 0.0)
if (_settings["auto_update"] and any_missing and not running and summ.loc["4d", "draws"]
        and time.time() - _tried > 30 * 60):
    st.session_state["auto_tried"] = time.time()
    run_update(auto=True)

if st.button("⟳  Get new results & update predictions" if any_missing else "⟳  Check for new results",
             type="primary" if any_missing else "secondary", width="stretch", disabled=running,
             help="Downloads only the new official TOTO and 4D results from Singapore Pools, saves them in "
                  "drawsense.db and refreshes the TOTO model and your next move. Takes a few seconds."):
    run_update()
st.markdown(f'<div class="navnote">Last checked {ago(checked)}'
            f'{" · auto-update on" if _settings["auto_update"] else ""}</div>', unsafe_allow_html=True)

if "flash" in st.session_state:
    kind, msg = st.session_state.pop("flash")
    getattr(st, kind)(msg)

done = st.session_state.pop("just_finished", None)
if done:
    if done.get("state") == "done":
        st.success(f"Full benchmark finished in {retrain.fmt_elapsed(done.get('duration_s', 0))}. "
                   "Your next move is updated.")
    else:
        st.error("The full benchmark stopped before finishing.")
        st.code(done.get("error") or "", language=None)


# ============================================================================ TOTO
def ensure_next_move(bundle, draws):
    """Saved next move; rebuilt once (and saved) only when the results file has changed since."""
    df, meta = load_next_move()
    if bundle is not None and not is_current(meta, draws):
        with st.spinner("Building your next move…"):
            refresh_next_move(bundle, draws)
        df, meta = load_next_move()
    return df, meta


def show_next_move(df: pd.DataFrame, meta: dict, marks: dict | None = None, compact: bool = False):
    b = meta["based_on"]
    if compact:
        st.markdown(f'<div class="h2">Your next move · TOTO {nice(meta["next_draw_date"])}</div>',
                    unsafe_allow_html=True)
    else:
        st.subheader(f"Your next move · {nice(meta['next_draw_date'])}")
    st.markdown(f"Built from **{b['n_draws']} draws** · latest {pd.Timestamp(b['last_draw_date']):%d %b %Y}: "
                f"{balls(b['last_numbers'], 'sm')} + {balls([b['last_additional']], 'sm add')}", unsafe_allow_html=True)
    st.markdown(model_cards_html(df, marks or {}, meta=meta), unsafe_allow_html=True)
    if compact:
        return
    out = df.copy()
    out.insert(out.columns.get_loc("n6") + 1, "additional", model_additionals(df, meta))
    st.download_button("Download your next move (CSV)", out.to_csv(index=False),
                       f"drawsense_next_move_{meta['next_draw_date']}.csv", "text/csv", width="stretch")
    st.caption("**Prize value** is the estimated share of a prize for this set compared with an average set: "
               "these numbers are chosen by fewer players, so a win is shared with fewer people. "
               "**Validated model** sets come from the model checked on draws it had never seen; "
               "**Full-history model** sets come from the same model trained on every draw.")


def pick_additionals(sets: list[list[int]], order: list[int], avoid: set[int] = frozenset()) -> list[int | None]:
    """One additional number per set, like a real TOTO result: the best number in ``order`` that is not in the set,
    not in ``avoid`` and not already the additional number of an earlier set."""
    used, out = set(), []
    for nums in sets:
        pick = next((n for n in order if n not in nums and n not in avoid and n not in used), None)
        if pick is None:  # every ranked number is taken: fall back to any free number
            pick = next((n for n in range(1, 50) if n not in nums and n not in used), None)
        used.add(pick)
        out.append(pick)
    return out


def model_additionals(df: pd.DataFrame, meta: dict | None) -> list[int | None]:
    """Model sets: the highest model-ranked number outside the set."""
    order = [int(x["number"]) for x in sorted((meta or {}).get("top_numbers", []), key=lambda x: x["rank"])]
    return pick_additionals([[int(s[f"n{i}"]) for i in range(1, 7)] for _, s in df.iterrows()], order,
                            avoid=set((meta or {}).get("avoid", ())))


def fourd_additionals(r: dict) -> list[int | None]:
    """4D-inspired sets: the heaviest 4D numbers after the pool of 18 (ranks 19, 20, 21)."""
    order = [int(n) for n, _ in sorted(r.get("scores", {}).items(), key=lambda x: (-x[1], int(x[0])))]
    pool = {int(n) for x in r["sets"] for n in x["numbers"]} | set(r.get("avoid", ()))
    return pick_additionals([[int(n) for n in x["numbers"]] for x in r["sets"]], order, avoid=pool)


def plus_additional(n) -> str:
    return f'<span class="plus">+</span>{balls([n], "add")}' if n is not None else ""


def model_cards_html(df: pd.DataFrame, marks: dict, one: bool = False, meta: dict | None = None,
                     hide: frozenset = frozenset()) -> str:
    """The model's next-move sets as cards (6 numbers + additional); ``one`` = a single column (half-width panel).
    Set ranks in ``hide`` are left out of the cards only: they still count for the strong numbers."""
    extra = model_additionals(df, meta)
    cards = []
    tips = {n: t for (src, n), t in marks.get("tips", {}).items() if src == "model"}
    for j, (_, s) in enumerate(df.iterrows()):
        if int(s["rank"]) in hide:
            continue
        nums = [s[f"n{i}"] for i in range(1, 7)]
        strong_j = marks["model"][j] if j < len(marks.get("model", [])) else ()
        shape = " · typical shape" if str(s.get("typical_shape")) == "True" else ""
        cards.append(
            f'<div class="card"><div class="cardhead"><span class="rank">#{int(s["rank"])}</span>'
            f'<span class="tag">{s["model"]}</span></div>'
            f'<div>{balls(nums, strong=strong_j, tips=tips, best=marks.get("green_model", ()))}{plus_additional(extra[j])}</div>'
            f'<div class="setmeta"><span class="value">+{s["prize_value_pct"]:.0f}% prize value</span> '
            f'{int(s["odd"])} odd / {int(s["even"])} even · sum {int(s["sum"])}{shape}</div></div>')
    return f'<div class="sets{" one" if one else ""}">{"".join(cards)}</div>'


@st.cache_data(show_spinner="Reading the 4D draws of the last 30 days…")
def cached_fourd_inspired(draws_key: tuple, fourd_mtime: float, _draws) -> dict:  # keys change on new draws
    return fourd_inspired.predict(_draws)


def fourd_result(draws: pd.DataFrame) -> dict:
    path = db.FOURD_PATH
    return cached_fourd_inspired(tuple(draws["draw_number"]), path.stat().st_mtime if path.exists() else 0.0, draws)


@st.cache_data(show_spinner="Checking the strong numbers on past draws…")
def cached_strong_backtest(draws_key: tuple, fourd_mtime: float, _draws) -> dict:
    return strength.backtest(_draws, fourd_inspired.load_fourd())


def show_strong_summary(marks: dict, table: bool = True):
    """TOTO strong numbers (model sets) and 4D strong numbers (4D-inspired sets) side by side, then one table."""
    tips = marks.get("tips", {})

    def box(src: str, title: str) -> str:
        top = marks.get(f"top_{src}", [])
        if not top:
            return ""
        tip = {n: tips.get((src, n), "") for n in top}
        return (f'<div class="strongbox"><div class="lbl">{title}</div>'
                f'<div class="strongline">{" · ".join(f"{n:02d}" for n in top)}</div>'
                f'<div>{balls(top, "strong", tips=tip, pad=True, best=marks.get(f"green_{src}", ()))}</div>'
                f'<div class="strongnote" style="margin:4px 0 0">Gold = 3 strong · green blink = the strongest 2'
                f'</div></div>')

    best = marks.get("best", [])
    if best:
        k = int(marks.get("best_agree", 0))
        why = (f"All {len(best)} are ★ in both a TOTO set and a 4D set." if k == len(best) else
               f"{k} {'is' if k == 1 else 'are'} ★ in both TOTO and 4D; the rest are the strongest other ★ numbers."
               if k else "No number is ★ in both TOTO and 4D this time: these are the strongest ★ numbers overall.")
        tip = {n: tips.get(("model", n)) or tips.get(("fourd", n), "") for n in best}
        st.markdown(f'<div class="bestbox"><span class="lbl">Best pick</span>'
                    f'<span>{balls(best, "strong", tips=tip, pad=True, best=best)}</span>'
                    f'<span class="why">{why} Not a guarantee: every TOTO number has the same chance.</span></div>', unsafe_allow_html=True)
    boxes = box("model", "TOTO strong numbers") + box("fourd", "4D strong numbers")
    rep = sorted(marks.get("repeats", ()))
    if rep:
        st.markdown(f'<div class="strongnote">Drawn in the last {strength.REPEAT_DRAWS} TOTO draws, so never '
                    f'picked: {" · ".join(f"{n:02d}" for n in rep)}. In every set such a number is swapped for '
                    f'its stronger neighbour (+1 or −1).</div>', unsafe_allow_html=True)
    if boxes:
        st.markdown(f'<div class="stronggrid">{boxes}</div>', unsafe_allow_html=True)
    if table:
        strong_table(marks)
        strong_note()


def strong_note():
    st.markdown('<div class="strongnote">★ Gold balls are the 3 strong numbers of each set. A soft green blink '
                'marks the 2 strongest TOTO numbers on the TOTO cards and the 2 strongest 4D numbers on the 4D '
                'cards. '
                'TOTO strong numbers come from the model sets only, 4D strong numbers from the 4D-inspired sets '
                'only. Hover over a ball for the reason.</div>', unsafe_allow_html=True)


def strong_table(marks: dict):
    """Every ★ number of both sources in one table: TOTO first, then 4D, strongest first."""
    tips = marks.get("tips", {})
    rows = []
    for src, name, set_label in (("model", "TOTO", "TOTO set"), ("fourd", "4D", "4D set")):
        top = marks.get(f"top_{src}", [])
        for j, strong_set in enumerate(marks.get(src, []), start=1):
            for n in strong_set:
                rows.append({"Source": name, "Number": f"{n:02d}", "In set": f"{set_label} #{j}",
                             "Strength": round(marks["strength"][(src, n)] * 100),
                             "Top 3": "★" if n in top else "", "Best": "✓" if n in marks.get("best", ()) else "",
                             "Why": tips.get((src, n), "")})
    if rows:
        df = pd.DataFrame(rows)
        # a number marked in several sets of the same source appears once, with every set it is in
        df = (df.groupby(["Source", "Number"], sort=False)
                .agg({"In set": ", ".join, "Strength": "first", "Top 3": "first", "Best": "first",
                      "Why": "first"}).reset_index())
        df["_src"] = df["Source"].map({"TOTO": 0, "4D": 1})
        df = df.sort_values(["_src", "Strength", "Number"], ascending=[True, False, True]).drop(columns="_src")
        st.dataframe(df, hide_index=True, width="stretch", height=(len(df) + 1) * 35 + 3,
                     column_config={"Strength": st.column_config.ProgressColumn(
                         "Strength", min_value=0, max_value=100, format="%d")})


def fourd_inspired_cards(r: dict, marks: dict, one: bool = False, hide: frozenset = frozenset()) -> str:
    tips = {n: t for (src, n), t in marks.get("tips", {}).items() if src == "fourd"}
    extra = fourd_additionals(r)
    cards = [f'<div class="card"><div class="cardhead"><span class="rank">#{s["rank"]}</span>'
             f'<span class="tag">{fourd_inspired.LABEL}</span></div>'
             f'<div>{balls(s["numbers"], strong=marks["fourd"][j] if marks.get("fourd") else (), tips=tips, best=marks.get("green_fourd", ()))}'
             f'{plus_additional(extra[j])}</div>'
             f'<div class="setmeta">{s["odd"]} odd / {s["even"]} even · sum {s["sum"]}</div></div>'
             for j, s in enumerate(r["sets"]) if s["rank"] not in hide]
    return f'<div class="sets{" one" if one else ""}">{"".join(cards)}</div>'


def show_fourd_inspired(draws: pd.DataFrame, r: dict, marks: dict | None = None):
    """Third source: sets from the 4D draws of the last 30 days. Separate from the two models above."""
    marks = marks or {}
    st.subheader("4D-inspired sets")
    if not r.get("ok"):
        st.info(r.get("reason", "No 4D results yet. Tap **Get new results** at the top first."))
        return
    used = r["based_on_4d"]
    st.markdown(f"From the **{len(used)} 4D draws of the last {fourd_inspired.DAYS} days**: "
                f"{nice(used[0]['draw_date'])} to {nice(used[-1]['draw_date'])}")
    st.markdown(fourd_inspired_cards(r, marks), unsafe_allow_html=True)

    b = r["backtest"]
    if b["n_draws"]:
        c1, c2, c3 = st.columns(3)
        c1.metric("Set #1 hits per draw", f"{b['set1_hits_avg']:.2f}",
                  f"{b['set1_hits_avg'] - b['set_hits_expected']:+.2f} vs random", delta_color="off",
                  help=f"Average winning numbers in set #1 over {b['n_draws']} past draws. "
                       f"Six random numbers average {b['set_hits_expected']:.2f}.")
        c2.metric("Pool of 18: hits per draw", f"{b['pool_hits_avg']:.2f}",
                  f"{b['pool_hits_avg'] - b['pool_hits_expected']:+.2f} vs random", delta_color="off",
                  help=f"18 random numbers average {b['pool_hits_expected']:.2f} of the 6 winning numbers.")
        c3.metric("Pool had 3+ winners", f"{b['pool_3plus'] * 100:.0f}% of draws",
                  f"random: {b['pool_3plus_expected'] * 100:.0f}%", delta_color="off",
                  help="Share of past draws where the 18-number pool held at least 3 winning numbers.")
        st.caption(f"Checked on **{b['n_draws']} past TOTO draws**, each using only the 4D draws of the 30 days before it. "
                   "Compare each figure with what random numbers score: a method that really uses 4D to "
                   "predict TOTO would beat random by a clear margin.")
    path = db.FOURD_PATH
    sb = cached_strong_backtest(tuple(draws["draw_number"]), path.stat().st_mtime if path.exists() else 0.0, draws)
    if sb["n_draws"]:
        st.metric("Strong 3: hits per draw", f"{sb['strong_hits_avg']:.2f}",
                  f"{sb['strong_hits_avg'] - sb['strong_hits_expected']:+.2f} vs random", delta_color="off",
                  help=f"Average winning numbers among the 3 strong numbers of each 4D-inspired set over "
                       f"{sb['n_draws']} past draws. Three random numbers average {sb['strong_hits_expected']:.2f}.")
    with st.expander("How the strong numbers (★) are chosen"):
        st.markdown(
            "TOTO strong numbers and 4D strong numbers are picked **separately**: each only from its own sets "
            "and its own signal, so one source never pushes the other's numbers up.\n\n"
            "Every number 1–49 gets a strength from three signals, each ranked 0–1 among the 49 numbers:\n\n"
            "- **Own source (40%)**: its model rank for TOTO (model) sets, its 4D weight for 4D-inspired sets.\n"
            "- **Recent form (20%)**: times drawn in the last 20 TOTO draws.\n"
            "- **Axis & Mirror link (10%)**: it is the axis or mirror of a number in the last TOTO draw.\n\n"
            "The 3 numbers with the highest strength in each set are marked ★. The 3 strongest of all TOTO sets "
            "are the **TOTO strong numbers**; the 4D table lists the ★ numbers of every 4D-inspired set.")
    with st.expander("How the 4D-inspired numbers are found"):
        st.markdown(
            "1. Every 4D number from the draws of the last 30 days (1st, 2nd, 3rd, 10 Starter, 10 Consolation) is split "
            "into front and back pairs: 8064 → 80, 64.\n"
            "2. Each pair counts as itself, as its **axis** number (0↔5 1↔6 2↔7 3↔8 4↔9: 64 → 19) and as its "
            "**mirror** (reversed: 64 → 46). Only 1–49 is kept.\n"
            "3. Weights: the pair itself 1, axis or mirror ½; 1st/2nd/3rd prize ×2; newest 4D draw ×1, falling evenly "
            "with age to ×0.7 for a draw 30 days older.\n"
            "4. The 18 heaviest numbers are the pool; sets are ranks 1–6, 7–12 and 13–18.")
        st.dataframe(pd.DataFrame(r["pool"]), hide_index=True, width="stretch")
        if b["n_draws"]:
            st.markdown("**Every past draw checked**")
            st.dataframe(b["table"].iloc[::-1], hide_index=True, width="stretch", height=300)


def highlights(meta: dict, n_draws: int):
    pop, shape = meta.get("popularity", {}), meta.get("shape", {})
    c1, c2, c3 = st.columns(3)
    if pop.get("g3_least") and pop.get("g3_most"):
        c1.metric("Bigger Group 3 prize", f"+{(pop['g3_least'] / pop['g3_most'] - 1) * 100:.0f}%",
                  help=f"Median Group 3 prize: ${pop['g3_least']:,.0f} when the winning numbers were the least "
                       f"popular quarter, ${pop['g3_most']:,.0f} for the most popular quarter ({pop['n_draws']} draws).")
    if shape:
        c2.metric("Typical draw shape", f"{shape['share_of_draws'] * 100:.0f}% of draws",
                  help=f"Sum {shape['sum_lo']}–{shape['sum_hi']}, {shape['odd_lo']}–{shape['odd_hi']} odd numbers, "
                       f"numbers from {shape['min_decades']}+ different tens.")
    c3.metric("Fair play verified", f"{n_draws} draws", help="Every draw in the history checked against a perfectly fair game.")


@st.cache_data(show_spinner="Checking the whole draw history…")
def cached_repeat_report(draws_key: tuple, _draws) -> dict:  # key changes whenever a draw is added or removed
    return repeat_report(_draws, n_sims=150)


def toto_context(draws: pd.DataFrame):
    """Model, saved next move, 4D-inspired sets and the strong-number marks shared by Home and the TOTO page."""
    bundle = bundle_or_none()
    nm_df, nm_meta = (None, None) if bundle is None else ensure_next_move(bundle, draws)
    r4 = fourd_result(draws)
    model_sets = ([[int(s[f"n{i}"]) for i in range(1, 7)] for _, s in nm_df.iterrows()]
                  if nm_df is not None else None)
    model_ranks = ({int(x["number"]): int(x["rank"]) for x in nm_meta.get("top_numbers", [])}
                   if nm_meta else None)
    # numbers drawn in the last 2 TOTO draws are swapped for their stronger neighbour (+1 / -1) everywhere
    sh = strength.shift_sets(draws, r4, model_sets, model_ranks)
    if sh["model"]:
        model_sets = sh["model"]
        nm_df = nm_df.copy()
        for j, nums in enumerate(model_sets):
            for i, n in enumerate(nums, start=1):
                nm_df.iat[j, nm_df.columns.get_loc(f"n{i}")] = n
            nm_df.iat[j, nm_df.columns.get_loc("sum")] = sum(nums)
            nm_df.iat[j, nm_df.columns.get_loc("odd")] = sum(n % 2 for n in nums)
            nm_df.iat[j, nm_df.columns.get_loc("even")] = sum(1 - n % 2 for n in nums)
        nm_meta = {**nm_meta, "avoid": sh["repeats"]}
    if sh["fourd"]:
        r4 = {**r4, "avoid": sh["repeats"],
              "sets": [{**x, "numbers": nums, "sum": sum(nums), "odd": sum(n % 2 for n in nums),
                        "even": sum(1 - n % 2 for n in nums)} for x, nums in zip(r4["sets"], sh["fourd"])]}
    marks = strength.mark_final(draws, r4, model_sets, model_ranks)
    for src in ("model", "fourd"):
        for moved in sh[f"moved_{src}"]:
            for new, old in moved.items():
                if (src, new) in marks["tips"]:
                    marks["tips"][(src, new)] += (f" · moved from {old:02d} (drawn in the last "
                                                  f"{strength.REPEAT_DRAWS} draws)")
    marks["repeats"] = sh["repeats"]
    return bundle, nm_df, nm_meta, r4, marks


@st.cache_data(show_spinner=False)
def q_toto_results(key) -> pd.DataFrame:
    return db.query("SELECT * FROM toto_results ORDER BY draw_date DESC")


PRIZE_COLS = {"group1_prize": "Group 1 prize", "g1_winning_shares": "G1 winners", "g2_share_amount": "Group 2 share",
              "g2_winning_shares": "G2 winners", "g3_share_amount": "Group 3 share", "g3_winning_shares": "G3 winners"}


def toto_results_table(res: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"Date": res["draw_date"].map(nice), "Draw": res["draw_number"],
                        "Winning numbers": res[[f"n{i}" for i in range(1, 7)]].astype(int).astype(str).agg("  ".join, axis=1),
                        "Additional": res["additional"]})
    for c, label in PRIZE_COLS.items():
        out[label] = res[c]
    has_prize = res["group1_prize"].notna()
    out.loc[has_prize, "G1 winners"] = out.loc[has_prize, "G1 winners"].fillna(0)  # blank = no winner (snowball)
    return out


MONEY = {label: st.column_config.NumberColumn(label, format="$%,d") for c, label in PRIZE_COLS.items() if "winn" not in c}


def toto_all_results():
    res = q_toto_results(db_key())
    if res.empty:
        st.info("No TOTO results yet. Tap **Get new results** at the top.")
        return
    c1, c2 = st.columns([3, 2])
    has = c1.multiselect("Draws containing these numbers", list(range(1, 50)), key="tr_has",
                         placeholder="All draws (tap to filter by numbers)")
    years = sorted(res["draw_date"].str[:4].unique(), reverse=True)
    yr = c2.selectbox("Year", ["All years", *years], key="tr_year")
    view = res
    if yr != "All years":
        view = view[view["draw_date"].str.startswith(yr)]
    if has:
        nums = view[[f"n{i}" for i in range(1, 7)] + ["additional"]]
        view = view[nums.isin(has).sum(axis=1) >= len(has)]
    st.write(f"**{len(view)}** of {len(res)} draws")
    st.dataframe(toto_results_table(view), hide_index=True, width="stretch", height=460, column_config=MONEY)
    st.download_button("Download these results (CSV)", view.drop(columns=["draw_id"]).to_csv(index=False),
                       "toto_results.csv", "text/csv", width="stretch")


def toto_page():
    st.markdown("## 🎱 TOTO")
    draws = load_store()
    last_date = pd.to_datetime(draws["draw_date"]).max().date()
    bundle, nm_df, nm_meta, r4, marks = toto_context(draws)

    t_pred, t_res, t_guide, t_am, t_add, t_hist, t_model = st.tabs(
        ["Next move", "All results", "Number guide", "Axis & Mirror", "Add results", "Past matches", "Model"])

    with t_pred:
        show_strong_summary(marks)
        if bundle is None:
            st.info("Run the full benchmark once to create the model (Model tab).")
        elif nm_df is not None:
            show_next_move(nm_df, nm_meta, marks)
            highlights(nm_meta, len(draws))
        show_fourd_inspired(draws, r4, marks)

    with t_res:
        toto_all_results()

    with t_guide:
        if nm_meta and nm_meta.get("top_numbers"):
            g = pd.DataFrame(nm_meta["top_numbers"]).rename(columns={"rank": "model rank", "value_pct": "prize value %"})
            st.write("All 49 numbers in the model's order, with the prize value each number adds to a set "
                     "(positive = chosen by fewer players than average).")
            st.dataframe(g, hide_index=True, width="stretch", height=420)
            pop = nm_meta.get("popularity", {})
            if pop.get("cv_rho"):
                st.caption(f"Prize value is learned from {pop['n_draws']} draws of official prize data; it matches "
                           f"how crowded each draw's winners were with a correlation of {pop['cv_rho']:.2f}.")
        else:
            st.write("The number guide appears once your next move is built.")

    with t_am:
        toto_axis_mirror(draws)

    with t_add:
        st.write("The quickest way is the **Get new results** button at the top. You can also add a draw yourself:")
        with st.form("add_draw", clear_on_submit=True):
            d = st.date_input("Draw date", value=next_draw_date(last_date), format="DD/MM/YYYY")
            main = st.multiselect("Six winning numbers (tap to pick)", list(range(1, 50)), max_selections=6)
            add = st.number_input("Additional number", 1, 49, value=None, placeholder="1–49")
            submitted = st.form_submit_button("Save draw", type="primary", width="stretch")
        if submitted:
            errs = validate_new_draw(draws, d, main, add) if add else ["Enter the additional number."]
            if errs:
                for e in errs:
                    st.error(e)
            else:
                new_draws = add_draw(d, main, add)
                msg = f"Saved {d:%a %d %b %Y} · {sorted(main)} + {add}."
                if toto_changed(new_draws):
                    msg += " Your next move is updated."
                st.session_state["flash"] = ("success", msg)
                st.cache_data.clear()
                st.rerun()

        st.markdown("**Or add from a file**")
        up = st.file_uploader("CSV or XLSX with draw_date, n1..n6, additional (only new dates are added)",
                              type=["csv", "xlsx"])
        if up is not None and st.button("Add new draws from file", width="stretch"):
            try:
                res = merge_upload(up.getvalue(), up.name)
                msg = f"Added {res['added']} new draw(s); {res['already_present']} were already saved."
                if res["added"] and toto_changed(load_store()):
                    msg += " Your next move is updated."
                st.session_state["flash"] = ("success", msg)
                st.cache_data.clear()
                st.rerun()
            except ValueError as e:
                st.error(str(e))

        st.markdown("**Latest draws**")
        show = draws.tail(10).iloc[::-1].copy()
        show["draw_date"] = pd.to_datetime(show["draw_date"]).dt.strftime("%a %d %b %Y")
        st.dataframe(show[["draw_date", "n1", "n2", "n3", "n4", "n5", "n6", "additional"]], hide_index=True,
                     width="stretch")
        with st.expander("Correct the latest draw"):
            lr = draws.iloc[-1]
            st.write(f"Remove the latest draw ({pd.Timestamp(lr['draw_date']):%d %b %Y}: "
                     f"{[int(lr[f'n{i}']) for i in range(1, 7)]} + {int(lr['additional'])}) so you can enter it again?")
            if st.checkbox("Yes, remove it") and st.button("Remove latest draw"):
                delete_last()
                toto_changed(load_store())
                st.session_state["flash"] = ("info", "Latest draw removed and your next move updated.")
                st.cache_data.clear()
                st.rerun()
        st.caption(f"A copy of the original file is kept as `{backup_path().name}`.")

    with t_hist:
        lr = draws.iloc[-1]
        latest = [int(lr[f"n{i}"]) for i in range(1, 7)]
        default = [int(nm_df.iloc[0][f"n{i}"]) for i in range(1, 7)] if nm_df is not None else latest
        pick = st.multiselect("Six numbers (a set from your next move, a draw result or your own ticket)",
                              list(range(1, 50)), default=default, max_selections=6)
        if len(pick) == 6:
            hits = past_matches(draws, pick, min_shared=3)
            if sorted(pick) == sorted(latest):
                hits = hits[hits["draw_number"] != lr["draw_number"]]
            st.markdown(balls(sorted(pick)), unsafe_allow_html=True)
            st.write(f"**{len(hits)}** past draws share 3 or more of these numbers.")
            if len(hits):
                show_h = hits.copy()
                show_h["draw_date"] = pd.to_datetime(show_h["draw_date"]).dt.strftime("%a %d %b %Y")
                st.dataframe(show_h, hide_index=True, width="stretch")
            st.caption(f"Sharing 3+ numbers with a past draw is common in a fair game: across {len(draws)} draws "
                       f"about {p_share_at_least(3) * len(draws):.1f} such matches are typical for any six numbers "
                       f"({p_any_earlier(3, len(draws)):.0%} of sets have at least one).")
        else:
            st.caption("Pick six numbers.")

        st.markdown("**Fair play check: the whole draw history**")
        rep = cached_repeat_report(tuple(draws["draw_number"]), draws)
        st.markdown(f"Pairs of draws sharing 3+ numbers: **{rep['pairs3_real']}** in the real history, "
                    f"**{rep['pairs3_expected']:.0f}** in a perfectly fair game. The history matches a fair game.")
        st.dataframe(rep["best_table"].rename(columns={"random draws (average)": "fair game (average)"}),
                     hide_index=True, width="stretch")

    with t_model:
        toto_model(draws, bundle)


def toto_axis_mirror(draws):
    nums = q_numbers(db_key(), "toto")
    if nums.empty:
        st.info("No TOTO data in the database yet.")
        return
    last_d = nums["draw_date"].max()
    last = nums[nums["draw_date"] == last_d].sort_values(["prize", "position"], ascending=[False, True])
    st.markdown(f"**Latest draw · {nice(last_d)}**")
    st.markdown(LEGEND, unsafe_allow_html=True)
    cells = "".join(f'<div><span class="ball {"add" if r.prize == "additional" else ""}">{int(r.number)}</span>'
                    f'{ram(r.number, 2)}</div>' for r in last.itertuples())
    st.markdown(f'<div class="card"><div class="tm">{cells}</div></div>', unsafe_allow_html=True)

    st.markdown("**Number check**")
    n = st.selectbox("Pick a number (1–49)", list(range(1, 50)), index=26, key="toto_check")
    number_check("toto", f"{n:02d}")

    st.markdown("**All TOTO numbers with metrics**")
    c1, c2 = st.columns(2)
    prizes = c1.pills("Numbers", ["main", "additional"], default=["main", "additional"], selection_mode="multi",
                      format_func=PRIZE_LABEL.get, key="toto_prz")
    roots = c2.pills("Root", list(range(1, 10)), selection_mode="multi", key="toto_root")
    view = nums[nums["prize"].isin(prizes or ["main", "additional"])]
    if roots:
        view = view[view["root"].isin(roots)]
    cols = ["draw_date", "draw_number", "prize", "number", "digit_sum", "root", "axis", "mirror"]
    st.dataframe(view[cols], hide_index=True, width="stretch", height=380)
    st.download_button("Download (CSV)", view[cols].to_csv(index=False), "toto_axis_mirror.csv", "text/csv",
                       width="stretch")
    with st.expander("Axis & Mirror reference chart (01–89)"):
        chart_tab()


def toto_model(draws, bundle):
    if bundle is not None:
        m = bundle["metadata"]
        st.subheader(m["best_model_label"])
        st.markdown(f"Trained on **{m['training_data']['n_draws']} draws** ({m['training_data']['date_min']} → "
                    f"{m['training_data']['date_max']}), updated {m['created_at'].replace('T', ' ').replace('Z', ' UTC')}.")
        t, e = m["test_metrics"], m["expected_random"]
        st.metric(f"Avg hits in top 10 · {m['test_period']['n_draws']} unseen draws", f"{t['hits@10']:.2f}",
                  f"{t['hits@10'] - e['hits@10']:+.2f} vs baseline {e['hits@10']:.2f}")
        lb_path = DEFAULT_ARTIFACT_DIR / "leaderboard.csv"
        if lb_path.exists():
            lb = pd.read_csv(lb_path)
            lb = lb[lb["split"] == "test"].sort_values("hits@10", ascending=False)
            st.markdown("**All algorithms on the unseen draws**")
            st.dataframe(lb[["label", "hits@6", "hits@10", "roc_auc"]].round(3), hide_index=True, width="stretch")
        trained_to = pd.Timestamp(m["training_data"]["date_max"])
        n_untrained = int((pd.to_datetime(draws["draw_date"]) > trained_to).sum())
        st.markdown("**Update model**")
        st.write(f"{n_untrained} new draw(s) are ready to learn from (a few seconds)." if n_untrained
                 else "The model knows every draw.")
        if st.button("Update model", disabled=not n_untrained or running, width="stretch"):
            if toto_changed(draws):
                st.session_state["flash"] = ("success", "Model updated. Your next move is ready.")
                st.rerun()
    st.caption("The prediction model is built for TOTO only (6 numbers from 1–49). 4D results are stored in the "
               "same database and analysed on the 4D page.")
    with st.expander("Full benchmark (occasional)"):
        st.write("Re-tests all 11 algorithms on your full history and rebuilds the model (about 3 minutes, in the "
                 "background with a progress bar at the top). Useful after many new draws.")
        if st.button("Run full benchmark", disabled=running):
            start_retrain()
            st.rerun()


# ============================================================================ 4D
def fourd_card_html(r: pd.Series, compact: bool = False, title: str = "") -> str:
    """4D draw: 1st/2nd/3rd, starter and consolation prizes; with R/A/M chips unless ``compact``."""
    chips = (lambda num: "") if compact else (lambda num: ram(num, 4))
    grid = "fd-grid sm" if compact else "fd-grid"

    def tile(label, num):
        return f'<div class="fd-tile"><div class="lbl">{label}</div><div class="fd-num">{num}</div>{chips(num)}</div>'

    def cells(prefix):
        return "".join(f'<div class="fd-cell"><div class="n">{r[f"{prefix}_{i}"]}</div>{chips(r[f"{prefix}_{i}"])}</div>'
                       for i in range(1, 11) if r.get(f"{prefix}_{i}"))

    return (f'<div class="card"><div class="cardhead"><b>{title}{nice(r["draw_date"])}</b>'
            f'<span class="tag">Draw {int(r["draw_number"])}</span></div>'
            f'<div class="fd-top">{tile("1st", r["first"])}{tile("2nd", r["second"])}{tile("3rd", r["third"])}</div>'
            f'<div class="sec">Starter prizes</div><div class="{grid}">{cells("starter")}</div>'
            f'<div class="sec">Consolation prizes</div><div class="{grid}">{cells("consolation")}</div></div>')


def fourd_draw_card(r: pd.Series):
    st.markdown(fourd_card_html(r), unsafe_allow_html=True)


def follow_ups(sv: pd.DataFrame, key: str) -> int:
    """How often the axis/mirror of a drawn number was itself drawn in a later draw."""
    base = sv if key == "axis" else sv[sv["number"] != sv["mirror"]]
    later = sv[["draw_id", "number"]].rename(columns={"draw_id": "later", "number": key})
    hits = base[["draw_id", key]].merge(later, on=key)
    return int((hits["later"] > hits["draw_id"]).sum())


def fourd_page():
    st.markdown("## 🔢 4D")
    draws = q_fourd(db_key())
    if draws.empty:
        st.info("No 4D results yet. Tap **Get new results** at the top to download them from Singapore Pools "
                "(the first download takes about 10 minutes, later ones only fetch new draws).")
        return
    st.caption(f"{len(draws)} draws · {nice(draws['draw_date'].iloc[-1])} → {nice(draws['draw_date'].iloc[0])} · "
               f"next draw {nice(next_fourd_date(draws['draw_date'].iloc[0]))}")
    labels = [f"{nice(d)} · #{int(n)}" for d, n in zip(draws["draw_date"], draws["draw_number"])]
    i = st.selectbox("Draw", range(len(draws)), format_func=lambda k: labels[k], key="fd_pick",
                     label_visibility="collapsed")
    st.markdown(LEGEND, unsafe_allow_html=True)
    fourd_draw_card(draws.iloc[i])

    t_check, t_hist, t_stats, t_chart = st.tabs(["Number check", "History", "Stats", "Axis & Mirror chart"])
    nums = q_numbers(db_key(), "4d")

    with t_check:
        n = st.text_input("Your 4D number", value=draws.iloc[i]["first"], max_chars=4, key="fd_check",
                          placeholder="e.g. 0725")
        if n.strip().isdigit():
            number_check("4d", n.strip().zfill(4))
        else:
            st.caption("Enter up to four digits.")

    with t_hist:
        c1, c2 = st.columns([3, 2])
        prizes = c1.pills("Prize", db.FOURD_PRIZES, default=db.FOURD_PRIZES, selection_mode="multi",
                          format_func=PRIZE_LABEL.get, key="fd_prz")
        dmin, dmax = pd.Timestamp(nums["draw_date"].min()).date(), pd.Timestamp(nums["draw_date"].max()).date()
        rng = c2.date_input("Period", (max(dmin, dmax - timedelta(days=90)), dmax), min_value=dmin, max_value=dmax,
                            format="DD/MM/YYYY", key="fd_rng")
        c3, c4 = st.columns([3, 2])
        roots = c3.pills("Root", list(range(0, 10)), selection_mode="multi", key="fd_root")
        has = c4.text_input("Number contains", max_chars=4, placeholder="e.g. 25", key="fd_has")
        view = nums[nums["prize"].isin(prizes or db.FOURD_PRIZES)]
        if isinstance(rng, (tuple, list)) and len(rng) == 2:
            view = view[(view["draw_date"] >= str(rng[0])) & (view["draw_date"] <= str(rng[1]))]
        if roots:
            view = view[view["root"].isin(roots)]
        if has.strip().isdigit():
            view = view[view["number"].str.contains(has.strip(), regex=False)]
        cols = ["draw_date", "draw_number", "prize", "number", "root", "axis", "mirror", "front", "back",
                "front_axis", "front_mirror", "back_axis", "back_mirror"]
        st.write(f"**{len(view):,}** numbers from **{view['draw_id'].nunique()}** draws")
        st.dataframe(view[cols].assign(prize=view["prize"].map(PRIZE_LABEL)), hide_index=True, width="stretch",
                     height=420)
        d1, d2 = st.columns(2)
        d1.download_button("Download filtered (CSV)", view[cols].to_csv(index=False), "4d_axis_mirror.csv",
                           "text/csv", width="stretch")
        d2.download_button("Download all draws (CSV)", draws.drop(columns=["draw_id"]).to_csv(index=False),
                           "4d_results.csv", "text/csv", width="stretch")

    with t_stats:
        prz = st.pills("Prizes counted", db.FOURD_PRIZES, default=["1st", "2nd", "3rd"], selection_mode="multi",
                       format_func=PRIZE_LABEL.get, key="fd_stat_prz")
        sv = nums[nums["prize"].isin(prz or db.FOURD_PRIZES)]
        st.markdown(f"**Root of winning numbers** · {len(sv):,} numbers")
        rc = sv["root"].value_counts().reindex(range(10), fill_value=0)
        st.bar_chart(pd.DataFrame({"numbers": rc.values}, index=[str(k) for k in rc.index]), height=220,
                     x_label="root", y_label="numbers")
        st.caption("Roots 1–9 are equally common among all 10,000 4D numbers (1,111 each, root 0 only for 0000), "
                   "so in a fair draw the bars should be roughly level.")
        a, b = st.columns(2)
        with a:
            st.markdown("**Numbers drawn more than once**")
            rep = sv.groupby("number").agg(times=("number", "size"), last=("draw_date", "max"))
            rep = rep[rep["times"] > 1].sort_values(["times", "last"], ascending=False).reset_index()
            st.dataframe(rep, hide_index=True, width="stretch", height=300)
        with b:
            st.markdown("**Most common back pairs**")
            bp = sv.groupby("back").size().sort_values(ascending=False).head(20).rename("times").reset_index()
            st.dataframe(bp, hide_index=True, width="stretch", height=300)
        st.caption(f"Follow-ups in the selected prizes: a number's **axis** won in a later draw "
                   f"{follow_ups(sv, 'axis')} time(s), its **mirror** {follow_ups(sv, 'mirror')} time(s) "
                   "(palindromes like 1221 left out of the mirror count).")

    with t_chart:
        chart_tab()


# ============================================================================ Data page
def data_page():
    st.markdown("## 🗄 Data & updates")
    st.markdown("**Daily update**")
    auto = st.toggle("Get new results automatically when I open the app", value=load_settings()["auto_update"],
                     help="TOTO is drawn Mon & Thu 9:30pm, 4D Wed, Sat & Sun 6:30pm (Singapore time). When a draw's "
                          "result should be online but is not saved yet, DrawSense downloads it as soon as you open "
                          "the app, then updates the model and your next move.")
    if auto != load_settings()["auto_update"]:
        save_settings(auto_update=auto)
        st.rerun()
    with st.expander("Run the update every day without opening the app (Windows Task Scheduler)"):
        st.write("This runs the same update (both games, database, model, next move) every evening at 10:30pm:")
        st.code('schtasks /Create /SC DAILY /ST 22:30 /TN "DrawSense update" /TR '
                '"cmd /c cd /d E:\\Client\\toto\\toto_scraper && uv run toto-ml etl"', language="powershell")
        st.caption("Run it once in PowerShell. Remove it later with `schtasks /Delete /TN \"DrawSense update\"`.")

    st.markdown("**Update log**")
    hist = db.etl_history(20)
    if len(hist):
        hist = hist.assign(game=hist["game"].str.upper(), ok=hist["ok"].map({1: "✓", 0: "✗"}),
                           when=hist["started_at"].map(ago))
        st.dataframe(hist[["when", "game", "ok", "added", "n_draws", "last_draw_date", "message"]],
                     hide_index=True, width="stretch")
    else:
        st.caption("No updates run yet.")

    st.markdown("**Database · drawsense.db**")
    st.write(f"`{db.DB_PATH}` holds both games. Filter any table with `game = 'toto'` or `game = '4d'`.")
    a, b = st.columns(2)
    a.dataframe(q_summary(db_key()), hide_index=True, width="stretch")
    b.dataframe(db.table_counts(), hide_index=True, width="stretch")
    if db.DB_PATH.exists():
        st.download_button("Download drawsense.db", db.DB_PATH.read_bytes(), "drawsense.db",
                           "application/vnd.sqlite3", width="stretch")
    if st.button("Rebuild database from the CSV files", width="stretch"):
        st.session_state["flash"] = ("success", f"Database rebuilt: {db.sync_all()}")
        st.cache_data.clear()
        st.rerun()


# ============================================================================ Home
def toto_latest_html(r: pd.Series) -> str:
    nums = [int(r[f"n{i}"]) for i in range(1, 7)]
    g1 = r.get("group1_prize")
    winners = r.get("g1_winning_shares")
    prize = ""
    if pd.notna(g1):
        who = (f"{int(winners)} winner(s)" if pd.notna(winners) and winners else "no winner · snowballs")
        prize = f'<div class="prize">Group 1 prize <b>${g1:,.0f}</b> · {who}'
        if pd.notna(r.get("g2_share_amount")):
            prize += f' · Group 2 ${r["g2_share_amount"]:,.0f} each'
        prize += "</div>"
    return (f'<div class="card"><div class="cardhead"><b>TOTO · {nice(r["draw_date"])}</b>'
            f'<span class="tag">Draw {int(r["draw_number"])}</span></div>'
            f'<div>{balls(nums)} {balls([int(r["additional"])], "add")}</div>'
            f'<div class="setmeta">6 winning numbers + additional (dashed)</div>{prize}</div>')


def next_caption(game: str) -> str:
    f = fresh[game]
    if f["next"] is None:
        return ""
    if f["missing"]:
        return f"The {nice(f['next'])} result is out but not saved yet: tap **Get new results** at the top."
    return f"Next draw: {nice(f['next'])}, {DRAW_TIME[game]}"


def home_page():
    if st.query_params.get("game") == "4d":  # old links: ?game=4d
        st.switch_page(PAGES["4d"])
    draws = load_store()
    bundle, nm_df, nm_meta, r4, marks = toto_context(draws)
    show_strong_summary(marks, table=False)

    # TOTO next move | 4D next move, lined up under the two strong-number boxes
    if nm_df is not None:
        toto_col = (f'<div class="movehead">TOTO next move · {nice(nm_meta["next_draw_date"])}</div>'
                    f'<div class="movesub">From the TOTO model ({nm_meta["based_on"]["n_draws"]} draws) · 6 numbers + additional (dashed)</div>'
                    + model_cards_html(nm_df, marks, one=True, meta=nm_meta, hide=HOME_HIDE_TOTO))
    else:
        toto_col = ('<div class="movehead">TOTO next move</div><div class="movesub">No model yet: open TOTO → '
                    'Model and run the full benchmark once.</div>')
    if r4.get("ok"):
        used = r4["based_on_4d"]
        src = f"{len(used)} draws, {pd.Timestamp(used[0]['draw_date']):%d %b} – {pd.Timestamp(used[-1]['draw_date']):%d %b}"
        nxt = f" · {nice(nm_meta['next_draw_date'])}" if nm_meta else ""
        fourd_col = (f'<div class="movehead">4D next move{nxt}</div>'
                     f'<div class="movesub">TOTO numbers from the 4D draws of the last 30 days ({src}) · 6 + additional (dashed)</div>'
                     + fourd_inspired_cards(r4, marks, one=True, hide=HOME_HIDE_FOURD))
    else:
        fourd_col = ('<div class="movehead">4D next move</div><div class="movesub">'
                     f'{html.escape(r4.get("reason", "No 4D results yet."))}</div>')
    st.markdown(f'<div class="stronggrid"><div>{toto_col}</div><div>{fourd_col}</div></div>', unsafe_allow_html=True)


# ============================================================================ Results page
def results_page():
    """Latest TOTO and 4D results and the recent draws of both games."""
    st.markdown("## 📋 Results")
    toto_res, fourd = q_toto_results(db_key()), q_fourd(db_key())
    st.markdown('<div class="h2">Latest results</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        if len(toto_res):
            st.markdown(toto_latest_html(toto_res.iloc[0]), unsafe_allow_html=True)
            st.caption(next_caption("toto"))
        else:
            st.info("No TOTO results yet.")
        st.page_link(PAGES["toto"], label="All TOTO results, predictions & tools →")
    with c2:
        if len(fourd):
            st.markdown(fourd_card_html(fourd.iloc[0], compact=True, title="4D · "), unsafe_allow_html=True)
            st.caption(next_caption("4d"))
        else:
            st.info("No 4D results yet. Tap **Get new results** above (the first download takes about 10 minutes).")
        st.page_link(PAGES["4d"], label="All 4D results, number check & stats →")

    st.markdown('<div class="h2">Recent draws</div>', unsafe_allow_html=True)
    t1, t2 = st.tabs(["TOTO", "4D"])
    with t1:
        st.dataframe(toto_results_table(toto_res.head(10)).iloc[:, :6], hide_index=True, width="stretch",
                     column_config=MONEY)
    with t2:
        recent = fourd.head(10)
        st.dataframe(pd.DataFrame({"Date": recent["draw_date"].map(nice), "Draw": recent["draw_number"],
                                   "1st": recent["first"], "2nd": recent["second"], "3rd": recent["third"]}),
                     hide_index=True, width="stretch")

    st.markdown('<div class="h2">More</div>', unsafe_allow_html=True)
    with st.container(horizontal=True, gap="small"):
        st.page_link(PAGES["toto"], label="TOTO: all results", icon="🎱")
        st.page_link(PAGES["4d"], label="4D: any draw & stats", icon="🔢")
        st.page_link(PAGES["data"], label="Data, daily update & log", icon="🗄")


# ============================================================================ My numbers page
def my_numbers_page():
    st.markdown("## 🧮 My numbers")
    st.caption("Type your own numbers, separated by commas. Each one is worked out like a 4D number "
               "(817 → 0817 → pairs 08 and 17, plus their axis and mirror) and turned into 6 TOTO numbers + 1 "
               "additional.")
    text = st.text_input("Your numbers", key="my_nums", placeholder="e.g. 817, 230, 4519")
    values, bad = fourd_inspired.parse_values(text)
    if bad:
        st.warning("Skipped (use 1 to 4 digits each): " + ", ".join(bad))
    if not values:
        return
    draws = load_store()
    r = strength.my_numbers(draws, values)
    green, gold = r["green"], r["gold"]
    tips = r["tips"]
    st.markdown(
        f'<div class="card"><div class="cardhead"><span class="rank">6 + 1</span>'
        f'<span class="tag">From {len(values)} number{"s" if len(values) != 1 else ""}</span></div>'
        f'<div>{balls(r["numbers"], strong=r["strong"], tips=tips, pad=True, best=green)}'
        f'{plus_additional(r["additional"])}</div>'
        f'<div class="setmeta">Green: {" · ".join(f"{n:02d}" for n in green)} &nbsp; '
        f'Gold: {" · ".join(f"{n:02d}" for n in gold)}</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="strongnote">Of the 6, the 2 strongest blink green and the next one is gold. Strength '
                'is the weight from your numbers (40%), times drawn in the last 20 TOTO draws (20%) and being the '
                'axis or mirror of the last TOTO draw (10%). Hover over a ball for the reason.</div>',
                unsafe_allow_html=True)
    if r["moved"]:
        st.caption("Drawn in the last 2 TOTO draws, so swapped for the stronger neighbour (+1 / −1): "
                   + ", ".join(f"{old:02d} → {new:02d}" for new, old in sorted(r["moved"].items())))
    if r["from_input"] < 7:
        st.info(f"Your numbers give only {r['from_input']} TOTO numbers (1–49); the rest are the strongest TOTO "
                "numbers by recent form. Add more numbers for a fuller result.")
    rows = []
    for v in values:
        for p_ in (v[:2], v[2:]):
            m = metrics(p_, 2)
            rows.append({"Number": v, "Pair": p_, "Axis": m["axis"], "Mirror": m["mirror"]})
    w, stg = r["weights"], r["strength"]
    top = sorted((n for n in w if w[n] > 0), key=lambda n: (-w[n], -stg[n], n))
    with st.expander("How it was worked out"):
        st.markdown("Pair itself counts 1, its axis and mirror ½ each; only 1–49 are kept. The 6 heaviest are "
                    "the set and the 7th is the additional (equal weights: the stronger TOTO number first).")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.dataframe(pd.DataFrame({"Number": [f"{n:02d}" for n in top], "Weight": [w[n] for n in top],
                                   "Strength": [round(stg[n] * 100) for n in top]}),
                     hide_index=True, width="stretch",
                     column_config={"Strength": st.column_config.ProgressColumn(
                         "Strength", min_value=0, max_value=100, format="%d")})


# ============================================================================ navigation
PAGES = {
    "home": st.Page(home_page, title="Home", icon="🏠", default=True),
    "results": st.Page(results_page, title="Results", icon="📋", url_path="results"),
    "toto": st.Page(toto_page, title="TOTO", icon="🎱", url_path="toto"),
    "4d": st.Page(fourd_page, title="4D", icon="🔢", url_path="4d"),
    "mine": st.Page(my_numbers_page, title="My numbers", icon="🧮", url_path="my-numbers"),
    "data": st.Page(data_page, title="Data", icon="🗄", url_path="data"),
}
page = st.navigation(list(PAGES.values()), position="hidden")
with st.container(horizontal=True, gap="small"):
    for p in PAGES.values():
        st.page_link(p, label=f"**{p.title}**" if p.title == page.title else p.title, icon=p.icon)
page.run()
