"""LogPulse operator dashboard (Streamlit).

    streamlit run dashboard/app.py

Tabs: Incident queue (all incidents, sorted by risk, with a replay "as of" clock) + incident detail · System activity ·
Scorecards (dev-test, hold-out sealed) · Pipeline (graph and last run). Reads agent outputs only; never shows labels.
"""
from __future__ import annotations

import sys
from datetime import datetime, time, timedelta, timezone
from pathlib import Path

import plotly.graph_objects as go
import polars as pl
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dashboard import data as D  # noqa: E402
from agents.recommender.recommend import PRIORITY  # noqa: E402

OUT, PROCESSED = ROOT / "data" / "outputs", ROOT / "data" / "processed"
# status colours (reference palette): High = critical, Med = serious, Low = neutral grey; always shown with the word
RISK_COLOR = {"High": "#dc3c3d", "Med": "#f18a59", "Low": "#8a8a8a"}
RISK_INK = {"High": "#ffffff", "Med": "#0b0b0b", "Low": "#ffffff"}
SERIES = "#257de0"
GRID = "rgba(128,128,128,0.25)"   # hairline that works on light and dark themes

st.set_page_config(page_title="LogPulse", layout="wide")


@st.cache_data
def load():
    return D.load(OUT)


@st.cache_data
def activity():
    return D.activity(PROCESSED)


@st.cache_data
def evidence(ids: tuple):
    return D.evidence(PROCESSED, list(ids))


def badge(risk: str) -> str:
    return (f"<span style='background:{RISK_COLOR[risk]};color:{RISK_INK[risk]};padding:2px 10px;border-radius:4px;"
            f"font-weight:600'>{risk}</span>")


def style_fig(fig, h=300):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="rgba(0,0,0,0)",
                      paper_bgcolor="rgba(0,0,0,0)", hovermode="x unified", legend=dict(orientation="h", y=1.12, x=0))
    fig.update_xaxes(showgrid=False, linecolor="#c2c2c2")
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def period_lines(fig):
    for x, name in ((D.TRAIN_END, "dev-test starts"), (D.DEV_END, "hold-out (sealed for scoring)")):
        fig.add_vline(x=x, line_width=1, line_dash="dot", line_color="#666666")
        fig.add_annotation(x=x, y=1, yref="paper", text=name, showarrow=False, xanchor="left", font=dict(size=11, color="#666666"))


d = load()
if not d["order"]:
    st.error("No incidents found. Run `python graph.py` first.")
    st.stop()
first = min(D.t(x["start"]) for x in d["incidents"].values())
last = max(D.t(x["end"]) for x in d["incidents"].values())

# ------------------------------------------------------------------ sidebar: replay clock
st.sidebar.title("LogPulse")
st.sidebar.caption("Predictive incident intelligence on Blue Gene/L logs (BGL, 4.7 M lines, Jun 2005 – Jan 2006)")
mode = st.sidebar.radio("View", ["All incidents (hindsight)", "Replay: as of a moment"],
                        help="Replay shows only what the agents knew at that moment: incidents decided by then, "
                             "risk as it stood then (live upgrades included).")
asof = None
if mode.startswith("Replay"):
    if "asof" not in st.session_state:
        st.session_state.asof = datetime(2005, 11, 18, 13, 35, tzinfo=timezone.utc)   # demo: INC-0384 is decided Med, grows to 64 racks (High) 5 min later
    day = st.sidebar.date_input("Date (UTC)", st.session_state.asof.date(), min_value=first.date(), max_value=last.date())
    tm = st.sidebar.time_input("Time (UTC)", st.session_state.asof.time().replace(tzinfo=None), step=timedelta(minutes=5))
    st.session_state.asof = datetime.combine(day, tm, tzinfo=timezone.utc)
    c1, c2, c3 = st.sidebar.columns(3)
    for col, (lab, step) in zip((c1, c2, c3), (("+5 min", 5), ("+1 h", 60), ("+1 day", 1440))):
        if col.button(lab, width="stretch"):
            st.session_state.asof += timedelta(minutes=step)
            st.rerun()
    asof = st.session_state.asof
    st.sidebar.markdown(f"**Clock: {asof:%Y-%m-%d %H:%M} UTC** · period: {D.period(asof)}")

q = D.queue(d, asof)
tab_q, tab_ask, tab_a, tab_s, tab_p = st.tabs(["Incident queue", "Ask the Advisor", "System activity", "Scorecards", "Pipeline"])

# ------------------------------------------------------------------ queue + detail
with tab_q:
    if asof is not None:
        st.subheader(f"Incidents known at {asof:%Y-%m-%d %H:%M} UTC")
        recent = q.filter((pl.col("status") == "active") | (pl.col("start") >= asof - timedelta(hours=24))) if q.height else q
        show_all = st.toggle("Show older incidents too", value=False)
        view = q if show_all else recent
    else:
        st.subheader("All incidents, highest risk first")
        view = q
    if not q.height:
        st.info("No incident decided yet at this moment.")
        st.stop()
    cols = st.columns(5)
    cols[0].metric("Incidents shown", view.height)
    cols[1].metric("Active now" if asof else "Upgraded live", int((view["status"] == "active").sum()) if asof else int(view["upgraded"].sum()))
    for c, k in zip(cols[2:], ("High", "Med", "Low")):
        c.metric(f"{k} risk", int((view["risk"] == k).sum()))
    st.caption("Low means *handle later*, never hidden: in dev-test, 93–94% of incidents in every band touched a real failure; "
               "the bands rank how likely an incident is to grow.")

    pdv = view.with_columns(pl.col("start").dt.strftime("%Y-%m-%d %H:%M")).to_pandas()
    styled = pdv.style.apply(lambda s: [f"background-color:{RISK_COLOR[v]};color:{RISK_INK[v]}" for v in s], subset=["risk"])
    sel = st.dataframe(styled, hide_index=True, width="stretch", height=330, on_select="rerun",
                       selection_mode="single-row", key="queue",
                       column_config={"start": "start (UTC)", "minutes": st.column_config.NumberColumn("minutes", help="duration (so far)"),
                                      "racks": st.column_config.NumberColumn("racks", help="racks hit (so far)"),
                                      "upgraded": st.column_config.CheckboxColumn("live upgrade"),
                                      "verified": st.column_config.CheckboxColumn("evidence verified")})
    rows = sel.selection.rows if sel and sel.selection else []
    iid = pdv.iloc[rows[0]]["incident"] if rows else pdv.iloc[0]["incident"]
    iid = st.selectbox("Incident", pdv["incident"].tolist(), index=pdv["incident"].tolist().index(iid))

    x, r, rec = d["incidents"][iid], d["risk"][iid], d["recs"].get(iid, {})
    risk = D.risk_as_of(r, asof) if asof else r["risk_now"]
    st.divider()
    st.markdown(f"### {iid} &nbsp; {badge(risk)} &nbsp; {PRIORITY.get(risk, '')}", unsafe_allow_html=True)
    st.markdown(f"**{rec.get('title', '-')}** · owner: **{rec.get('owner', '-')}** · {x['start'][:16].replace('T', ' ')} → "
                f"{x['end'][11:16]} UTC · {x['n_racks']} rack(s) · {x['duration_min']:.0f} min · {x['kind']}")
    if asof and asof < D.t(x["end"]):
        st.warning("Still active at the replay clock. Racks, risk and duration above the fold are as of the clock; the recommendation "
                   "text below was written from the incident's lines up to its end.")

    left, right = st.columns([1, 1])
    with left:
        st.markdown("#### What to do (Agent 5)")
        for i, a in enumerate(rec.get("actions", []), 1):
            st.markdown(f"{i}. {a}")
        st.markdown(f"**Means:** {rec.get('means', '-')}  \n**Likely cause:** {rec.get('likely_cause', '-')}  \n"
                    f"**Urgency:** {rec.get('urgency', '-')}  \n**Why this category:** {rec.get('why_this_category', '-')}")
        if rec.get("also_seen"):
            st.markdown("**Also seen:** " + "; ".join(f"{a['title']} ({', '.join(a['templates'])})" for a in rec["also_seen"]))
        claims = rec.get("claims", [])
        n = len({c["log_id"] for c in rec.get("claims", [])} | {c.get("before_log_id") for c in rec.get("claims", [])} - {None})
        st.markdown(f"Evidence check: **{'verified' if rec.get('verified') else 'NOT verified'}**, {len(claims)} claims citing {n} distinct log line(s), "
                    f"{len(rec.get('dropped_claims', []))} dropped.")
    with right:
        st.markdown("#### Why this risk (Agent 4)")
        for s in r.get("reasons", []):
            st.markdown(f"- {s}")
        live = [e for e in r.get("live", []) if asof is None or D.t(e["at"]) <= asof]
        if len(live) > 1:
            st.markdown("**Live updates:** " + " → ".join(f"{e['at'][11:16]} {e['risk']} ({e['racks_so_far']} racks)" for e in live))
        tl = D.timeline(x)
        if asof is not None:
            tl = tl.filter(pl.col("t") <= asof)
        if tl.height:
            fig = go.Figure(go.Scatter(x=tl["t"].to_list(), y=tl["racks so far"].to_list(), mode="lines+markers",
                                       line=dict(color=SERIES, width=2, shape="hv"), marker=dict(size=8),
                                       hovertemplate="%{x|%H:%M} UTC<br>%{y} racks so far<extra></extra>"))
            fig.update_yaxes(title="racks hit so far", rangemode="tozero")
            st.plotly_chart(style_fig(fig, 220), width="stretch", theme="streamlit")

    st.markdown("#### Threads (Agent 3)")
    st.dataframe(pl.DataFrame([{k: t[k] for k in ("template_id", "text", "lines", "racks", "component", "first_log_id")}
                               for t in x["threads"]]).to_pandas() if x["threads"] else None,
                 hide_index=True, width="stretch")
    st.markdown("#### Evidence: the cited log lines")
    ids = tuple(sorted({c["log_id"] for c in rec.get("claims", [])} | {c.get("before_log_id") for c in rec.get("claims", [])} - {None}))
    ev = evidence(ids)
    if ev.height:
        st.dataframe(ev.with_columns(pl.col("ts").dt.strftime("%Y-%m-%d %H:%M:%S")).to_pandas(), hide_index=True, width="stretch")

# ------------------------------------------------------------------ advisor
with tab_ask:
    from agents.advisor.chat import Advisor, api_key, make_client
    from agents.advisor.tools import Context

    st.subheader("Ask the Advisor" + (f" (as of {asof:%Y-%m-%d %H:%M} UTC)" if asof else ""))
    st.caption("An LLM answers with the agents' tools. Every log id, rack, node and incident it names is checked against the logs "
               "before you see it; failed checks are shown, never hidden." + (" In replay, the tools only know what was known at the clock." if asof else ""))
    if not api_key():
        st.info('No LLM key found. Set it once in PowerShell, then restart the dashboard:\n\n'
                '`[Environment]::SetEnvironmentVariable("GROQ_API_KEY", "<your key>", "User")`')
    else:
        examples = ["Which incidents are High risk right now and what should I do first?" if asof else
                    "Why is INC-0384 High risk and what should the owner do?",
                    "Has the problem in INC-0384 happened before on the same racks?",
                    "What were the most common error messages in the hour before 2005-11-18 13:40?"]
        pick = st.selectbox("Example questions", [""] + examples)
        q_text = st.text_area("Question", value=pick, height=80)
        if st.button("Ask", type="primary") and q_text.strip():
            with st.spinner("Looking it up..."):
                try:
                    adv = Advisor(make_client(), Context(data_dir=PROCESSED, out_dir=OUT, as_of=asof))
                    st.session_state.setdefault("qa", []).insert(0, {"q": q_text, **adv.ask(q_text)})
                except Exception as e:                                  # network / quota / bad key: show, don't crash
                    st.error(f"The Advisor failed: {type(e).__name__}: {e}")
        for item in st.session_state.get("qa", []):
            st.markdown(f"**Q:** {item['q']}")
            st.markdown(item["answer"])
            if item["verified"]:
                st.success(f"Evidence check passed · {len(item['tool_calls'])} tool calls · {item['fixes']} correction(s) · {item['model']}")
            else:
                st.warning("Evidence check FAILED - treat with care:\n- " + "\n- ".join(item["problems"]))
            with st.expander("Tool calls"):
                st.json(item["tool_calls"])
            st.divider()

# ------------------------------------------------------------------ system activity
with tab_a:
    st.subheader("System activity")
    act = activity()
    if asof is not None:
        act = act.filter(pl.col("ts") <= asof)
    fig = go.Figure(go.Scatter(x=act["ts"].to_list(), y=act["error lines"].to_list(), mode="lines",
                               line=dict(color=SERIES, width=1.5), hovertemplate="%{x|%Y-%m-%d %H:00}<br>%{y:,} error lines<extra></extra>"))
    fig.update_yaxes(title="error lines per hour")
    period_lines(fig)
    st.markdown("**Error lines per hour** (all racks)")
    st.plotly_chart(style_fig(fig, 280), width="stretch", theme="streamlit")

    pdays = D.per_day(d)
    if asof is not None:
        pdays = pdays.filter(pl.col("day") <= asof.date())
    pdays = (pdays.with_columns(pl.col("day").dt.truncate("1w").alias("week")).group_by("week", "risk").agg(pl.col("len").sum())
             .sort("week"))
    fig = go.Figure()
    for k in ("High", "Med", "Low"):
        s = pdays.filter(pl.col("risk") == k)
        fig.add_bar(x=s["week"].to_list(), y=s["len"].to_list(), name=f"{k} risk", marker_color=RISK_COLOR[k],
                    marker_line=dict(width=0), hovertemplate=f"week of %{{x|%d %b %Y}}<br>%{{y}} {k}<extra></extra>")
    fig.update_layout(barmode="stack", bargap=0.25)
    fig.update_yaxes(title="incidents per week")
    period_lines(fig)
    st.markdown("**Incidents per week by risk** (final risk)")
    st.plotly_chart(style_fig(fig, 300), width="stretch", theme="streamlit")
    with st.expander("Table view"):
        st.dataframe(pdays.pivot(on="risk", index="week", values="len").fill_null(0).to_pandas(), hide_index=True, width="stretch")

# ------------------------------------------------------------------ scorecards
with tab_s:
    st.subheader("How well it works (dev-test, 1 Nov – 21 Dec 2005; final hold-out still sealed)")
    s, rc, ec = d["strict"] or {}, d["risk_card"] or {}, d["rec_card"] or {}
    a2 = s.get("agent2_a2-0.5_all", {})
    rnd = s.get("random_time_shifted_avg20", {})
    tiles = [("Failures detected", f"{a2.get('detected', 0):.1%}", "strict rules: alert on the failing rack"),
             ("Alerts on a real failure", f"{a2.get('alerts_right', 0):.1%}", f"random alerts: {rnd.get('alerts_right', 0):.1%}"),
             ("Incidents per day", "2.43", "from 20,415 log lines per day"),
             ("Risk ranking AUC (Agent 4)", f"{rc.get('ordinal_auc_escalated', 0):.2f}", "random bands, 95th pct: 0.58"),
             ("Right failure category (Agent 5)", f"{ec.get('dev', {}).get('main_eq_first_failure', 0):.0%}",
              f"majority guess: {ec.get('dev', {}).get('baseline_majority_category', 0):.0%}")]
    for col, (lab, val, ctx) in zip(st.columns(5), tiles):
        col.metric(lab, val)
        col.caption(ctx)
    dev = ec.get("dev", {})
    st.caption("Honest limits: BGL gives little warning before failures (early warning 9%), so risk ranks incidents rather than "
               "forecasting them. Scorecards use labels for grading only; no agent reads them.")
    if rc.get("agent4"):
        st.markdown("**Agent 4 bands (dev-test)**")
        st.dataframe(pl.DataFrame([{"band": k, "incidents": v["n"], "escalated": f"{v['escalation_rate']:.0%}",
                                    "median racks": v["median_racks"]} for k, v in rc["agent4"].items()]).to_pandas(), hide_index=True)
    if dev:
        st.markdown("**Agent 5 category vs labelled failures**")
        tr = ec.get("train", {})
        keys = [("main_eq_first_failure", "main category = first labelled failure"), ("baseline_majority_category", "baseline: majority category"),
                ("main_in_labelled_set", "main category among labelled ones"), ("coverage_known_cause", "known cause category")]
        st.dataframe(pl.DataFrame([{"measure": lab, "training": f"{tr.get(k, 0):.1%}", "dev-test": f"{dev.get(k, 0):.1%}"} for k, lab in keys]).to_pandas(),
                     hide_index=True)
    if d["pipeline_md"]:
        with st.expander("End-to-end scorecard (full)"):
            st.markdown(d["pipeline_md"])

# ------------------------------------------------------------------ pipeline
with tab_p:
    st.subheader("The agents (LangGraph)")
    st.graphviz_chart("""digraph { rankdir=LR; node [shape=box, style=rounded, fontname=Helvetica];
      A1 [label="Agent 1\\nlog analyst"]; A2 [label="Agent 2\\nanomaly detector"]; A3 [label="Agent 3\\ncorrelator"];
      A4 [label="Agent 4\\nrisk"]; A5 [label="Agent 5\\nrecommender"]; C [label="evidence\\nchecker"]; R [label="report"];
      A1 -> A2 [label="ok"]; A2 -> A3 [label="anomalies"]; A3 -> A4 [label="incidents"]; A4 -> A5; A5 -> C;
      C -> A5 [label="problems\\n(max 2 repairs)"]; C -> R [label="clean"];
      A1 -> R [label="error", style=dashed]; A2 -> R [label="quiet", style=dashed]; A3 -> R [label="none", style=dashed] }""")
    sm = d["summary"] or {}
    if sm.get("trace"):
        st.markdown("**Last run**")
        st.code("\n".join(sm["trace"]), language=None)
    if d["evidence_check"]:
        st.markdown("**Evidence check rounds:** " + "; ".join(f"round {h['round']}: {h['problems']} problems" for h in d["evidence_check"]))
