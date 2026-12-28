"""AutoCPS-Shield final demonstration interface. Model unchanged from R3."""
from pathlib import Path
import time
import json
import uuid
import sqlite3
from datetime import datetime, timezone
from collections import Counter

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.model_selection import train_test_split
from model import FEATURES, LABELS, SCENARIOS, STAGES, make_data, evaluate, select_event, validate_event
from storage import save_run, save_evaluation, records, authorized

st.set_page_config(page_title="AutoCPS-Shield", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")
st.markdown("""<style>
[data-testid="stMainBlockContainer"], .block-container {max-width:none; padding:3.05rem 1.65rem .6rem;}
[data-testid="stSidebar"] {min-width:265px;}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap:.7rem;}
[data-testid="stMain"] [data-testid="stVerticalBlock"] {gap:.85rem;}
.hero-wrap {padding-bottom:10px;}
.hero {background:#092b48;color:white;padding:8px 20px;border-radius:10px;}
.hero-title {font-size:29px;font-weight:700;line-height:1.25;margin:0 0 3px;}
.hero-sub {font-size:14px;color:#d1e9fa;line-height:1.4;}
.st-key-simulation_controls[data-testid="stVerticalBlock"], .st-key-simulation_controls [data-testid="stVerticalBlock"]{gap:.42rem!important;}
.st-key-vehicle_visual [data-testid="stImage"] {width:100%;}
.st-key-vehicle_visual img {width:100%;max-height:min(24.5vh,232px);object-fit:contain;background:#0a1c37;border-radius:8px;}
.pipe {padding-bottom:10px;display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:8px;}
.step {text-align:center;padding:7px 3px;border-radius:8px;font-size:13px;line-height:1.45;color:#172c42;background:#e8eef4;border-bottom:4px solid #a4b2c1;}
.step b {font-size:14px;}.step-icon {font-size:20px;line-height:1.2;}
.active {background:#dbeafe;border-color:#2563eb;box-shadow:0 0 0 2px #93c5fd inset;}
.done {background:#dcfce7;border-color:#15803d}.failed {background:#fee2e2;border-color:#b91c1c}
.assessment-wrap {padding-bottom:10px;}
.assessment {padding:10px 15px;border-radius:8px;line-height:1.4;border-left:5px solid;font-size:15px;}
.assessment b {font-size:17px;}
.review {background:#fff1d6;color:#754400;border-color:#d97706}.monitor {background:#e1f4ee;color:#145842;border-color:#16805b}
[data-testid="stMetric"] {background:#f4f7fb;color:#17324c;border:1px solid #dbe3ec;border-radius:8px;padding:9px 14px;}
[data-testid="stMetricLabel"] {color:#42576e;} [data-testid="stMetricValue"] {font-size:1.65rem;color:#17324c;}
.st-key-clear_result button {background:#b43b42;color:white;border-color:#b43b42;}
.st-key-clear_result button:hover {background:#923039;color:white;border-color:#923039;}
.st-key-run_sim button,.st-key-details_toggle button {background:#2165a7;color:white;border-color:#2165a7;}
.st-key-run_sim button:hover,.st-key-details_toggle button:hover {background:#194f84;color:white;border-color:#194f84;}
.st-key-feedback_toggle button {background:#167b72;color:white;border-color:#167b72;}
.st-key-feedback_toggle button:hover {background:#11645c;color:white;border-color:#11645c;}
.footer {border-top:1px solid #dbe3ec;text-align:center;padding:6px 6px 1px;line-height:1.36;font-size:12px;color:#52647a;}
.footer strong {font-size:12.5px;color:inherit;font-weight:600;}
.footer a {color:#2165a7;text-decoration:none;}
.footer a:hover {text-decoration:underline;}
.section-title {font-size:17px;font-weight:650;margin:0;line-height:1.3;padding:3px 0 5px;}
@media(max-height:850px) and (min-width:1001px){[data-testid="stMain"] [data-testid="stVerticalBlock"]{gap:.72rem;} .hero-wrap{padding-bottom:9px;} .step{padding:6px 3px;} [data-testid="stMetric"]{padding:7px 14px;} .footer{padding:5px 6px 1px;}}
@media(max-width:1000px){.pipe{grid-template-columns:repeat(3,minmax(0,1fr));}}
@media(max-width:700px){[data-testid="stMainBlockContainer"],.block-container{padding:3.7rem .85rem .75rem;}.hero-title{font-size:24px;}.step b{font-size:12px;}}
</style>""", unsafe_allow_html=True)

def now():
    return datetime.now(timezone.utc).isoformat()

def short_id(value):
    return str(value or "—")[:8].upper()

def date_only(value):
    try:
        parsed = pd.to_datetime(value, utc=True, errors="coerce")
        if pd.isna(parsed):
            return "—"
        return parsed.strftime("%b %d, %Y")
    except (ValueError, TypeError, AttributeError):
        return "—"

def pipeline(slot, active=-1, done=0, failed=False):
    cells = []
    for i, (icon, name, _) in enumerate(STAGES):
        css = "done" if i < done else ("failed" if failed and i == active else "active" if i == active else "")
        status = "✓ Complete" if i < done else ("Failed" if failed and i == active else "Processing" if i == active else "Waiting")
        cells.append(f'<div class="step {css}"><span class="step-icon">{icon}</span><br><b>{i+1}. {name}</b><br>{status}</div>')
    slot.markdown('<div class="pipe">' + "".join(cells) + "</div>", unsafe_allow_html=True)

def clear_result():
    for key in ("result","panel","feedback_done"):
        st.session_state.pop(key,None)

def toggle_panel(name):
    st.session_state["panel"] = None if st.session_state.get("panel")==name else name

def title(subtitle):
    st.markdown('<div class="hero-wrap"><div class="hero"><div class="hero-title">AutoCPS-Shield</div><div class="hero-sub">' + subtitle + '</div></div></div>', unsafe_allow_html=True)

def record_details(r, table):
    if table == "runs":
        left, right = st.columns(2)
        with left:
            st.caption("Simulation ID"); st.text(short_id(r.get("id")))
            st.caption("Date"); st.text(date_only(r.get("created_at")))
            st.caption("Security scenario"); st.write(r.get("scenario", "—"))
        with right:
            st.caption("Recommendation"); st.text(r.get("recommendation", "—"))
            st.caption("Events evaluated / flagged"); st.text(f'{r.get("total", "—")} / {r.get("flagged", "—")}')
            st.caption("Flagging rate")
            total, flagged = r.get("total", 0), r.get("flagged", 0)
            st.text(f"{flagged/total:.1%}" if total else "—")
        settings, metrics = r.get("settings", {}), r.get("metrics", {})
        detail = [
            ("Random seed", settings.get("seed", "—")),
            ("Simulated network events", settings.get("count", "—")),
            ("Simulated threat activity", f'{settings["fraction"]:.1%}' if "fraction" in settings else "—"),
            ("Expected anomaly rate", f'{settings["expected"]:.1%}' if "expected" in settings else "—"),
            ("Training / holdout split", "70% / 30%"),
            ("Selected anomaly score", r.get("score", "—")),
        ] + [(label, f"{metrics[key]:.3f}" if key in metrics else "—")
             for key, label in [("precision","Synthetic precision"),("recall","Synthetic recall"),("f1","Synthetic F1 score")]]
        st.dataframe(pd.DataFrame(detail, columns=["Measurement", "Value"]).astype(str), hide_index=True, use_container_width=True)
    else:
        left, right = st.columns(2)
        with left:
            st.caption("Evaluation ID"); st.text(short_id(r.get("id")))
            st.caption("Simulation ID"); st.text(short_id(r.get("run_id")))
            st.caption("Date"); st.text(date_only(r.get("created_at")))
        with right:
            st.caption("Professional background"); st.text(r.get("role", "—"))
            st.caption("Evaluation rating"); st.text(f'{r.get("rating", "—")} / 5')
            st.caption("Further research interest"); st.text(r.get("interest", "—"))
        st.caption("Evaluation type (self-reported)")
        st.text(r.get("evaluation_type", "Not specified"))
        st.markdown("**Evaluation comments**")
        st.text(r.get("comments") or "No comments provided.")

def records_table(rows, table):
    if not rows:
        st.info("No records yet.")
        return
    flat = pd.json_normalize(rows).fillna("")
    safe = flat.apply(lambda col: col.map(lambda v: "'" + v if isinstance(v,str) and v.lstrip().startswith(("=","+","-","@")) else v))
    x, y = st.columns(2)
    x.download_button("Export CSV", safe.to_csv(index=False), file_name=table+".csv", mime="text/csv", key=table+"csv", use_container_width=True)
    y.download_button("Export JSON", json.dumps(rows, indent=2), file_name=table+".json", mime="application/json", key=table+"json", use_container_width=True)
    if table == "runs":
        fields = {"id":"Simulation ID","created_at":"Date","scenario":"Security scenario","total":"Evaluated","flagged":"Flagged","recommendation":"Recommendation"}
    else:
        fields = {"run_id":"Simulation ID","created_at":"Date","role":"Professional background","rating":"Rating (1–5)","comments":"Evaluation comments","interest":"Further research interest","evaluation_type":"Evaluation type"}
    display = flat.reindex(columns=list(fields)).fillna("").copy()
    if "evaluation_type" in display:
        display["evaluation_type"] = display["evaluation_type"].replace("", "Not specified")
    for k in ("id","run_id"):
        if k in display:
            display[k] = display[k].map(short_id)
    display["created_at"] = display["created_at"].map(date_only)
    display = display.rename(columns=fields)
    query = st.text_input("Search records", key=table+"search", placeholder="Search by date, scenario, rating or ID")
    if query:
        display = display[display.astype(str).apply(lambda row: row.str.contains(query, case=False, regex=False).any(), axis=1)]
    config = {"Evaluation comments": st.column_config.TextColumn("Evaluation comments", width="large")} if table == "feedback" else {}
    st.dataframe(display, hide_index=True, use_container_width=True,
                 height=min(300, 36 * (len(display)+1) + 3), column_config=config)
    if display.empty:
        st.caption("No matching records.")
        return
    with st.expander("View individual " + ("simulation" if table == "runs" else "evaluation")):
        selected = st.selectbox("Select record", list(display.index),
                    format_func=lambda i: short_id(rows[i].get("id"))+" · "+str(rows[i].get("scenario", rows[i].get("role","Evaluation"))),
                    key=table+"select")
        record_details(rows[selected], table)

def analytics(runs, feedback, ratings):
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Security Assessment Outcomes**")
        outcomes = Counter(r.get("recommendation","Unknown") for r in runs)
        if runs:
            labels = ["MONITOR","REVIEW"]
            labels += sorted(set(outcomes)-set(labels))
            colors = [{"MONITOR":"#16805b","REVIEW":"#d97706"}.get(s,"#94a3b8") for s in labels]
            fig = go.Figure(go.Pie(labels=[f"{s.title()} ({outcomes[s]})" for s in labels], values=[outcomes[s] for s in labels], hole=.63,
                                   marker=dict(colors=colors), sort=False, textinfo="percent",insidetextorientation="horizontal",textfont=dict(color="white",size=13),
                                   hovertemplate="%{label}: %{value} simulations (%{percent})<extra></extra>"))
            fig.update_layout(height=245, margin=dict(l=10,r=10,t=8,b=5), showlegend=True,
                legend=dict(orientation="h", x=.5, xanchor="center", y=-.04, yanchor="top"),
                annotations=[dict(text=f"<b>{len(runs)}</b><br>Simulations", x=.5,y=.5,showarrow=False,font=dict(size=15))])
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar":False})
        else:
            st.info("No stored simulations yet.")
    with c2:
        st.markdown("**Evaluation Rating Distribution**")
        if ratings:
            counts = [ratings.count(v) for v in range(1,6)]
            fig = go.Figure(go.Bar(y=[str(v) for v in range(1,6)], x=counts, orientation="h",
                                  marker_color="#2165a7", text=counts, textposition="auto",
                                  hovertemplate="Rating %{y}: %{x} evaluations<extra></extra>"))
            fig.update_layout(height=245, margin=dict(l=8,r=16,t=8,b=32), xaxis=dict(title="Evaluations",dtick=1,range=[0,max(counts)+max(1,max(counts)*.16)]),
                              yaxis=dict(title="Rating (1–5)",type="category",categoryorder="array",categoryarray=["1","2","3","4","5"]))
            st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})
        else:
            st.info("No evaluation ratings yet.")
    st.caption("Based on stored synthetic simulations and voluntary evaluations. Interest is self-reported; ratings do not establish model effectiveness.")

with st.sidebar:
    page = st.radio("Workspace", ["Simulation", "Administrator"], key="workspace")
    if page == "Simulation":
        st.header("Simulation settings")
        count = st.slider("Number of Simulated Network Events",300,3000,1100,100,help="Total synthetic events; 70% training and 30% testing.", on_change=clear_result)
        fraction = st.slider("Simulated Threat Activity (%)",2,30,10,help="Expected proportion of artificially introduced anomalies.", on_change=clear_result)
        expected = st.slider("ML Expected Anomaly Rate (%)",2,30,10,help="Isolation Forest contamination setting; not measured detection sensitivity.", on_change=clear_result)
        seed = int(st.number_input("Random seed",0,99999,42,on_change=clear_result))
        pace = st.select_slider("Animation pace",["Fast","Normal","Slow"],value="Normal")

if page == "Administrator":
    title("Private research dashboard")
    if not authorized(st.session_state.get("admin_secret","")):
        with st.form("admin_login"):
            password = st.text_input("Administrator password",type="password")
            login = st.form_submit_button("Access dashboard", type="primary")
        if login:
            if authorized(password):
                st.session_state["admin_secret"] = password
                st.rerun()
            else:
                st.error("Incorrect administrator password.")
        st.stop()
    password = st.session_state["admin_secret"]
    with st.sidebar:
        if st.button("Administrator logout",key="admin_logout",use_container_width=True):
            st.session_state.pop("admin_secret",None)
            st.rerun()
    runs, feedback = records(password,"runs"), records(password,"feedback")
    ratings = [int(r["rating"]) for r in feedback if isinstance(r.get("rating"),(int,float)) and r["rating"] in (1,2,3,4,5)]
    interested = sum(str(r.get("interest","")).lower() in ("yes","possibly") for r in feedback)
    a,b,c,d = st.columns(4)
    a.metric("Stored simulations",len(runs)); b.metric("Evaluations received",len(feedback))
    c.metric("Average rating",f"{sum(ratings)/len(ratings):.2f} / 5" if ratings else "—")
    d.metric("Collaboration interest",interested if feedback else "—",help="Number of evaluations answering Yes or Possibly; not confirmed collaboration.")
    tabs = st.tabs(["Simulation records","Independent evaluations","Research analytics"])
    with tabs[0]:
        records_table(runs,"runs")
    with tabs[1]:
        st.caption("Evaluation type is self-reported. Earlier records without a type are not classified as independent.")
        records_table(feedback,"feedback")
    with tabs[2]:
        analytics(runs,feedback,ratings)
    st.stop()

# Leaving the administrator workspace clears its local session credential.
st.session_state.pop("admin_secret",None)
title("Research Prototype | Simulated Vehicle Security Environment")
st.markdown('<div class="section-title">Simulation Test</div>',unsafe_allow_html=True)
a,b = st.columns([1,1.15],gap="medium",vertical_alignment="center")
with a, st.container(key="vehicle_visual"):
    st.image(str(Path(__file__).parent/"assets/connected_vehicle.png"),use_container_width=True)
with b, st.container(key="simulation_controls"):
    scenario = st.radio("1 · Select security scenario", list(SCENARIOS), on_change=clear_result)
    consent = st.checkbox("Allow anonymous simulation records to be saved for research.")
    st.markdown("**2 · Run security assessment**")
    x,y = st.columns(2)
    run = x.button("▶ Run Simulation",type="primary",use_container_width=True,key="run_sim")
    if y.button("↻ Clear displayed results",use_container_width=True,key="clear_result"):
        st.session_state.pop("result",None)
        st.session_state.pop("panel",None)
        st.session_state.pop("feedback_done",None)
        st.rerun()

st.markdown('<div class="section-title">Security Pipeline</div>',unsafe_allow_html=True)
slot, progress = st.empty(), st.empty()
if run:
    for key in ("result","panel","feedback_done"):
        st.session_state.pop(key,None)
    try:
        for i in range(6):
            pipeline(slot,i,i)
            progress.progress(i/6,text=STAGES[i][1])
            time.sleep({"Fast":.15,"Normal":.45,"Slow":.9}[pace])
            if i == 0:
                data = make_data(seed,count,fraction/100)
                _,idx = train_test_split(range(len(data)),test_size=.30,random_state=seed,stratify=data["synthetic_label"])
                event = select_event(data.iloc[idx],scenario)
                if event is None:
                    raise ValueError("No matching scenario in the test data. Try a larger event count or another seed.")
            elif i == 1:
                validate_event(event)
            elif i == 2:
                holdout,baseline,metrics = evaluate(seed,count,fraction/100,expected/100)
                event = holdout.loc[holdout.event_id==event["event_id"]].iloc[0].to_dict()
            elif i == 3:
                comparisons = {k:{"value":float(event[k]),"normal_mean":float(baseline[k]["mean"])} for k in FEATURES}
            elif i == 4:
                recommendation = "REVIEW" if event["flagged"] else "MONITOR"
            elif i == 5:
                r = {"id":uuid.uuid4().hex,"created_at":now(),"version":"5.0-final","scenario":scenario,
                     "recommendation":recommendation,"total":len(holdout),"flagged":int(holdout.flagged.sum()),
                     "score":float(event["anomaly_score"]),"event":event,"metrics":metrics,"comparisons":comparisons,
                     "settings":{"seed":seed,"count":count,"fraction":fraction/100,"expected":expected/100},
                     "saved":bool(consent)}
                r = json.loads(json.dumps(r,default=lambda x:x.item() if hasattr(x,"item") else str(x)))
                if consent:
                    save_run(r)
                st.session_state["result"] = r
        pipeline(slot,done=6)
        progress.empty()
    except Exception as exc:
        pipeline(slot,i,i,True)
        progress.empty()
        st.error(f"Simulation stopped at {STAGES[i][1]}: {exc}")
elif "result" in st.session_state:
    pipeline(slot,done=6)
else:
    pipeline(slot)

if "result" in st.session_state:
    r = st.session_state["result"]
    review = r["recommendation"] == "REVIEW"
    st.markdown('<div class="assessment-wrap"><div class="assessment '+("review" if review else "monitor")+'"><b>'+("REVIEW REQUIRED" if review else "MONITOR")+'</b><br>'+("Unusual synthetic telemetry flagged for review. Further investigation is recommended." if review else "Selected telemetry was not flagged; continued monitoring is recommended.")+'</div></div>',unsafe_allow_html=True)
    a,b,c = st.columns(3)
    a.metric("Events evaluated",r["total"]); b.metric("Events flagged",r["flagged"]); c.metric("Event flagging rate",f'{r["flagged"]/r["total"]:.1%}')
    # Only collapsed actions occupy the screenshot; an opened panel uses full width.
    x,y = st.columns(2)
    panel = st.session_state.get("panel")
    x.button("View Technical Details"+("  ▴" if panel=="details" else "  ▾"),key="details_toggle",use_container_width=True,on_click=toggle_panel,args=("details",))
    y.button(("Evaluation submitted" if st.session_state.get("feedback_done") else "Submit Evaluation Feedback")+("  ▴" if panel=="feedback" else "  ▾"),key="feedback_toggle",use_container_width=True,on_click=toggle_panel,args=("feedback",))
    panel = st.session_state.get("panel")
    if panel == "details":
        with st.container(border=True):
            st.markdown("**Technical Details (Optional)**")
            st.caption(f'Scenario: {r["scenario"]} · Selected event anomaly score: {r["score"]:.3f}')
            m1,m2,m3 = st.columns(3)
            m1.metric("Precision",f'{r["metrics"]["precision"]:.3f}')
            m2.metric("Recall",f'{r["metrics"]["recall"]:.3f}')
            m3.metric("F1 score",f'{r["metrics"]["f1"]:.3f}')
            st.dataframe(pd.DataFrame([{"Measurement":LABELS[k][0],"Selected event":round(v["value"],3),"Normal training mean":round(v["normal_mean"],3)}
                         for k,v in r["comparisons"].items()]),hide_index=True,use_container_width=True)
            st.caption("Controlled offline synthetic telemetry; no live vehicle connection, verified vulnerability assessment or active enforcement. The model uses a 70/30 training/test split. Anomalies are not confirmed attacks; anomaly scores are not probabilities. Baseline differences are descriptive, not causal explanations. Synthetic metrics do not establish real-world detection performance.")
    elif panel == "feedback":
        with st.container(border=True):
            if st.session_state.get("feedback_done"):
                st.success("Thank you for your feedback! Your evaluation has been successfully submitted.")
                if st.button("Close feedback",key="close_feedback"):
                    st.session_state.pop("panel",None)
                    st.rerun()
            else:
                st.markdown("**Prototype Evaluation**")
                st.caption("Feedback is available only through the local administrator dashboard. Participation is optional. Do not include personal or confidential information.")
                with st.form("feedback_"+r["id"]):
                    a,b = st.columns(2)
                    role = a.selectbox("Professional or academic background",["Prefer not to say","Research","Engineering","Academia","Cybersecurity","Student","Other"])
                    evaluation_type = b.selectbox("Evaluation type",["Not specified","Independent evaluation","Development / internal test"])
                    rating = st.radio("Overall evaluation rating (1–5)",[1,2,3,4,5],horizontal=True,index=None)
                    comments = st.text_area("Evaluation comments",max_chars=2000,placeholder="Share your observations or recommendations...")
                    interest = st.selectbox("Interested in further research or collaboration?",["Prefer not to say","Yes","Possibly","No"])
                    permission = st.checkbox("I agree to store this feedback and the associated simulation record and allow anonymized use in research documentation or exhibits.")
                    submit = st.form_submit_button("Submit Evaluation",type="primary",use_container_width=True)
                if submit:
                    if not permission or rating is None:
                        st.warning("Please select a rating and provide consent before submitting.")
                    else:
                        try:
                            save_evaluation(r,{"id":uuid.uuid4().hex,"run_id":r["id"],"created_at":now(),"role":role,"rating":rating,"comments":comments,
                                               "interest":interest,"evaluation_type":evaluation_type})
                            r["saved"] = True
                            st.session_state["feedback_done"] = True
                            st.toast("Thank you for your evaluation!",icon="✅")
                            st.rerun()
                        except sqlite3.IntegrityError:
                            st.warning("Feedback has already been submitted for this simulation.")
                        except (OSError, sqlite3.Error):
                            st.error("Feedback could not be saved. Please try again.")

st.markdown("""<div class="footer"><strong>Advancing Connected Vehicle and Cyber-Physical Systems Security Through Machine Learning</strong><br>
Research &amp; Collaboration: <a href="mailto:cavornu1@gmail.com">cavornu1@gmail.com</a><br>© 2026 Christian Avornu</div>""",unsafe_allow_html=True)
