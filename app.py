# Streamlit app: term-deposit call prioritizer
# Run locally:  streamlit run app.py      (needs bank_xgboost_pipeline.pkl in the same folder)
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Term Deposit Call Prioritizer", page_icon="📞", layout="wide")

BG, MINT, GOLD, TEXT = "#063332", "#79DCC8", "#E9C46A", "#F3FAF8"
st.markdown(f"""
<style>
.stApp {{ background-color: {BG}; color: {TEXT}; }}
h1, h2, h3, label, p, span, div {{ color: {TEXT}; }}
[data-testid="stMetricValue"] {{ color: {GOLD}; }}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load("bank_xgboost_pipeline.pkl")


model = load_model()
threshold = 0.45                                   # profit-optimal threshold from the notebook
prep = model.named_steps["prep"]
order = list(prep.feature_names_in_)               # exact column order the model was trained on
enc = prep.named_transformers_["cat"]
ui = {"categorical": {c: [str(v) for v in cats] for c, cats in zip(enc.feature_names_in_, enc.categories_)},
      "numeric": {"age": {"min": 17, "max": 98, "median": 38}}}
base_rate = 0.1127

st.title("Term Deposit Call Prioritizer")
st.caption("Predicts how likely a customer is to subscribe BEFORE the call, so agents can call the most promising "
           "customers first. Decision support only: a person decides who gets called.")

tab1, tab2 = st.tabs(["Score one customer", "Score a list (CSV)"])

# ---------------- single customer ----------------
with tab1:
    c1, c2, c3 = st.columns(3)
    cat = ui["categorical"]; num = ui["numeric"]
    with c1:
        st.subheader("Customer")
        age = st.slider("Age", int(num["age"]["min"]), int(num["age"]["max"]), int(num["age"]["median"]))
        job = st.selectbox("Job", cat["job"])
        marital = st.selectbox("Marital status", cat["marital"])
        education = st.selectbox("Education", cat["education"])
        default = st.selectbox("Credit default", cat["default"])
        housing = st.selectbox("Housing loan", cat["housing"])
        loan = st.selectbox("Personal loan", cat["loan"])
    with c2:
        st.subheader("Contact plan")
        contact = st.selectbox("Contact method", cat["contact"])
        month = st.selectbox("Month", cat["month"])
        day = st.selectbox("Day of week", cat["day_of_week"])
        campaign = st.slider("Contacts in this campaign (including this one)", 1, 20, 1)
        poutcome = st.selectbox("Outcome of previous campaign", cat["poutcome"])
        previous = st.slider("Contacts before this campaign", 0, 7, 0)
        contacted = st.checkbox("Contacted in a previous campaign (days since last contact known)", value=False)
        pdays = st.slider("Days since last contact", 0, 27, 6) if contacted else np.nan
    with c3:
        st.subheader("Economy at time of call")
        PRESETS = {  # medians from the 2008-2010 data
            "Low-rate economy (2009-10 style; 24.5% of calls converted)":
                (-1.8, 92.893, -46.2, 1.268, 5099.1),
            "High-rate economy (2008 style; 4.8% of calls converted)":
                (1.4, 93.918, -41.8, 4.958, 5228.1)}
        preset = st.selectbox("Economic scenario", list(PRESETS))
        pe, pc, pq, pr, pn = PRESETS[preset]
        emp = st.number_input("Employment variation rate", value=pe, key=f"e{preset}")
        cpi = st.number_input("Consumer price index", value=pc, key=f"c{preset}")
        cci = st.number_input("Consumer confidence index", value=pq, key=f"q{preset}")
        eur = st.number_input("Euribor 3-month rate", value=pr, key=f"r{preset}")
        nre = st.number_input("Number employed (thousands)", value=pn, key=f"n{preset}")
        st.caption("The model leans heavily on these. Pick the scenario that matches today's economy, "
                   "then adjust the numbers if needed.")

    row = pd.DataFrame([{
        "age": age, "job": job, "marital": marital, "education": education, "default": default,
        "housing": housing, "loan": loan, "contact": contact, "month": month, "day_of_week": day,
        "campaign": campaign, "pdays": pdays, "previous": previous, "poutcome": poutcome,
        "emp.var.rate": emp, "cons.price.idx": cpi, "cons.conf.idx": cci, "euribor3m": eur,
        "nr.employed": nre, "pdays_contacted": int(contacted)}])[order]

    prob = float(model.predict_proba(row)[0, 1])
    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted subscription score", f"{prob:.1%}")
    m2.metric("Average customer", f"{base_rate:.1%}")
    m3.metric("Recommendation", "CALL" if prob >= threshold else "LOWER PRIORITY")
    st.caption(f"Calling threshold: {threshold:.2f}. The score is a ranking signal, not a literal probability: "
               "class weighting inflates it above the real subscription rate. Lower priority means "
               "'call later,' not 'never call.'")

# ---------------- batch ----------------
with tab2:
    st.write("Upload a CSV with the same pre-call columns as the original dataset "
             "(`age, job, marital, education, default, housing, loan, contact, month, day_of_week, campaign, "
             "pdays, previous, poutcome, emp.var.rate, cons.price.idx, cons.conf.idx, euribor3m, nr.employed`). "
             "Use `;` or `,` as the separator. `duration` and `y` are ignored.")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        df = pd.read_csv(up, sep=None, engine="python")
        for c in df.select_dtypes(exclude="number").columns:
            df[c] = df[c].astype(str).str.strip().str.lower()
        missing = [c for c in order if c not in df.columns and c != "pdays_contacted"]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            df["pdays"] = df["pdays"].replace(999, np.nan)
            df["pdays_contacted"] = df["pdays"].notna().astype(int)
            df["score"] = model.predict_proba(df[order])[:, 1]
            df["recommendation"] = np.where(df["score"] >= threshold, "CALL", "LOWER PRIORITY")
            out = df.sort_values("score", ascending=False)
            c1, c2 = st.columns(2)
            c1.metric("Customers scored", f"{len(out):,}")
            c2.metric("Recommended to call", f"{(out['recommendation'] == 'CALL').mean():.1%}")
            st.dataframe(out.head(200), use_container_width=True)
            st.download_button("Download ranked list", out.to_csv(index=False), "ranked_calls.csv", "text/csv")

st.divider()
with st.expander("About this model"):
    st.write("Model: tuned XGBoost trained on 41,176 historical calls from a Portuguese bank (2008-2010). "
             "On held-out data it reached ROC AUC 0.80 and found about 58% of subscribers while calling 14% of "
             "customers (about 4x better than random). The data covers the financial crisis, so scores should be "
             "re-validated before use in a different economy. Call duration is deliberately excluded because it is "
             "only known after the call.")
