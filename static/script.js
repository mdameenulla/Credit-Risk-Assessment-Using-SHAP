/* Credit Risk Assessment - front-end logic (vanilla JS, no dependencies)
 *
 * Talks to the FastAPI endpoint defined in main.py:
 *   POST /predict  { 11 LoanApplication fields }
 *   ->  { default_probability, default_prediction, threshold, Result }
 */
(() => {
  "use strict";

  /* ---------------------------------------------------------------- config */
  // Served by FastAPI (same origin) -> relative URL. Opening index.html straight from disk
  // (file://) falls back to the default local uvicorn address. Override with ?api=http://host:port
  const params = new URLSearchParams(location.search);
  const API_BASE = (params.get("api") || (location.protocol === "file:" ? "http://127.0.0.1:8000" : "")).replace(/\/$/, "");
  const PREDICT_URL = `${API_BASE}/predict`;
  const TIMEOUT_MS = 15000;

  /* Field rules. `min`/`max` = hard limits (invalid input, blocks submit).
     `train` = range the model saw during training (soft warning only). */
  const FIELDS = {
    person_age:                 { label: "Age", type: "int", min: 18, max: 100, train: [20, 94] },
    person_income:              { label: "Annual income", type: "float", gt: 0, train: [4000, 250000], trainNote: "Most training incomes are under $250k" },
    person_home_ownership:      { label: "Home ownership", type: "select" },
    person_emp_length:          { label: "Employment length", type: "float", min: 0, train: [0, 41] },
    loan_intent:                { label: "Loan purpose", type: "select" },
    loan_grade:                 { label: "Loan grade", type: "select" },
    loan_amnt:                  { label: "Loan amount", type: "float", gt: 0, train: [500, 35000] },
    loan_int_rate:              { label: "Interest rate", type: "float", gt: 0, max: 100, train: [5.42, 23.22] },
    cb_person_cred_hist_length: { label: "Credit history length", type: "int", min: 0, train: [2, 30] },
  };
  const PCT_TRAIN_MAX = 0.83;

  /* Example applicants (percent-of-income is derived, never typed) */
  const PRESETS = {
    low:        { person_age: 34, person_income: 85000, person_home_ownership: "MORTGAGE", person_emp_length: 8, loan_intent: "EDUCATION", loan_grade: "A", loan_amnt: 8000,  loan_int_rate: 7.5,  cb_person_default_on_file: "N", cb_person_cred_hist_length: 9 },
    borderline: { person_age: 26, person_income: 73000, person_home_ownership: "RENT",     person_emp_length: 3, loan_intent: "PERSONAL",  loan_grade: "B", loan_amnt: 20000, loan_int_rate: 12.53, cb_person_default_on_file: "N", cb_person_cred_hist_length: 2 },
    high:       { person_age: 23, person_income: 28000, person_home_ownership: "RENT",     person_emp_length: 1, loan_intent: "MEDICAL",   loan_grade: "D", loan_amnt: 12000, loan_int_rate: 15.5,  cb_person_default_on_file: "Y", cb_person_cred_hist_length: 2 },
  };

  /* ------------------------------------------------------------- DOM refs */
  const $ = (id) => document.getElementById(id);
  const form = $("loan-form");
  const card = $("result-card");
  const els = {
    submit: $("submit-btn"), edit: $("edit-btn"), reset: $("reset-btn"),
    pct: $("pct-income"), notice: $("range-notice"),
    updated: $("updated-at"), verdict: $("verdict"),
    prob: $("prob-value"), delta: $("prob-delta"), thr: $("thr-value"),
    curve: $("curve"), marker: $("marker"), thrLine: $("thr-line"),
    placeholder: $("placeholder"), error: $("error-box"),
    flagsWrap: $("flags-wrap"), flags: $("flags"),
    payloadWrap: $("payload-wrap"), payload: $("payload"),
  };

  const fmtMoney = (n) => "$" + Number(n).toLocaleString("en-US", { maximumFractionDigits: 0 });
  const fmtPct = (x, d = 1) => (x * 100).toFixed(d) + "%";

  /* ---------------------------------------------------------- form values */
  function readNumber(name) {
    const raw = form.elements[name].value.trim();
    return raw === "" ? null : Number(raw);
  }

  function computePct() {
    const amt = readNumber("loan_amnt"), inc = readNumber("person_income");
    if (amt == null || inc == null || !(inc > 0) || !(amt > 0)) return null;
    return Math.round((amt / inc) * 100) / 100; // 2 dp, same precision as the training data
  }

  function updatePct() {
    const pct = computePct();
    els.pct.textContent = pct == null ? "—" : Math.round(pct * 100) + "%";
    els.pct.classList.toggle("is-high", pct != null && pct >= 0.3);
    return pct;
  }

  /* ----------------------------------------------------------- validation */
  function setMsg(name, text, kind) {
    const msg = form.querySelector(`.msg[data-for="${name}"]`);
    if (!msg) return;
    msg.textContent = text || "";
    msg.className = "msg" + (name === "loan_percent_income" ? " msg--block" : "") + (kind ? ` is-${kind}` : "");
    const field = form.elements[name] && form.elements[name].closest(".field");
    if (field) field.classList.toggle("is-invalid", kind === "error");
  }

  /** Returns { ok, payload, warnings[] } and paints inline messages. */
  function validate() {
    const payload = {};
    const warnings = [];
    let ok = true;
    let firstBad = null;

    for (const [name, rule] of Object.entries(FIELDS)) {
      setMsg(name, "");
      const el = form.elements[name];
      const raw = el.value.trim();
      const fail = (m) => { setMsg(name, m, "error"); ok = false; firstBad = firstBad || el; };

      if (raw === "") { fail(rule.type === "select" ? "Please choose an option." : "This field is required."); continue; }
      if (rule.type === "select") { payload[name] = raw; continue; }

      const v = Number(raw);
      if (!Number.isFinite(v)) { fail("Enter a valid number."); continue; }
      if (rule.type === "int" && !Number.isInteger(v)) { fail("Use a whole number."); continue; }
      if (rule.min != null && v < rule.min) { fail(`Must be at least ${rule.min}.`); continue; }
      if (rule.max != null && v > rule.max) { fail(`Must be at most ${rule.max}.`); continue; }
      if (rule.gt != null && !(v > rule.gt)) { fail(`Must be greater than ${rule.gt}.`); continue; }
      payload[name] = v;

      if (rule.train && (v < rule.train[0] || v > rule.train[1])) {
        const msg = `Outside the range the model was trained on (${rule.train[0].toLocaleString()}–${rule.train[1].toLocaleString()}).`;
        setMsg(name, msg, "warn");
        warnings.push(`${rule.label} = ${v.toLocaleString()}`);
      }
    }

    // cross-field rules
    const age = payload.person_age;
    if (age != null && payload.person_emp_length != null && payload.person_emp_length > age) {
      setMsg("person_emp_length", "Employment length can't exceed age.", "error"); ok = false; firstBad = firstBad || form.elements.person_emp_length;
    }
    if (age != null && payload.cb_person_cred_hist_length != null && payload.cb_person_cred_hist_length > age) {
      setMsg("cb_person_cred_hist_length", "Credit history can't be longer than age.", "error"); ok = false; firstBad = firstBad || form.elements.cb_person_cred_hist_length;
    }

    payload.cb_person_default_on_file = form.elements.cb_person_default_on_file.value;

    const pct = computePct();
    setMsg("loan_percent_income", "");
    if (pct != null) {
      payload.loan_percent_income = pct;
      if (pct > PCT_TRAIN_MAX) {
        setMsg("loan_percent_income", `Loan is ${Math.round(pct * 100)}% of income — above the maximum seen in training (${Math.round(PCT_TRAIN_MAX * 100)}%).`, "warn");
        warnings.push(`Loan-to-income = ${Math.round(pct * 100)}%`);
      }
    }

    // notice banner for out-of-range (soft) inputs
    els.notice.hidden = warnings.length === 0 || !ok;
    if (!els.notice.hidden) {
      els.notice.textContent = "Heads up: " + warnings.join(", ") + ". The model hasn't seen inputs like this, so treat the prediction as less reliable.";
    }
    if (firstBad) firstBad.focus();
    return { ok, payload, warnings };
  }

  /* --------------------------------------------------------- risk flags */
  // Rules of thumb taken from the dataset EDA (default rate by segment). They are NOT model explanations.
  function riskFlags(p) {
    const bad = [], good = [];
    const pct = p.loan_percent_income;
    if (pct >= 0.3) bad.push(`Loan is ${Math.round(pct * 100)}% of income (≈70% of such loans defaulted in the data)`);
    else if (pct < 0.15) good.push(`Loan is only ${Math.round(pct * 100)}% of income (≈12–15% default rate)`);
    if (["D", "E", "F", "G"].includes(p.loan_grade)) bad.push(`Grade ${p.loan_grade} (grades D–G defaulted ≈59–98% of the time)`);
    else if (["A", "B"].includes(p.loan_grade)) good.push(`Grade ${p.loan_grade} (≈10–16% default rate)`);
    if (p.loan_int_rate > 14) bad.push(`Interest rate ${p.loan_int_rate}% (above 14%: ≈47%+ defaulted)`);
    if (p.cb_person_default_on_file === "Y") bad.push("Previous default on file (38% vs 18% without)");
    if (p.person_home_ownership === "RENT" || p.person_home_ownership === "OTHER") bad.push("Renter / other housing (≈31% default vs 12% mortgage, 7% own)");
    if (p.person_income < 25000) bad.push(`Income under $25k (≈52% default rate)`);
    if (p.person_emp_length < 1) bad.push("Under 1 year of employment");
    return { bad, good: good.slice(0, 2) };
  }

  /* -------------------------------------------------- curve marker maths */
  // Find the point on the SVG curve whose x equals `frac` * 300 (viewBox width) so the dot rides the line.
  function pointAtFraction(frac) {
    const path = els.curve, total = path.getTotalLength(), targetX = Math.min(Math.max(frac, 0), 1) * 300;
    let lo = 0, hi = total;
    for (let i = 0; i < 28; i++) {
      const mid = (lo + hi) / 2;
      if (path.getPointAtLength(mid).x < targetX) lo = mid; else hi = mid;
    }
    return path.getPointAtLength((lo + hi) / 2); // {x: 0..300, y: 0..100}
  }

  function placeMarker(prob, threshold) {
    const pt = pointAtFraction(prob);
    els.marker.style.left = (pt.x / 300) * 100 + "%";
    els.marker.style.top = (pt.y / 100) * 100 + "%";
    els.thrLine.style.left = threshold * 100 + "%";
    els.marker.hidden = false;
    els.thrLine.hidden = false;
  }

  /* -------------------------------------------------------- result states */
  function setState(state) { card.dataset.state = state; }

  function showIdle() {
    setState("idle");
    els.updated.textContent = "Waiting for an application";
    els.verdict.hidden = true;
    els.prob.textContent = "—"; els.thr.textContent = "—"; els.delta.innerHTML = "&nbsp;";
    els.marker.hidden = true; els.thrLine.hidden = true;
    els.placeholder.hidden = false; els.error.hidden = true;
    els.flagsWrap.hidden = true; els.payloadWrap.hidden = true;
  }

  function showLoading() {
    setState("loading");
    els.error.hidden = true;
    els.submit.disabled = true; els.submit.classList.add("is-loading");
    els.submit.querySelector(".btn-label").textContent = "Scoring";
  }
  function endLoading() {
    els.submit.disabled = false; els.submit.classList.remove("is-loading");
    els.submit.querySelector(".btn-label").textContent = "Assess Risk";
  }

  function showError(message) {
    setState("idle");
    els.updated.textContent = "Request failed";
    els.verdict.hidden = true;
    els.placeholder.hidden = true;
    els.flagsWrap.hidden = true;
    els.error.textContent = message; els.error.hidden = false;
    els.marker.hidden = true; els.thrLine.hidden = true;
    els.prob.textContent = "—"; els.thr.textContent = "—"; els.delta.innerHTML = "&nbsp;";
  }

  function showResult(payload, data) {
    const prob = Number(data.default_probability);
    const thr = Number(data.threshold);
    const high = Number(data.default_prediction) === 1;

    setState(high ? "high" : "low");
    els.updated.textContent = "Updated " + new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
    els.verdict.hidden = false;
    els.verdict.textContent = data.Result || (high ? "High Risk" : "Low Risk");
    els.verdict.className = "verdict " + (high ? "is-high" : "is-low");

    els.prob.textContent = fmtPct(prob);
    els.thr.textContent = fmtPct(thr);
    const gap = (prob - thr) * 100;
    els.delta.textContent = (gap >= 0 ? "+" : "−") + Math.abs(gap).toFixed(1) + " pts " + (gap >= 0 ? "above" : "below") + " cut-off";
    els.delta.classList.toggle("is-bad", high);

    placeMarker(prob, thr);

    els.placeholder.hidden = true; els.error.hidden = true;
    const { bad, good } = riskFlags(payload);
    els.flags.replaceChildren(
      ...bad.map((t) => Object.assign(document.createElement("li"), { textContent: t })),
      ...good.map((t) => Object.assign(document.createElement("li"), { textContent: t, className: "ok" }))
    );
    els.flagsWrap.hidden = bad.length + good.length === 0;

    els.payload.textContent = "POST " + PREDICT_URL + "\n" + JSON.stringify(payload, null, 2) + "\n\n→ response\n" + JSON.stringify(data, null, 2);
    els.payloadWrap.hidden = false;

    if (window.matchMedia("(max-width: 900px)").matches) card.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  /* ------------------------------------------------------------ API call */
  async function predict(payload) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), TIMEOUT_MS);
    try {
      const res = await fetch(PREDICT_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: ctrl.signal,
      });
      if (!res.ok) {
        let detail = `Server responded with ${res.status}.`;
        try {
          const body = await res.json();
          if (Array.isArray(body.detail)) {
            detail = body.detail.map((d) => `${(d.loc || []).slice(1).join(".")}: ${d.msg}`).join(" · ");
          } else if (body.detail) detail = String(body.detail);
        } catch (_) { /* non-JSON error body */ }
        throw new Error(detail);
      }
      return await res.json();
    } catch (err) {
      if (err.name === "AbortError") throw new Error("The request timed out. Is the API running?");
      if (err instanceof TypeError) throw new Error(`Couldn't reach the API at ${PREDICT_URL}. Start it with: uvicorn main:app --reload`);
      throw err;
    } finally {
      clearTimeout(timer);
    }
  }

  /* -------------------------------------------------------------- events */
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const { ok, payload } = validate();
    if (!ok) return;
    showLoading();
    try {
      const data = await predict(payload);
      showResult(payload, data);
    } catch (err) {
      showError(err.message);
    } finally {
      endLoading();
    }
  });

  // live: recompute loan-to-income, clear stale error on edit
  form.addEventListener("input", (e) => {
    if (e.target.name === "loan_amnt" || e.target.name === "person_income") updatePct();
    const field = e.target.closest && e.target.closest(".field");
    if (field && field.classList.contains("is-invalid")) { field.classList.remove("is-invalid"); setMsg(e.target.name, ""); }
  });

  function fillForm(values) {
    for (const [k, v] of Object.entries(values)) {
      const el = form.elements[k];
      if (!el) continue;
      el.value = v;
    }
    Object.keys(FIELDS).forEach((n) => setMsg(n, ""));
    setMsg("loan_percent_income", "");
    els.notice.hidden = true;
    updatePct();
  }

  document.querySelectorAll("[data-preset]").forEach((b) =>
    b.addEventListener("click", () => { fillForm(PRESETS[b.dataset.preset]); showIdle(); })
  );

  els.reset.addEventListener("click", () => {
    form.reset();
    Object.keys(FIELDS).forEach((n) => setMsg(n, ""));
    setMsg("loan_percent_income", "");
    els.notice.hidden = true;
    updatePct(); showIdle();
    form.elements.person_age.focus();
  });

  els.edit.addEventListener("click", () => {
    form.scrollIntoView({ behavior: "smooth", block: "start" });
    form.elements.person_age.focus({ preventScroll: true });
  });

  updatePct();
  showIdle();
})();