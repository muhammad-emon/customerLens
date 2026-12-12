/* CustomerLens — Business-Friendly SaaS Frontend Logic (app_web/static/app.js) */

const state = {
  metadata: null,
  lastPrediction: null,
  lastExpectedBill: null,
  bestSimOffer: null,
  batchRows: [],
  batchCsvContent: "",
  predictAbort: null,
  debounceTimer: null,
};

const GROUP_COLORS = ["#3b82f6", "#059669", "#dc2626", "#7c3aed"];
const GROUP_SHORT_LABELS = [
  "New Starter",
  "Loyal Saver",
  "New High-Spend",
  "Loyal VIP",
];

const ADDON_MAP = [
  ["chk_OnlineSecurity", "OnlineSecurity"],
  ["chk_OnlineBackup", "OnlineBackup"],
  ["chk_DeviceProtection", "DeviceProtection"],
  ["chk_TechSupport", "TechSupport"],
  ["chk_StreamingTV", "StreamingTV"],
  ["chk_StreamingMovies", "StreamingMovies"],
];

function $(id) {
  return document.getElementById(id);
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = String(str ?? "");
  return div.innerHTML;
}

/* -------------------------------------------------------------------------- */
/* 1. NAVIGATION & THEME                                                      */
/* -------------------------------------------------------------------------- */

function switchTab(tabName) {
  const applySwitch = () => {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      const active = panel.id === `tab-${tabName}`;
      panel.classList.toggle("active", active);
      panel.hidden = !active;
    });
    if (tabName === "simulator") {
      syncSimulatorFromForm();
      runSimulation();
    }
  };
  if (document.startViewTransition) {
    document.startViewTransition(applySwitch);
  } else {
    applySwitch();
  }
}

function initTheme() {
  const saved = localStorage.getItem("cl_v2_theme") || "light";
  const applyTheme = (mode) => {
    document.documentElement.setAttribute("data-theme", mode);
    $("themeIcon").textContent = mode === "dark" ? "☀️" : "🌙";
    $("themeLabel").textContent = mode === "dark" ? "Light Mode" : "Dark Mode";
  };
  applyTheme(saved);

  $("btnThemeToggle").addEventListener("click", () => {
    const curr = document.documentElement.getAttribute("data-theme");
    const next = curr === "dark" ? "light" : "dark";
    localStorage.setItem("cl_v2_theme", next);
    applyTheme(next);
  });
}

/* -------------------------------------------------------------------------- */
/* 2. FRIENDLY FORM <-> API PAYLOAD TRANSLATION                               */
/* -------------------------------------------------------------------------- */

function syncAddonChipStates() {
  const hasInternet = $("f_InternetService").value !== "No";
  $("addonsHint").textContent = hasInternet ? "Click to toggle services" : "Requires an Internet plan";
  ADDON_MAP.forEach(([chkId]) => {
    const chk = $(chkId);
    chk.disabled = !hasInternet;
    if (!hasInternet) chk.checked = false;
    chk.closest(".chip-toggle").classList.toggle("disabled", !hasInternet);
  });
}

function readCustomerForm() {
  syncAddonChipStates();
  const tenure = Number($("f_tenure").value || 0);
  const monthly = Number($("f_MonthlyCharges").value || 0);
  const tcRaw = $("f_TotalCharges").value;
  const total = tcRaw === "" ? Number((tenure * monthly).toFixed(2)) : Number(tcRaw);

  const phonePlan = $("ui_PhonePlan").value;
  const PhoneService = phonePlan === "none" ? "No" : "Yes";
  const MultipleLines = phonePlan === "none" ? "No phone service" : (phonePlan === "multi" ? "Yes" : "No");

  const inet = $("f_InternetService").value;
  const addons = {};
  ADDON_MAP.forEach(([chkId, apiKey]) => {
    addons[apiKey] = inet === "No" ? "No internet service" : ($(chkId).checked ? "Yes" : "No");
  });

  return {
    SeniorCitizen: Number($("f_SeniorCitizen").value),
    Partner: $("f_Partner").value,
    Dependents: $("f_Dependents").value,
    tenure,
    PhoneService,
    MultipleLines,
    InternetService: inet,
    ...addons,
    Contract: $("f_Contract").value,
    PaperlessBilling: $("f_PaperlessBilling").value,
    PaymentMethod: $("f_PaymentMethod").value,
    MonthlyCharges: monthly,
    TotalCharges: total,
  };
}

function populateCustomerForm(cust, badgeText = null) {
  if (cust.SeniorCitizen !== undefined) $("f_SeniorCitizen").value = String(Number(cust.SeniorCitizen === "Yes" || cust.SeniorCitizen === 1));
  if (cust.Partner) $("f_Partner").value = cust.Partner;
  if (cust.Dependents) $("f_Dependents").value = cust.Dependents;
  if (cust.tenure !== undefined) {
    $("f_tenure").value = String(cust.tenure);
    $("tenureValLabel").textContent = `${cust.tenure} ${Number(cust.tenure) === 1 ? "month" : "months"}`;
  }

  if (cust.PhoneService === "No") {
    $("ui_PhonePlan").value = "none";
  } else if (cust.MultipleLines === "Yes") {
    $("ui_PhonePlan").value = "multi";
  } else {
    $("ui_PhonePlan").value = "single";
  }

  if (cust.InternetService) $("f_InternetService").value = cust.InternetService;
  syncAddonChipStates();

  ADDON_MAP.forEach(([chkId, apiKey]) => {
    if (cust[apiKey] !== undefined) {
      $(chkId).checked = cust[apiKey] === "Yes";
    }
  });

  if (cust.Contract) $("f_Contract").value = cust.Contract;
  if (cust.PaperlessBilling) $("f_PaperlessBilling").value = cust.PaperlessBilling;
  if (cust.PaymentMethod) $("f_PaymentMethod").value = cust.PaymentMethod;
  if (cust.MonthlyCharges !== undefined) $("f_MonthlyCharges").value = Number(cust.MonthlyCharges).toFixed(2);
  if (cust.TotalCharges !== undefined && cust.TotalCharges !== "") {
    $("f_TotalCharges").value = Number(cust.TotalCharges).toFixed(2);
  } else {
    $("f_TotalCharges").value = (Number($("f_tenure").value) * Number($("f_MonthlyCharges").value)).toFixed(2);
  }

  const badge = $("groundTruthPill");
  if (badgeText) {
    badge.hidden = false;
    badge.textContent = badgeText;
  } else {
    badge.hidden = true;
  }
}

/* -------------------------------------------------------------------------- */
/* 3. PLAIN-ENGLISH TRANSLATORS FOR BUSINESS OWNERS                           */
/* -------------------------------------------------------------------------- */

function describeChurnReasonPlainly(factor, cust) {
  const f = factor.feature;
  const v = factor.feature_value;
  const up = factor.shap_impact > 0;

  if (f === "tenure") {
    return up
      ? `New customer (${cust.tenure} mo with us)`
      : `Long-term loyalty (${cust.tenure} mo with us)`;
  }
  if (f === "TotalCharges") {
    return up
      ? `Low lifetime history ($${Number(cust.TotalCharges).toFixed(0)} paid so far)`
      : `Strong lifetime history ($${Number(cust.TotalCharges).toFixed(0)} paid)`;
  }
  if (f === "MonthlyCharges") {
    return up
      ? `Higher monthly bill ($${Number(cust.MonthlyCharges).toFixed(2)}/mo)`
      : `Affordable monthly bill ($${Number(cust.MonthlyCharges).toFixed(2)}/mo)`;
  }
  if (f === "InternetService_Fiber optic") {
    return v === 1 ? "Fiber Optic plan (higher competition)" : "Standard non-Fiber plan";
  }
  if (f === "InternetService_No") {
    return v === 1 ? "Phone-only plan (very stable)" : "Active internet subscription";
  }
  if (f === "Contract_Two year") {
    return v === 1 ? "Protected by a 2-Year Contract" : "No 2-Year Contract lock-in";
  }
  if (f === "Contract_One year") {
    return v === 1 ? "Protected by a 1-Year Contract" : "On a flexible Month-to-month plan";
  }
  if (f === "PaymentMethod_Electronic check") {
    return v === 1 ? "Pays manually via Electronic Check" : "Uses convenient payment method";
  }
  if (f === "OnlineSecurity_Yes") {
    return v === 1 ? "Uses Online Security add-on" : "Missing Online Security add-on";
  }
  if (f === "TechSupport_Yes") {
    return v === 1 ? "Has Priority Tech Support" : "No Priority Tech Support";
  }
  if (f === "PaperlessBilling") {
    return v === 1 ? "Paperless email billing active" : "Receives printed mail statements";
  }
  return factor.display_name;
}

function buildFriendlyPlanBreakdown(cust, expectedBill) {
  const items = [];
  if (cust.PhoneService === "Yes") {
    items.push([cust.MultipleLines === "Yes" ? "Multiple Phone Lines" : "Single Phone Line", cust.MultipleLines === "Yes" ? "$25.00" : "$20.00"]);
  }
  if (cust.InternetService === "Fiber optic") {
    items.push(["Fiber Optic High-Speed Internet", "$50.00"]);
  } else if (cust.InternetService === "DSL") {
    items.push(["DSL Standard Internet", "$25.00"]);
  }
  if (cust.InternetService !== "No") {
    if (cust.StreamingTV === "Yes") items.push(["Streaming TV Pack", "+$10.00"]);
    if (cust.StreamingMovies === "Yes") items.push(["Movies Pack", "+$10.00"]);
    const fiveDollarAddons = [
      [cust.OnlineSecurity, "Online Security"],
      [cust.OnlineBackup, "Cloud Backup"],
      [cust.DeviceProtection, "Device Care"],
      [cust.TechSupport, "Priority Support"],
    ].filter(([val]) => val === "Yes");
    fiveDollarAddons.forEach(([, label]) => items.push([label, "+$5.00"]));
  }
  if (!items.length) {
    items.push(["Base Account Minimum", `$${expectedBill.toFixed(2)}`]);
  }
  return items.slice(0, 5);
}

function friendlyGroupTitle(clusterId) {
  const map = {
    0: "New Starter Subscribers",
    1: "Loyal Basic Savers",
    2: "New High-Spend Subscribers",
    3: "Loyal VIP Subscribers",
  };
  return map[clusterId] || `Customer Group ${clusterId + 1}`;
}

/* -------------------------------------------------------------------------- */
/* 4. LIVE CUSTOMER HEALTH CHECK                                              */
/* -------------------------------------------------------------------------- */

async function runLivePrediction() {
  if (state.predictAbort) state.predictAbort.abort();
  state.predictAbort = new AbortController();

  const customer = readCustomerForm();
  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ customer, include_shap: true }),
      signal: state.predictAbort.signal,
    });
    if (!res.ok) return;
    const data = await res.json();
    state.lastPrediction = data;
    renderFriendlyDashboard(data, customer);
  } catch (err) {
    if (err.name !== "AbortError") console.error(err);
  }
}

function scheduleLivePrediction() {
  clearTimeout(state.debounceTimer);
  state.debounceTimer = setTimeout(runLivePrediction, 150);
}

function renderFriendlyDashboard(data, cust) {
  const c = data.churn;
  const b = data.billing;
  const s = data.segment;
  state.lastExpectedBill = b.expected_monthly_usd;

  const probPct = c.probability_pct;
  const isAtRisk = c.prediction === "Yes";
  const isWatch = !isAtRisk && probPct >= 22;

  // --- 1. Executive Hero Action Banner ---
  const hero = $("executiveHeroBanner");
  hero.className = "action-hero " + (isAtRisk ? "hero-danger" : (isWatch ? "hero-warn" : "hero-safe"));
  if (isAtRisk) {
    $("heroStatusPill").textContent = "⚠ Retention Outreach Needed";
    $("heroHeadline").textContent = `High chance (${probPct.toFixed(0)}%) this customer could cancel soon.`;
    $("heroSubtext").textContent = b.delta_usd > 2.5
      ? `They also pay $${b.delta_usd.toFixed(2)}/mo above typical rates. Click "Build Retention Offer" to lock in loyalty.`
      : `${s.recommended_action}. Click "Build Retention Offer" to see how much risk drops.`;
  } else if (isWatch) {
    $("heroStatusPill").textContent = "● Moderate Watchlist";
    $("heroHeadline").textContent = `Moderate (${probPct.toFixed(0)}%) cancellation risk — worth a friendly check-in.`;
    $("heroSubtext").textContent = s.recommended_action;
  } else {
    $("heroStatusPill").textContent = "✓ Healthy & Loyal Account";
    $("heroHeadline").textContent = `Low (${probPct.toFixed(0)}%) chance of cancelling — account looks solid!`;
    $("heroSubtext").textContent = b.delta_usd > 2.5
      ? `Tip: Their bill is $${b.delta_usd.toFixed(2)}/mo higher than similar plans — consider a proactive loyalty credit.`
      : `${s.recommended_action}. No urgent discount required.`;
  }

  // --- 2. Card A: Cancellation Risk & Plain-English Reasons ---
  $("churnPctText").textContent = `${probPct.toFixed(0)}%`;
  const arcLen = 276.46;
  const arc = $("gaugeArc");
  arc.style.strokeDashoffset = (arcLen * (1 - Math.max(0, Math.min(1, c.probability)))).toFixed(2);
  arc.style.stroke = isAtRisk ? "var(--red)" : (isWatch ? "var(--amber)" : "var(--green)");

  const cBadge = $("churnRiskBadge");
  cBadge.textContent = isAtRisk ? "Needs Attention" : (isWatch ? "Keep an Eye On" : "Safe & Loyal");
  cBadge.className = "pill-badge " + (isAtRisk ? "pill-red" : (isWatch ? "pill-amber" : "pill-green"));

  const topReasons = (c.top_shap_factors || []).filter((f) => Math.abs(f.shap_impact) >= 0.008).slice(0, 4);
  $("friendlyChurnReasons").innerHTML = topReasons.map((f) => {
    const up = f.shap_impact > 0;
    const pts = Math.round(Math.abs(f.shap_impact) * 100);
    return `
      <li class="reason-item">
        <span>${escapeHtml(describeChurnReasonPlainly(f, cust))}</span>
        <span class="reason-tag ${up ? "bad" : "good"}">${up ? `↑ +${pts}% risk` : `↓ -${pts}% safer`}</span>
      </li>
    `;
  }).join("");

  // --- 3. Card B: Monthly Bill Fairness ---
  $("actualBillText").innerHTML = `$${b.actual_monthly_usd.toFixed(2)}<small>/mo</small>`;
  $("expectedBillText").innerHTML = `$${b.expected_monthly_usd.toFixed(2)}<small>/mo</small>`;

  const pBadge = $("priceFairnessBadge");
  const pCallout = $("pricingStatusBox");
  if (b.delta_usd > 2.5) {
    pBadge.textContent = `+$${b.delta_usd.toFixed(2)} Above Typical`;
    pBadge.className = "pill-badge pill-amber";
    pCallout.style.borderLeftColor = "var(--amber)";
    pCallout.textContent = `Paying $${b.delta_usd.toFixed(2)}/mo more than customers with the exact same services.`;
  } else if (b.delta_usd < -2.5) {
    pBadge.textContent = `-$${Math.abs(b.delta_usd).toFixed(2)} Discounted`;
    pBadge.className = "pill-badge pill-green";
    pCallout.style.borderLeftColor = "var(--primary)";
    pCallout.textContent = `Enjoying a $${Math.abs(b.delta_usd).toFixed(2)}/mo promotional discount below standard rates.`;
  } else {
    pBadge.textContent = "Fairly Priced";
    pBadge.className = "pill-badge pill-green";
    pCallout.style.borderLeftColor = "var(--green)";
    pCallout.textContent = "Great alignment — their monthly bill matches standard rates for their active services.";
  }

  const planItems = buildFriendlyPlanBreakdown(cust, b.expected_monthly_usd);
  $("friendlyBillReasons").innerHTML = planItems.map(([label, price]) => `
    <li class="reason-item">
      <span>${escapeHtml(label)}</span>
      <span class="reason-tag good">${escapeHtml(price)}</span>
    </li>
  `).join("");

  // --- 4. Card C: Customer Group & Care Tip ---
  const cid = s.cluster_id;
  $("clusterGroupBadge").textContent = GROUP_SHORT_LABELS[cid] || `Group ${cid + 1}`;
  $("personaNameText").textContent = friendlyGroupTitle(cid);
  $("personaChurnMeta").textContent = `Historical insight: About ${Math.round(s.segment_avg_churn_pct)}% of customers in this group cancel if left unchecked.`;
  $("personaActionText").textContent = s.recommended_action;
  renderFriendlyGroupMapSvg(s.map_geometry, cid);
}

function renderFriendlyGroupMapSvg(geo, activeCid) {
  if (!geo) return;
  const svg = $("clusterMapSvg");
  const W = 280, H = 136, padL = 28, padR = 14, padT = 14, padB = 22;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const xPos = (ten) => padL + (Math.max(0, Math.min(72, ten)) / 72) * plotW;
  const yPos = (mc) => padT + plotH - ((Math.max(15, Math.min(125, mc)) - 15) / 110) * plotH;

  const custX = xPos(geo.customer_point.tenure_months);
  const custY = yPos(geo.customer_point.monthly_usd);
  const activeCent = geo.centroids.find((c) => c.cluster_id === activeCid) || geo.centroids[0];

  let html = `
    <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="var(--border)" stroke-width="1"/>
    <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="var(--border)" stroke-width="1"/>
    <text x="${padL + 2}" y="${H - 5}" font-size="9" fill="var(--text-muted)">New Customer</text>
    <text x="${W - padR}" y="${H - 5}" text-anchor="end" font-size="9" fill="var(--text-muted)">Long-Term (6 yrs)</text>
    <text x="10" y="${padT + plotH / 2}" text-anchor="middle" font-size="9" fill="var(--text-muted)" transform="rotate(-90 10 ${padT + plotH / 2})">Monthly Bill</text>
    <line x1="${custX}" y1="${custY}" x2="${xPos(activeCent.tenure_months)}" y2="${yPos(activeCent.monthly_usd)}"
          stroke="${GROUP_COLORS[activeCid]}" stroke-width="1.6" stroke-dasharray="3 2"/>
  `;

  geo.centroids.forEach((c) => {
    const cx = xPos(c.tenure_months);
    const cy = yPos(c.monthly_usd);
    const col = GROUP_COLORS[c.cluster_id % 4];
    const isAct = c.cluster_id === activeCid;
    html += `
      <circle cx="${cx}" cy="${cy}" r="${isAct ? 6 : 4.5}" fill="${col}" opacity="${isAct ? 0.95 : 0.45}"/>
      <text x="${cx}" y="${cy - 8}" text-anchor="middle" font-size="8.5" font-weight="700" fill="var(--text-muted)">
        ${GROUP_SHORT_LABELS[c.cluster_id]}
      </text>
    `;
  });

  html += `
    <circle cx="${custX}" cy="${custY}" r="8" fill="${GROUP_COLORS[activeCid]}" opacity="0.24"/>
    <circle cx="${custX}" cy="${custY}" r="4.8" fill="#facc15" stroke="#0f172a" stroke-width="1.8"/>
    <text x="${Math.min(W - 38, Math.max(padL + 32, custX))}" y="${Math.max(13, custY + 14)}"
          text-anchor="middle" font-size="9" font-weight="800" fill="var(--text)">This Customer</text>
  `;
  svg.innerHTML = html;
}

/* -------------------------------------------------------------------------- */
/* 5. TAB 2: RETENTION OFFER PLANNER                                          */
/* -------------------------------------------------------------------------- */

function syncSimulatorFromForm() {
  const cust = readCustomerForm();
  $("sim_Contract").value = cust.Contract === "Month-to-month" ? "One year" : cust.Contract;
  $("sim_PaymentMethod").value = cust.PaymentMethod === "Electronic check" ? "Credit card (automatic)" : cust.PaymentMethod;
  $("sim_OnlineSecurity").value = cust.InternetService === "No" ? "No internet service" : "Yes";
  $("sim_TechSupport").value = cust.InternetService === "No" ? "No internet service" : "Yes";
  const suggestedBill = Math.max(18.25, Number((cust.MonthlyCharges - 5.0).toFixed(2)));
  $("sim_MonthlyCharges").value = suggestedBill;
  $("simBillLabel").textContent = `$${suggestedBill.toFixed(2)}/mo`;
  $("simBaselineBill").textContent = `$${cust.MonthlyCharges.toFixed(2)}/mo`;
}

async function runSimulation() {
  const customer = readCustomerForm();
  const modified_customer = {
    Contract: $("sim_Contract").value,
    PaymentMethod: $("sim_PaymentMethod").value,
    OnlineSecurity: $("sim_OnlineSecurity").value,
    TechSupport: $("sim_TechSupport").value,
    MonthlyCharges: Number($("sim_MonthlyCharges").value),
  };

  const res = await fetch("/api/simulate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ customer, modified_customer }),
  });
  if (!res.ok) return;
  const data = await res.json();

  $("simBaselinePct").textContent = `${data.baseline_churn_pct.toFixed(0)}%`;
  state.bestSimOffer = modified_customer;

  const sorted = [...data.strategies].sort((a, b) => a.after_churn_pct - b.after_churn_pct);
  $("simStrategiesList").innerHTML = data.strategies.map((st) => {
    const isBest = st.strategy_name === sorted[0].strategy_name;
    const isSafeNow = st.new_prediction === "No";
    return `
      <div class="offer-card ${isBest ? "best" : ""}">
        <div style="max-width:440px;">
          <div style="font-weight:800; font-size:14.5px;">
            ${isBest ? "★ Best Retention Option: " : ""}${escapeHtml(st.strategy_name)}
          </div>
          <p class="sub-p">${escapeHtml(st.description)}</p>
          <p class="sub-p" style="margin-top:4px;">
            New Monthly Price: <strong>$${st.new_monthly_bill_usd.toFixed(2)}/mo</strong> •
            ${isSafeNow ? "<span style='color:var(--green); font-weight:800;'>✓ Moves Customer to Safe Zone</span>" : "<span style='color:var(--amber); font-weight:700;'>Still Needs Follow-Up</span>"}
          </p>
        </div>
        <div class="offer-numbers">
          <div class="offer-num">
            <span>New Cancel Risk</span>
            <strong style="color:${isSafeNow ? "var(--green)" : "var(--red)"}">
              ${st.before_churn_pct.toFixed(0)}% → ${st.after_churn_pct.toFixed(0)}%
            </strong>
          </div>
          <div class="offer-num">
            <span>Est. Yearly Revenue Saved</span>
            <strong style="color:${st.estimated_net_annual_value_usd >= 0 ? "var(--green)" : "var(--amber)"}">
              ${st.estimated_net_annual_value_usd >= 0 ? "+$" : "-$"}${Math.abs(st.estimated_net_annual_value_usd).toFixed(0)}/yr
            </strong>
          </div>
        </div>
      </div>
    `;
  }).join("");
}

/* -------------------------------------------------------------------------- */
/* 6. TAB 3: BULK CUSTOMER LIST & CALL QUEUE                                  */
/* -------------------------------------------------------------------------- */

function renderBatchOutput(data) {
  const s = data.summary;
  // Sort highest cancellation risk first so business managers know who to call first!
  state.batchRows = [...(data.rows || [])].sort((a, b) => Number(b.Churn_Probability_Pct) - Number(a.Churn_Probability_Pct));
  state.batchCsvContent = data.csv_content || "";
  $("btnDownloadBatchCsv").disabled = !state.batchCsvContent;

  $("bTotalCust").textContent = s.total_customers.toLocaleString();
  $("bFlaggedCust").textContent = `${s.flagged_churners.toLocaleString()} customers`;
  $("bMonthlyRisk").textContent = `$${s.monthly_revenue_at_risk_usd.toLocaleString(undefined, { maximumFractionDigits: 0 })}/mo`;
  $("bAnnualRisk").textContent = `$${s.annual_revenue_at_risk_usd.toLocaleString(undefined, { maximumFractionDigits: 0 })}/yr`;
  $("bOverpaying").textContent = `${s.overpaying_customers.toLocaleString()} customers`;

  $("batchPersonaGrid").innerHTML = (data.persona_breakdown || []).map((p) => `
    <div class="p-mini-card" style="border-left:4px solid ${GROUP_COLORS[p.cluster_id % 4]};">
      <div style="font-weight:800;">${escapeHtml(friendlyGroupTitle(p.cluster_id))}</div>
      <div class="sub-p" style="margin-top:4px;">
        <strong>${p.customers}</strong> customers • Need Call: <strong>${p.flagged_churners}</strong> • Avg Bill: <strong>$${p.avg_monthly_usd.toFixed(2)}/mo</strong>
      </div>
    </div>
  `).join("");

  renderFilteredBatchTable("");
}

function renderFilteredBatchTable(query) {
  const q = query.trim().toLowerCase();
  const rows = state.batchRows.filter((r) => {
    if (!q) return true;
    const statusWord = r.Churn_Prediction === "Yes" ? "needs call" : "safe";
    return (
      String(r.customerID || "").toLowerCase().includes(q) ||
      friendlyGroupTitle(r.Cluster_ID).toLowerCase().includes(q) ||
      statusWord.includes(q)
    );
  });

  const tbody = $("batchTableBody");
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="10" class="empty-cell">No customers matched your search.</td></tr>`;
    return;
  }

  tbody.innerHTML = rows.map((r, idx) => {
    const gap = Number(r.Billing_Delta_USD);
    const gapLabel = gap > 2.5
      ? `<span style="color:var(--amber); font-weight:700;">+$${gap.toFixed(2)} above fair</span>`
      : (gap < -2.5 ? `<span style="color:var(--primary);">-$${Math.abs(gap).toFixed(2)} discount</span>` : `<span style="color:var(--green);">Fair price</span>`);
    const needsCall = r.Churn_Prediction === "Yes";
    return `
      <tr>
        <td><strong>${escapeHtml(r.customerID || `Customer #${idx + 1}`)}</strong></td>
        <td>${r.tenure} mo</td>
        <td>$${Number(r.Actual_MonthlyCharges_USD).toFixed(2)}</td>
        <td>$${Number(r.Expected_MonthlyCharges_USD).toFixed(2)}</td>
        <td>${gapLabel}</td>
        <td><strong>${Number(r.Churn_Probability_Pct).toFixed(0)}%</strong></td>
        <td><span class="pill-badge ${needsCall ? "pill-red" : "pill-green"}">${needsCall ? "Needs Call" : "Safe"}</span></td>
        <td>${escapeHtml(friendlyGroupTitle(r.Cluster_ID))}</td>
        <td style="max-width:240px; overflow:hidden; text-overflow:ellipsis;">${escapeHtml(r.Recommended_Action)}</td>
        <td><button type="button" class="btn btn-xs btn-outline btn-inspect-row" data-ridx="${state.batchRows.indexOf(r)}">Open →</button></td>
      </tr>
    `;
  }).join("");

  tbody.querySelectorAll(".btn-inspect-row").forEach((btn) => {
    btn.addEventListener("click", () => {
      const rowObj = state.batchRows[Number(btn.dataset.ridx)];
      if (rowObj && rowObj._raw_customer) {
        const gt = rowObj._raw_customer.Churn
          ? `Customer ${rowObj.customerID} • Past Record: ${rowObj._raw_customer.Churn === "Yes" ? "Cancelled" : "Active"}`
          : null;
        populateCustomerForm(rowObj._raw_customer, gt);
        switchTab("studio");
        runLivePrediction();
      }
    });
  });
}

/* -------------------------------------------------------------------------- */
/* 7. TAB 4: SYSTEM ACCURACY & CHARTS (FOR STAKEHOLDERS / FACULTY)            */
/* -------------------------------------------------------------------------- */

function renderBenchmarkSubtab(kind) {
  if (!state.metadata) return;
  const rows = state.metadata.benchmarks[kind] || [];
  let cols = [];
  if (kind === "classification") {
    cols = [
      ["Rank", "Rank"], ["Algorithm", "Model Tested"], ["Accuracy", "Overall Accuracy"],
      ["Precision", "Alert Precision"], ["Recall", "Churners Caught (Recall)"],
      ["F1_Score", "Balanced F1-Score"], ["ROC_AUC", "ROC-AUC Score"], ["Train_Time_s", "Training Time"],
    ];
  } else if (kind === "regression") {
    cols = [
      ["Rank", "Rank"], ["Algorithm", "Pricing Model Tested"], ["MAE", "Avg Dollar Error (MAE)"],
      ["RMSE", "RMSE Error ($)"], ["R2", "R² Fit Score (max 1.0)"], ["Train_Time_s", "Training Time"],
    ];
  } else {
    cols = [
      ["Rank", "Rank"], ["Algorithm", "Grouping Model Tested"], ["Clusters", "Groups Found"],
      ["Train_Silhouette", "Separation Score (Silhouette)"], ["Test_Silhouette", "Holdout Separation"],
      ["Davies_Bouldin", "Overlap Index (Lower=Better)"], ["Assigns_Unseen", "Works on New Customers?"], ["Train_Time_s", "Training Time"],
    ];
  }

  const thead = `<tr>${cols.map(([, label]) => `<th>${escapeHtml(label)}</th>`).join("")}</tr>`;
  const tbody = rows.map((r, idx) => `
    <tr class="${idx === 0 ? "winner-row" : ""}">
      ${cols.map(([key]) => {
        let v = r[key];
        if (key === "Rank") v = idx === 0 ? "★ Active Production Winner" : `#${v}`;
        if (key === "Train_Time_s") v = `${v}s`;
        if (v === null || v === undefined) v = "—";
        return `<td>${escapeHtml(v)}</td>`;
      }).join("")}
    </tr>
  `).join("");

  $("benchmarkTableContainer").innerHTML = `<table class="data-table"><thead>${thead}</thead><tbody>${tbody}</tbody></table>`;
}

function renderFiguresGallery() {
  if (!state.metadata) return;
  const grid = $("figuresGalleryGrid");
  grid.innerHTML = (state.metadata.figures || []).map((f) => `
    <div class="fig-card" data-src="/figures/${encodeURIComponent(f.file)}" data-title="${escapeHtml(f.title)}">
      <img src="/figures/${encodeURIComponent(f.file)}" alt="${escapeHtml(f.title)}" loading="lazy" />
      <div class="fig-caption">${escapeHtml(f.title)}</div>
    </div>
  `).join("");

  const dlg = $("figureDialog");
  grid.querySelectorAll(".fig-card").forEach((card) => {
    card.addEventListener("click", () => {
      $("dialogFigTitle").textContent = card.dataset.title;
      $("dialogFigImg").src = card.dataset.src;
      dlg.showModal();
    });
  });
}

/* -------------------------------------------------------------------------- */
/* 8. BOOTSTRAP & EVENT LISTENERS                                             */
/* -------------------------------------------------------------------------- */

const FRIENDLY_PRESET_NAMES = {
  high_risk_fiber: "At-Risk New Fiber Customer",
  overpaying_streamer: "Overpaying Subscriber",
  loyal_vip: "Happy Long-Term VIP",
  budget_entry: "New Basic Phone User",
};

async function initApp() {
  initTheme();

  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.querySelectorAll(".subtab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".subtab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderBenchmarkSubtab(btn.dataset.bench);
    });
  });

  const metaRes = await fetch("/api/metadata");
  state.metadata = await metaRes.json();

  const pillsWrap = $("presetPillsContainer");
  (state.metadata.presets || []).forEach((p, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `preset-pill ${idx === 0 ? "active" : ""}`;
    btn.textContent = FRIENDLY_PRESET_NAMES[p.id] || p.label;
    btn.addEventListener("click", () => {
      document.querySelectorAll(".preset-pill").forEach((el) => el.classList.remove("active"));
      btn.classList.add("active");
      populateCustomerForm(p.customer, null);
      runLivePrediction();
    });
    pillsWrap.appendChild(btn);
  });

  $("f_tenure").addEventListener("input", () => {
    const m = Number($("f_tenure").value);
    $("tenureValLabel").textContent = `${m} ${m === 1 ? "month" : "months"}`;
    $("f_TotalCharges").value = (m * Number($("f_MonthlyCharges").value || 0)).toFixed(2);
    scheduleLivePrediction();
  });

  $("f_MonthlyCharges").addEventListener("input", () => {
    $("f_TotalCharges").value = (Number($("f_tenure").value || 0) * Number($("f_MonthlyCharges").value || 0)).toFixed(2);
    scheduleLivePrediction();
  });

  $("customerForm").querySelectorAll("select, input[type='checkbox'], input[type='number']").forEach((el) => {
    el.addEventListener("change", () => {
      syncAddonChipStates();
      scheduleLivePrediction();
    });
  });

  $("btnSyncFairBill").addEventListener("click", () => {
    if (state.lastExpectedBill !== null) {
      $("f_MonthlyCharges").value = state.lastExpectedBill.toFixed(2);
      $("f_TotalCharges").value = (Number($("f_tenure").value) * state.lastExpectedBill).toFixed(2);
      runLivePrediction();
    }
  });

  $("btnJumpSimulator").addEventListener("click", () => switchTab("simulator"));

  // Existing Customer ID Search
  const searchIn = $("customerSearchInput");
  const drop = $("searchDropdown");
  searchIn.addEventListener("input", async () => {
    const q = searchIn.value.trim();
    if (q.length < 2) {
      drop.hidden = true;
      return;
    }
    const r = await fetch(`/api/customers/search?q=${encodeURIComponent(q)}&limit=10`);
    const d = await r.json();
    if (!d.results.length) {
      drop.innerHTML = `<div class="search-item">No customer found with that ID.</div>`;
    } else {
      drop.innerHTML = d.results.map((item, i) => `
        <div class="search-item" data-idx="${i}">
          <strong>${escapeHtml(item.customerID)}</strong> —
          <span style="color:${item.actual_churn === "Yes" ? "var(--red)" : "var(--green)"}; font-weight:700;">
            ${item.actual_churn === "Yes" ? "Cancelled Account" : "Active Account"}
          </span>
          <div class="sub-p">${escapeHtml(item.summary)}</div>
        </div>
      `).join("");
      drop.querySelectorAll(".search-item").forEach((el) => {
        el.addEventListener("click", () => {
          const item = d.results[Number(el.dataset.idx)];
          populateCustomerForm(
            item.customer,
            `Customer ${item.customerID} (${item.actual_churn === "Yes" ? "Past Record: Cancelled" : "Past Record: Active"})`
          );
          searchIn.value = item.customerID;
          drop.hidden = true;
          document.querySelectorAll(".preset-pill").forEach((p) => p.classList.remove("active"));
          runLivePrediction();
        });
      });
    }
    drop.hidden = false;
  });

  document.addEventListener("click", (e) => {
    if (!e.target.closest(".search-box-wrap")) drop.hidden = true;
  });

  // Retention Offer Planner
  $("sim_MonthlyCharges").addEventListener("input", () => {
    $("simBillLabel").textContent = `$${Number($("sim_MonthlyCharges").value).toFixed(2)}/mo`;
  });
  $("btnRunSimulation").addEventListener("click", runSimulation);
  $("btnApplyBestToStudio").addEventListener("click", () => {
    if (state.bestSimOffer) {
      populateCustomerForm({ ...readCustomerForm(), ...state.bestSimOffer }, "Previewing Updated Retention Plan");
      switchTab("studio");
      runLivePrediction();
    }
  });

  // Bulk Customer List
  $("btnRunSampleBatch").addEventListener("click", async () => {
    $("btnRunSampleBatch").textContent = "Checking 100 Customers...";
    const r = await fetch("/api/batch/sample?size=100");
    const d = await r.json();
    $("btnRunSampleBatch").textContent = "⚡ Load 100-Customer Sample List";
    renderBatchOutput(d);
  });

  $("batchCsvInput").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    const r = await fetch("/api/batch", { method: "POST", body: fd });
    if (!r.ok) {
      const err = await r.json();
      alert(err.detail || "Could not read CSV file");
      return;
    }
    renderBatchOutput(await r.json());
  });

  $("batchFilterInput").addEventListener("input", (e) => renderFilteredBatchTable(e.target.value));

  $("btnDownloadBatchCsv").addEventListener("click", () => {
    if (!state.batchCsvContent) return;
    const blob = new Blob([state.batchCsvContent], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "CustomerLens_Outreach_List.csv";
    a.click();
    URL.revokeObjectURL(url);
  });

  renderBenchmarkSubtab("classification");
  renderFiguresGallery();

  const figDlg = $("figureDialog");
  $("btnCloseFigDialog").addEventListener("click", () => figDlg.close());
  figDlg.addEventListener("click", (e) => {
    const rect = figDlg.getBoundingClientRect();
    const inside = e.clientX >= rect.left && e.clientX <= rect.right && e.clientY >= rect.top && e.clientY <= rect.bottom;
    if (!inside) figDlg.close();
  });

  $("btnPrintAudit").addEventListener("click", () => window.print());

  if (state.metadata.presets && state.metadata.presets.length) {
    populateCustomerForm(state.metadata.presets[0].customer, null);
  }
  await runLivePrediction();
}

document.addEventListener("DOMContentLoaded", initApp);
