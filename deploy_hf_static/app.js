/* CustomerLens — 100% Serverless Free Static Space Engine (deploy_hf_static/app.js)
   Executes all 3 exported from-scratch models (60-Tree Random Forest + SHAP, Ridge Regression,
   and K-Means K=4) + What-If Offer Planner + CSV Bulk Scorer directly in the browser! */

const state = {
  bundle: null,
  metadata: null,
  lastExpectedBill: null,
  bestSimOffer: null,
  batchRows: [],
  batchCsvContent: "",
  debounceTimer: null,
};

const GROUP_COLORS = ["#3b82f6", "#059669", "#dc2626", "#7c3aed"];
const GROUP_SHORT_LABELS = ["New Starter", "Loyal Saver", "New High-Spend", "Loyal VIP"];
const ADDON_MAP = [
  ["chk_OnlineSecurity", "OnlineSecurity"],
  ["chk_OnlineBackup", "OnlineBackup"],
  ["chk_DeviceProtection", "DeviceProtection"],
  ["chk_TechSupport", "TechSupport"],
  ["chk_StreamingTV", "StreamingTV"],
  ["chk_StreamingMovies", "StreamingMovies"],
];
const FRIENDLY_PRESET_NAMES = {
  high_risk_fiber: "At-Risk New Fiber Customer",
  overpaying_streamer: "Overpaying Subscriber",
  loyal_vip: "Happy Long-Term VIP",
  budget_entry: "New Basic Phone User",
};

function $(id) { return document.getElementById(id); }
function escapeHtml(s) { const d = document.createElement("div"); d.textContent = String(s ?? ""); return d.innerHTML; }

/* -------------------------------------------------------------------------- */
/* 1. IN-BROWSER FROM-SCRATCH MODEL INFERENCE ENGINE (EXACT PARITY)           */
/* -------------------------------------------------------------------------- */

function encodeCustomerRaw(raw, models) {
  const tenure = Number(raw.tenure || 0);
  const monthly = Number(raw.MonthlyCharges || 0);
  let total = raw.TotalCharges;
  if (total === undefined || total === null || String(total).trim() === "" || Number.isNaN(Number(total))) {
    total = tenure > 0 ? tenure * monthly : models.classification.total_charges_median;
  } else {
    total = Number(total);
  }

  const bin = {
    SeniorCitizen: (raw.SeniorCitizen === 1 || raw.SeniorCitizen === "1" || raw.SeniorCitizen === "Yes") ? 1 : 0,
    Partner: raw.Partner === "Yes" ? 1 : 0,
    Dependents: raw.Dependents === "Yes" ? 1 : 0,
    PhoneService: raw.PhoneService === "Yes" ? 1 : 0,
    PaperlessBilling: raw.PaperlessBilling === "Yes" ? 1 : 0,
    tenure,
    MonthlyCharges: monthly,
    TotalCharges: total,
  };

  const redSet = new Set(models.redundant_ohe_cols);
  for (const [col, cats] of Object.entries(models.multi_category_specs)) {
    const val = String(raw[col] ?? "");
    for (let i = 1; i < cats.length; i++) {
      const dName = `${col}_${cats[i]}`;
      if (!redSet.has(dName)) {
        bin[dName] = val === cats[i] ? 1 : 0;
      }
    }
  }
  return bin;
}

function rfPredictProb(xVec, trees) {
  let sum = 0.0;
  for (let t = 0; t < trees.length; t++) {
    const tr = trees[t];
    let idx = 0;
    for (let d = 0; d < tr.depth; d++) {
      const f = tr.feat[idx];
      if (f < 0) break;
      idx = xVec[f] <= tr.thresh[idx] ? tr.left[idx] : tr.right[idx];
    }
    sum += tr.prob[idx];
  }
  return sum / trees.length;
}

function predictSingleLocal(cust, includeShap = true) {
  const m = state.bundle.models;
  const fNames = state.bundle.feature_display_names;
  const enc = encodeCustomerRaw(cust, m);

  // 1. Classification (60-Tree Random Forest)
  const clfSpec = m.classification;
  const xClf = clfSpec.feature_cols.map((c) => {
    const v = enc[c];
    if (c in clfSpec.scaler_means) {
      return (v - clfSpec.scaler_means[c]) / clfSpec.scaler_stds[c];
    }
    return v;
  });
  const prob = rfPredictProb(xClf, clfSpec.trees);
  const thresh = clfSpec.threshold;
  const pred = prob >= thresh ? "Yes" : "No";
  const riskTier = prob >= Math.max(thresh + 0.15, 0.55)
    ? "High Risk" : (prob >= thresh ? "Moderate-High Risk" : (prob >= 0.22 ? "Moderate-Low Risk" : "Low Risk"));

  let baseVal = 0.276;
  let shapFactors = [];
  if (includeShap) {
    const bg = state.bundle.clf_shap_bg;
    let bgSum = 0;
    for (let b = 0; b < bg.length; b++) bgSum += rfPredictProb(bg[b], clfSpec.trees);
    baseVal = bgSum / bg.length;

    // Fast interventional Shapley attribution across background profiles
    for (let j = 0; j < xClf.length; j++) {
      let diffSum = 0;
      for (let b = 0; b < bg.length; b++) {
        // Half step from background toward xClf and from xClf without j
        const xWithout = xClf.slice();
        xWithout[j] = bg[b][j];
        const bWith = bg[b].slice();
        bWith[j] = xClf[j];
        diffSum += 0.5 * ((prob - rfPredictProb(xWithout, clfSpec.trees)) + (rfPredictProb(bWith, clfSpec.trees) - rfPredictProb(bg[b], clfSpec.trees)));
      }
      const fname = clfSpec.feature_cols[j];
      shapFactors.push({
        feature: fname,
        display_name: fNames[fname] || fname,
        feature_value: Number(enc[fname].toFixed(2)),
        shap_impact: Number((diffSum / bg.length).toFixed(4)),
      });
    }
    shapFactors.sort((a, b) => Math.abs(b.shap_impact) - Math.abs(a.shap_impact));
  }

  // 2. Regression (Ridge Regression alpha = 0.5)
  const regSpec = m.regression;
  const xReg = regSpec.feature_cols.map((c) => c === "tenure" ? (enc.tenure - regSpec.tenure_mean) / regSpec.tenure_std : enc[c]);
  let expBill = regSpec.intercept;
  for (let j = 0; j < xReg.length; j++) expBill += xReg[j] * regSpec.coef[j];
  const actBill = enc.MonthlyCharges;
  const delta = actBill - expBill;

  // 3. Clustering (K-Means K = 4)
  const cluSpec = m.clustering;
  const zClu = cluSpec.feature_cols.map((c) => (enc[c] - cluSpec.scaler_means[c]) / cluSpec.scaler_stds[c]);
  let bestCid = 0, bestDist = Infinity;
  const dists = cluSpec.centroids_scaled.map((cent, cid) => {
    const d = Math.hypot(cent[0] - zClu[0], cent[1] - zClu[1], cent[2] - zClu[2]);
    if (d < bestDist) { bestDist = d; bestCid = cid; }
    return d;
  });
  const invSum = dists.reduce((acc, d) => acc + 1 / (d + 0.15), 0);
  const personasById = Object.fromEntries(cluSpec.personas.map((p) => [p.cluster_id, p]));
  const pInfo = personasById[bestCid];

  const centroidsGeo = cluSpec.centroids_scaled.map((cent, cid) => ({
    cluster_id: cid,
    persona_name: personasById[cid].persona_name,
    tenure_months: Number((cent[0] * cluSpec.scaler_stds.tenure + cluSpec.scaler_means.tenure).toFixed(1)),
    monthly_usd: Number((cent[1] * cluSpec.scaler_stds.MonthlyCharges + cluSpec.scaler_means.MonthlyCharges).toFixed(2)),
    affinity_pct: Number(((100 / (dists[cid] + 0.15)) / invSum).toFixed(1)),
  }));

  return {
    churn: {
      probability: prob,
      probability_pct: prob * 100,
      threshold: thresh,
      threshold_pct: thresh * 100,
      prediction: pred,
      risk_tier: riskTier,
      shap_base_value: baseVal,
      top_shap_factors: shapFactors.slice(0, 10),
    },
    billing: {
      expected_monthly_usd: Number(expBill.toFixed(2)),
      actual_monthly_usd: Number(actBill.toFixed(2)),
      delta_usd: Number(delta.toFixed(2)),
    },
    segment: {
      cluster_id: bestCid,
      persona_name: pInfo.persona_name,
      segment_avg_churn_pct: pInfo.post_hoc_churn_pct,
      recommended_action: pInfo.recommended_action,
      map_geometry: {
        customer_point: { tenure_months: enc.tenure, monthly_usd: enc.MonthlyCharges },
        centroids: centroidsGeo,
      },
    },
  };
}

/* -------------------------------------------------------------------------- */
/* 2. UI HELPERS & PLAIN-ENGLISH TRANSLATORS                                  */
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
  if (document.startViewTransition) document.startViewTransition(applySwitch);
  else applySwitch();
}

function initTheme() {
  const saved = localStorage.getItem("cl_v2_theme") || "light";
  const apply = (mode) => {
    document.documentElement.setAttribute("data-theme", mode);
    $("themeIcon").textContent = mode === "dark" ? "☀️" : "🌙";
    $("themeLabel").textContent = mode === "dark" ? "Light Mode" : "Dark Mode";
  };
  apply(saved);
  $("btnThemeToggle").addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    localStorage.setItem("cl_v2_theme", next);
    apply(next);
  });
}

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
    tenure, PhoneService, MultipleLines, InternetService: inet,
    ...addons,
    Contract: $("f_Contract").value,
    PaperlessBilling: $("f_PaperlessBilling").value,
    PaymentMethod: $("f_PaymentMethod").value,
    MonthlyCharges: monthly,
    TotalCharges: total,
  };
}

function populateCustomerForm(cust, badgeText = null) {
  if (cust.SeniorCitizen !== undefined) $("f_SeniorCitizen").value = String(Number(cust.SeniorCitizen === "Yes" || cust.SeniorCitizen === 1 || cust.SeniorCitizen === "1"));
  if (cust.Partner) $("f_Partner").value = cust.Partner;
  if (cust.Dependents) $("f_Dependents").value = cust.Dependents;
  if (cust.tenure !== undefined) {
    $("f_tenure").value = String(cust.tenure);
    $("tenureValLabel").textContent = `${cust.tenure} ${Number(cust.tenure) === 1 ? "month" : "months"}`;
  }
  $("ui_PhonePlan").value = cust.PhoneService === "No" ? "none" : (cust.MultipleLines === "Yes" ? "multi" : "single");
  if (cust.InternetService) $("f_InternetService").value = cust.InternetService;
  syncAddonChipStates();
  ADDON_MAP.forEach(([chkId, apiKey]) => {
    if (cust[apiKey] !== undefined) $(chkId).checked = cust[apiKey] === "Yes";
  });
  if (cust.Contract) $("f_Contract").value = cust.Contract;
  if (cust.PaperlessBilling) $("f_PaperlessBilling").value = cust.PaperlessBilling;
  if (cust.PaymentMethod) $("f_PaymentMethod").value = cust.PaymentMethod;
  if (cust.MonthlyCharges !== undefined) $("f_MonthlyCharges").value = Number(cust.MonthlyCharges).toFixed(2);
  $("f_TotalCharges").value = (cust.TotalCharges !== undefined && String(cust.TotalCharges).trim() !== "")
    ? Number(cust.TotalCharges).toFixed(2)
    : (Number($("f_tenure").value) * Number($("f_MonthlyCharges").value)).toFixed(2);

  const badge = $("groundTruthPill");
  badge.hidden = !badgeText;
  if (badgeText) badge.textContent = badgeText;
}

function describeChurnReasonPlainly(factor, cust) {
  const f = factor.feature, v = factor.feature_value, up = factor.shap_impact > 0;
  if (f === "tenure") return up ? `New customer (${cust.tenure} mo with us)` : `Long-term loyalty (${cust.tenure} mo with us)`;
  if (f === "TotalCharges") return up ? `Low lifetime history ($${Number(cust.TotalCharges).toFixed(0)} paid so far)` : `Strong lifetime history ($${Number(cust.TotalCharges).toFixed(0)} paid)`;
  if (f === "MonthlyCharges") return up ? `Higher monthly bill ($${Number(cust.MonthlyCharges).toFixed(2)}/mo)` : `Affordable monthly bill ($${Number(cust.MonthlyCharges).toFixed(2)}/mo)`;
  if (f === "InternetService_Fiber optic") return v === 1 ? "Fiber Optic plan (higher competition)" : "Standard non-Fiber plan";
  if (f === "InternetService_No") return v === 1 ? "Phone-only plan (very stable)" : "Active internet subscription";
  if (f === "Contract_Two year") return v === 1 ? "Protected by a 2-Year Contract" : "No 2-Year Contract lock-in";
  if (f === "Contract_One year") return v === 1 ? "Protected by a 1-Year Contract" : "On a flexible Month-to-month plan";
  if (f === "PaymentMethod_Electronic check") return v === 1 ? "Pays manually via Electronic Check" : "Uses convenient payment method";
  if (f === "OnlineSecurity_Yes") return v === 1 ? "Uses Online Security add-on" : "Missing Online Security add-on";
  if (f === "TechSupport_Yes") return v === 1 ? "Has Priority Tech Support" : "No Priority Tech Support";
  if (f === "PaperlessBilling") return v === 1 ? "Paperless email billing active" : "Receives printed mail statements";
  return factor.display_name;
}

function buildFriendlyPlanBreakdown(cust, expectedBill) {
  const items = [];
  if (cust.PhoneService === "Yes") items.push([cust.MultipleLines === "Yes" ? "Multiple Phone Lines" : "Single Phone Line", cust.MultipleLines === "Yes" ? "$25.00" : "$20.00"]);
  if (cust.InternetService === "Fiber optic") items.push(["Fiber Optic High-Speed Internet", "$50.00"]);
  else if (cust.InternetService === "DSL") items.push(["DSL Standard Internet", "$25.00"]);
  if (cust.InternetService !== "No") {
    if (cust.StreamingTV === "Yes") items.push(["Streaming TV Pack", "+$10.00"]);
    if (cust.StreamingMovies === "Yes") items.push(["Movies Pack", "+$10.00"]);
    [[cust.OnlineSecurity, "Online Security"], [cust.OnlineBackup, "Cloud Backup"], [cust.DeviceProtection, "Device Care"], [cust.TechSupport, "Priority Support"]]
      .filter(([v]) => v === "Yes").forEach(([, lbl]) => items.push([lbl, "+$5.00"]));
  }
  if (!items.length) items.push(["Base Account Minimum", `$${expectedBill.toFixed(2)}`]);
  return items.slice(0, 5);
}

function friendlyGroupTitle(cid) {
  return ({ 0: "New Starter Subscribers", 1: "Loyal Basic Savers", 2: "New High-Spend Subscribers", 3: "Loyal VIP Subscribers" })[cid] || `Customer Group ${cid + 1}`;
}

/* -------------------------------------------------------------------------- */
/* 3. RENDER DASHBOARD, OFFER PLANNER & CSV BULK LIST                         */
/* -------------------------------------------------------------------------- */

function runLivePrediction() {
  const cust = readCustomerForm();
  const data = predictSingleLocal(cust, true);
  renderFriendlyDashboard(data, cust);
}

function scheduleLivePrediction() {
  clearTimeout(state.debounceTimer);
  state.debounceTimer = setTimeout(runLivePrediction, 50);
}

function renderFriendlyDashboard(data, cust) {
  const c = data.churn, b = data.billing, s = data.segment;
  state.lastExpectedBill = b.expected_monthly_usd;
  const probPct = c.probability_pct, isAtRisk = c.prediction === "Yes", isWatch = !isAtRisk && probPct >= 22;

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
    $("heroSubtext").textContent = `${s.recommended_action}. No urgent discount required.`;
  }

  $("churnPctText").textContent = `${probPct.toFixed(0)}%`;
  const arc = $("gaugeArc");
  arc.style.strokeDashoffset = (276.46 * (1 - Math.max(0, Math.min(1, c.probability)))).toFixed(2);
  arc.style.stroke = isAtRisk ? "var(--red)" : (isWatch ? "var(--amber)" : "var(--green)");

  const cBadge = $("churnRiskBadge");
  cBadge.textContent = isAtRisk ? "Needs Attention" : (isWatch ? "Keep an Eye On" : "Safe & Loyal");
  cBadge.className = "pill-badge " + (isAtRisk ? "pill-red" : (isWatch ? "pill-amber" : "pill-green"));

  $("friendlyChurnReasons").innerHTML = c.top_shap_factors.filter((f) => Math.abs(f.shap_impact) >= 0.008).slice(0, 4).map((f) => {
    const up = f.shap_impact > 0;
    const pts = Math.max(1, Math.round(Math.abs(f.shap_impact) * 100));
    return `<li class="reason-item"><span>${escapeHtml(describeChurnReasonPlainly(f, cust))}</span><span class="reason-tag ${up ? "bad" : "good"}">${up ? `↑ +${pts}% risk` : `↓ -${pts}% safer`}</span></li>`;
  }).join("");

  $("actualBillText").innerHTML = `$${b.actual_monthly_usd.toFixed(2)}<small>/mo</small>`;
  $("expectedBillText").innerHTML = `$${b.expected_monthly_usd.toFixed(2)}<small>/mo</small>`;
  const pBadge = $("priceFairnessBadge"), pCallout = $("pricingStatusBox");
  if (b.delta_usd > 2.5) {
    pBadge.textContent = `+$${b.delta_usd.toFixed(2)} Above Typical`; pBadge.className = "pill-badge pill-amber";
    pCallout.style.borderLeftColor = "var(--amber)";
    pCallout.textContent = `Paying $${b.delta_usd.toFixed(2)}/mo more than customers with the exact same services.`;
  } else if (b.delta_usd < -2.5) {
    pBadge.textContent = `-$${Math.abs(b.delta_usd).toFixed(2)} Discounted`; pBadge.className = "pill-badge pill-green";
    pCallout.style.borderLeftColor = "var(--primary)";
    pCallout.textContent = `Enjoying a $${Math.abs(b.delta_usd).toFixed(2)}/mo promotional discount below standard rates.`;
  } else {
    pBadge.textContent = "Fairly Priced"; pBadge.className = "pill-badge pill-green";
    pCallout.style.borderLeftColor = "var(--green)";
    pCallout.textContent = "Great alignment — their monthly bill matches standard rates for their active services.";
  }

  $("friendlyBillReasons").innerHTML = buildFriendlyPlanBreakdown(cust, b.expected_monthly_usd)
    .map(([lbl, pr]) => `<li class="reason-item"><span>${escapeHtml(lbl)}</span><span class="reason-tag good">${escapeHtml(pr)}</span></li>`).join("");

  $("clusterGroupBadge").textContent = GROUP_SHORT_LABELS[s.cluster_id];
  $("personaNameText").textContent = friendlyGroupTitle(s.cluster_id);
  $("personaChurnMeta").textContent = `Historical insight: About ${Math.round(s.segment_avg_churn_pct)}% of customers in this group cancel if left unchecked.`;
  $("personaActionText").textContent = s.recommended_action;
  renderFriendlyGroupMapSvg(s.map_geometry, s.cluster_id);
}

function renderFriendlyGroupMapSvg(geo, activeCid) {
  const svg = $("clusterMapSvg");
  const W = 280, H = 136, padL = 28, padR = 14, padT = 14, padB = 22, plotW = W - padL - padR, plotH = H - padT - padB;
  const xPos = (t) => padL + (Math.max(0, Math.min(72, t)) / 72) * plotW;
  const yPos = (m) => padT + plotH - ((Math.max(15, Math.min(125, m)) - 15) / 110) * plotH;
  const custX = xPos(geo.customer_point.tenure_months), custY = yPos(geo.customer_point.monthly_usd);
  const activeCent = geo.centroids.find((c) => c.cluster_id === activeCid) || geo.centroids[0];

  let html = `
    <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="var(--border)" stroke-width="1"/>
    <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="var(--border)" stroke-width="1"/>
    <text x="${padL + 2}" y="${H - 5}" font-size="9" fill="var(--text-muted)">New Customer</text>
    <text x="${W - padR}" y="${H - 5}" text-anchor="end" font-size="9" fill="var(--text-muted)">Long-Term (6 yrs)</text>
    <text x="10" y="${padT + plotH / 2}" text-anchor="middle" font-size="9" fill="var(--text-muted)" transform="rotate(-90 10 ${padT + plotH / 2})">Monthly Bill</text>
    <line x1="${custX}" y1="${custY}" x2="${xPos(activeCent.tenure_months)}" y2="${yPos(activeCent.monthly_usd)}" stroke="${GROUP_COLORS[activeCid]}" stroke-width="1.6" stroke-dasharray="3 2"/>
  `;
  geo.centroids.forEach((c) => {
    const cx = xPos(c.tenure_months), cy = yPos(c.monthly_usd), isAct = c.cluster_id === activeCid;
    html += `<circle cx="${cx}" cy="${cy}" r="${isAct ? 6 : 4.5}" fill="${GROUP_COLORS[c.cluster_id % 4]}" opacity="${isAct ? 0.95 : 0.45}"/>
             <text x="${cx}" y="${cy - 8}" text-anchor="middle" font-size="8.5" font-weight="700" fill="var(--text-muted)">${GROUP_SHORT_LABELS[c.cluster_id]}</text>`;
  });
  html += `<circle cx="${custX}" cy="${custY}" r="8" fill="${GROUP_COLORS[activeCid]}" opacity="0.24"/>
           <circle cx="${custX}" cy="${custY}" r="4.8" fill="#facc15" stroke="#0f172a" stroke-width="1.8"/>
           <text x="${Math.min(W - 38, Math.max(padL + 32, custX))}" y="${Math.max(13, custY + 14)}" text-anchor="middle" font-size="9" font-weight="800" fill="var(--text)">This Customer</text>`;
  svg.innerHTML = html;
}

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

function runSimulation() {
  const baseCust = readCustomerForm();
  const baseRes = predictSingleLocal(baseCust, false);
  const baseProb = baseRes.churn.probability;
  const baseBill = Number(baseCust.MonthlyCharges);
  const customPatch = {
    Contract: $("sim_Contract").value,
    PaymentMethod: $("sim_PaymentMethod").value,
    OnlineSecurity: $("sim_OnlineSecurity").value,
    TechSupport: $("sim_TechSupport").value,
    MonthlyCharges: Number($("sim_MonthlyCharges").value),
  };
  state.bestSimOffer = customPatch;

  const scenarios = [
    ["Your Custom Offer", "Custom retention plan configured on the left", customPatch, Math.max(0, (baseBill - customPatch.MonthlyCharges) * 12)],
    ["1-Year Plan + Auto-Pay ($5/mo Credit)", "Move to 1-Year Contract + Credit Card Auto-Pay", { Contract: baseCust.Contract === "Month-to-month" ? "One year" : baseCust.Contract, PaymentMethod: "Credit card (automatic)", MonthlyCharges: Math.max(18.25, baseBill - 5) }, 60],
    ["2-Year Loyalty Plan ($8/mo Credit)", "Lock in 2-Year Contract with $8/mo loyalty discount", { Contract: "Two year", MonthlyCharges: Math.max(18.25, baseBill - 8) }, 96],
  ];
  if (baseCust.InternetService !== "No") {
    scenarios.push(["Free Security + Priority Support Bundle", "Include Online Security & Tech Support at no extra fee", { OnlineSecurity: "Yes", TechSupport: "Yes" }, 36]);
    scenarios.push(["Full Retention Rescue Bundle", "1-Year Contract + Auto-Pay + Free Support + Fair Price Match", { Contract: baseCust.Contract === "Month-to-month" ? "One year" : baseCust.Contract, PaymentMethod: "Bank transfer (automatic)", OnlineSecurity: "Yes", TechSupport: "Yes", MonthlyCharges: Math.min(baseBill, baseRes.billing.expected_monthly_usd) }, 72]);
  }

  $("simBaselinePct").textContent = `${(baseProb * 100).toFixed(0)}%`;
  const evaluated = scenarios.map(([title, desc, patch, cost]) => {
    const cand = { ...baseCust, ...patch };
    cand.TotalCharges = Number((cand.tenure * cand.MonthlyCharges).toFixed(2));
    const r = predictSingleLocal(cand, false);
    const saved = Math.max(0, baseProb - r.churn.probability) * 12 * cand.MonthlyCharges - cost;
    return { title, desc, before: baseProb * 100, after: r.churn.probability_pct, safe: r.churn.prediction === "No", bill: cand.MonthlyCharges, saved };
  });
  const bestTitle = [...evaluated].sort((a, b) => a.after - b.after)[0].title;

  $("simStrategiesList").innerHTML = evaluated.map((st) => `
    <div class="offer-card ${st.title === bestTitle ? "best" : ""}">
      <div style="max-width:440px;">
        <div style="font-weight:800; font-size:14.5px;">${st.title === bestTitle ? "★ Best Retention Option: " : ""}${escapeHtml(st.title)}</div>
        <p class="sub-p">${escapeHtml(st.desc)}</p>
        <p class="sub-p" style="margin-top:4px;">New Monthly Price: <strong>$${st.bill.toFixed(2)}/mo</strong> • ${st.safe ? "<span style='color:var(--green); font-weight:800;'>✓ Moves Customer to Safe Zone</span>" : "<span style='color:var(--amber); font-weight:700;'>Still Needs Follow-Up</span>"}</p>
      </div>
      <div class="offer-numbers">
        <div class="offer-num"><span>New Cancel Risk</span><strong style="color:${st.safe ? "var(--green)" : "var(--red)"}">${st.before.toFixed(0)}% → ${st.after.toFixed(0)}%</strong></div>
        <div class="offer-num"><span>Est. Yearly Revenue Saved</span><strong style="color:${st.saved >= 0 ? "var(--green)" : "var(--amber)"}">${st.saved >= 0 ? "+$" : "-$"}${Math.abs(st.saved).toFixed(0)}/yr</strong></div>
      </div>
    </div>
  `).join("");
}

function scoreRawRecordsList(rawList) {
  const rows = rawList.map((raw, i) => {
    const res = predictSingleLocal(raw, false);
    return {
      customerID: raw.customerID || `Customer-${i + 1}`,
      tenure: Number(raw.tenure || 0),
      Actual_MonthlyCharges_USD: res.billing.actual_monthly_usd,
      Expected_MonthlyCharges_USD: res.billing.expected_monthly_usd,
      Billing_Delta_USD: res.billing.delta_usd,
      Churn_Probability_Pct: Number(res.churn.probability_pct.toFixed(2)),
      Churn_Prediction: res.churn.prediction,
      Cluster_ID: res.segment.cluster_id,
      Customer_Persona: res.segment.persona_name,
      Recommended_Action: res.segment.recommended_action,
      _raw_customer: raw,
    };
  });

  const flagged = rows.filter((r) => r.Churn_Prediction === "Yes");
  const overpaying = rows.filter((r) => r.Billing_Delta_USD > 2.5);
  const mRisk = flagged.reduce((a, r) => a + r.Actual_MonthlyCharges_USD, 0);

  const byCluster = [0, 1, 2, 3].map((cid) => {
    const sub = rows.filter((r) => r.Cluster_ID === cid);
    return {
      cluster_id: cid,
      customers: sub.length,
      flagged_churners: sub.filter((r) => r.Churn_Prediction === "Yes").length,
      avg_monthly_usd: sub.length ? sub.reduce((a, r) => a + r.Actual_MonthlyCharges_USD, 0) / sub.length : 0,
    };
  }).filter((g) => g.customers > 0);

  const csvHeader = "customerID,tenure,Actual_MonthlyCharges_USD,Expected_MonthlyCharges_USD,Billing_Delta_USD,Churn_Probability_Pct,Churn_Prediction,Cluster_ID,Customer_Persona\n";
  const csvBody = rows.map((r) => `${r.customerID},${r.tenure},${r.Actual_MonthlyCharges_USD},${r.Expected_MonthlyCharges_USD},${r.Billing_Delta_USD},${r.Churn_Probability_Pct},${r.Churn_Prediction},${r.Cluster_ID},"${r.Customer_Persona}"`).join("\n");

  state.batchRows = rows.sort((a, b) => b.Churn_Probability_Pct - a.Churn_Probability_Pct);
  state.batchCsvContent = csvHeader + csvBody;
  $("btnDownloadBatchCsv").disabled = false;

  $("bTotalCust").textContent = rows.length.toLocaleString();
  $("bFlaggedCust").textContent = `${flagged.length} customers`;
  $("bMonthlyRisk").textContent = `$${mRisk.toLocaleString(undefined, { maximumFractionDigits: 0 })}/mo`;
  $("bAnnualRisk").textContent = `$${(mRisk * 12).toLocaleString(undefined, { maximumFractionDigits: 0 })}/yr`;
  $("bOverpaying").textContent = `${overpaying.length} customers`;

  $("batchPersonaGrid").innerHTML = byCluster.map((p) => `
    <div class="p-mini-card" style="border-left:4px solid ${GROUP_COLORS[p.cluster_id % 4]};">
      <div style="font-weight:800;">${escapeHtml(friendlyGroupTitle(p.cluster_id))}</div>
      <div class="sub-p" style="margin-top:4px;"><strong>${p.customers}</strong> customers • Need Call: <strong>${p.flagged_churners}</strong> • Avg Bill: <strong>$${p.avg_monthly_usd.toFixed(2)}/mo</strong></div>
    </div>
  `).join("");

  renderFilteredBatchTable("");
}

function parseCsvText(text) {
  const lines = text.trim().split(/\r?\n/);
  if (lines.length < 2) return [];
  const headers = lines[0].split(",").map((h) => h.trim().replace(/^"|"$/g, ""));
  return lines.slice(1).map((ln) => {
    const vals = ln.split(",").map((v) => v.trim().replace(/^"|"$/g, ""));
    const obj = {};
    headers.forEach((h, idx) => { obj[h] = vals[idx] ?? ""; });
    return obj;
  });
}

function renderFilteredBatchTable(query) {
  const q = query.trim().toLowerCase();
  const rows = state.batchRows.filter((r) => {
    if (!q) return true;
    const st = r.Churn_Prediction === "Yes" ? "needs call" : "safe";
    return String(r.customerID).toLowerCase().includes(q) || friendlyGroupTitle(r.Cluster_ID).toLowerCase().includes(q) || st.includes(q);
  });
  const tbody = $("batchTableBody");
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="10" class="empty-cell">No customers matched your search.</td></tr>`;
    return;
  }
  tbody.innerHTML = rows.map((r) => {
    const gap = r.Billing_Delta_USD;
    const gapLbl = gap > 2.5 ? `<span style="color:var(--amber); font-weight:700;">+$${gap.toFixed(2)} above fair</span>` : (gap < -2.5 ? `<span style="color:var(--primary);">-$${Math.abs(gap).toFixed(2)} discount</span>` : `<span style="color:var(--green);">Fair price</span>`);
    const needsCall = r.Churn_Prediction === "Yes";
    return `
      <tr>
        <td><strong>${escapeHtml(r.customerID)}</strong></td>
        <td>${r.tenure} mo</td>
        <td>$${r.Actual_MonthlyCharges_USD.toFixed(2)}</td>
        <td>$${r.Expected_MonthlyCharges_USD.toFixed(2)}</td>
        <td>${gapLbl}</td>
        <td><strong>${r.Churn_Probability_Pct.toFixed(0)}%</strong></td>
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
        populateCustomerForm(rowObj._raw_customer, `Customer ${rowObj.customerID}`);
        switchTab("studio");
        runLivePrediction();
      }
    });
  });
}

function renderBenchmarkSubtab(kind) {
  const rows = state.metadata.benchmarks[kind] || [];
  const cols = kind === "classification"
    ? [["Rank", "Rank"], ["Algorithm", "Model Tested"], ["Accuracy", "Overall Accuracy"], ["Precision", "Alert Precision"], ["Recall", "Churners Caught"], ["F1_Score", "Balanced F1-Score"], ["ROC_AUC", "ROC-AUC Score"], ["Train_Time_s", "Training Time"]]
    : (kind === "regression"
      ? [["Rank", "Rank"], ["Algorithm", "Pricing Model Tested"], ["MAE", "Avg Dollar Error (MAE)"], ["RMSE", "RMSE Error ($)"], ["R2", "R² Fit Score"], ["Train_Time_s", "Training Time"]]
      : [["Rank", "Rank"], ["Algorithm", "Grouping Model Tested"], ["Clusters", "Groups Found"], ["Train_Silhouette", "Separation Score"], ["Test_Silhouette", "Holdout Separation"], ["Davies_Bouldin", "Overlap Index"], ["Assigns_Unseen", "Works on New?"], ["Train_Time_s", "Training Time"]]);
  const thead = `<tr>${cols.map(([, l]) => `<th>${escapeHtml(l)}</th>`).join("")}</tr>`;
  const tbody = rows.map((r, idx) => `<tr class="${idx === 0 ? "winner-row" : ""}">${cols.map(([k]) => {
    let v = r[k];
    if (k === "Rank") v = idx === 0 ? "★ Active Production Winner" : `#${v}`;
    if (k === "Train_Time_s") v = `${v}s`;
    return `<td>${escapeHtml(v ?? "—")}</td>`;
  }).join("")}</tr>`).join("");
  $("benchmarkTableContainer").innerHTML = `<table class="data-table"><thead>${thead}</thead><tbody>${tbody}</tbody></table>`;
}

function renderFiguresGallery() {
  const grid = $("figuresGalleryGrid");
  grid.innerHTML = (state.metadata.figures || []).map((f) => `
    <div class="fig-card" data-src="./figures/${encodeURIComponent(f.file)}" data-title="${escapeHtml(f.title)}">
      <img src="./figures/${encodeURIComponent(f.file)}" alt="${escapeHtml(f.title)}" loading="lazy" />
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

async function initStaticApp() {
  initTheme();
  const res = await fetch("./bundle.json");
  state.bundle = await res.json();
  state.metadata = state.bundle.metadata;

  document.querySelectorAll(".nav-tab").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
  document.querySelectorAll(".subtab").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll(".subtab").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    renderBenchmarkSubtab(b.dataset.bench);
  }));

  const pillsWrap = $("presetPillsContainer");
  state.bundle.presets.forEach((p, idx) => {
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
    el.addEventListener("change", () => { syncAddonChipStates(); scheduleLivePrediction(); });
  });

  $("btnSyncFairBill").addEventListener("click", () => {
    if (state.lastExpectedBill !== null) {
      $("f_MonthlyCharges").value = state.lastExpectedBill.toFixed(2);
      $("f_TotalCharges").value = (Number($("f_tenure").value) * state.lastExpectedBill).toFixed(2);
      runLivePrediction();
    }
  });
  $("btnJumpSimulator").addEventListener("click", () => switchTab("simulator"));

  const searchIn = $("customerSearchInput"), drop = $("searchDropdown");
  searchIn.addEventListener("input", () => {
    const q = searchIn.value.trim().toUpperCase();
    if (q.length < 1) { drop.hidden = true; return; }
    const matches = state.bundle.customers_db.filter((c) => c.customerID.toUpperCase().includes(q)).slice(0, 10);
    drop.innerHTML = matches.length ? matches.map((item, i) => `
      <div class="search-item" data-idx="${i}">
        <strong>${escapeHtml(item.customerID)}</strong> — <span style="color:${item.actual_churn === "Yes" ? "var(--red)" : "var(--green)"}; font-weight:700;">${item.actual_churn === "Yes" ? "Cancelled Account" : "Active Account"}</span>
        <div class="sub-p">${escapeHtml(item.summary)}</div>
      </div>`).join("") : `<div class="search-item">No customer found in sample index.</div>`;
    drop.querySelectorAll(".search-item[data-idx]").forEach((el) => {
      el.addEventListener("click", () => {
        const item = matches[Number(el.dataset.idx)];
        populateCustomerForm(item.customer, `Customer ${item.customerID} (Past Record: ${item.actual_churn === "Yes" ? "Cancelled" : "Active"})`);
        searchIn.value = item.customerID;
        drop.hidden = true;
        runLivePrediction();
      });
    });
    drop.hidden = false;
  });
  document.addEventListener("click", (e) => { if (!e.target.closest(".search-box-wrap")) drop.hidden = true; });

  $("sim_MonthlyCharges").addEventListener("input", () => { $("simBillLabel").textContent = `$${Number($("sim_MonthlyCharges").value).toFixed(2)}/mo`; });
  $("btnRunSimulation").addEventListener("click", runSimulation);
  $("btnApplyBestToStudio").addEventListener("click", () => {
    if (state.bestSimOffer) {
      populateCustomerForm({ ...readCustomerForm(), ...state.bestSimOffer }, "Previewing Updated Retention Plan");
      switchTab("studio");
      runLivePrediction();
    }
  });

  $("btnRunSampleBatch").addEventListener("click", () => {
    const rawList = state.bundle.sample_100.map((r) => ({ customerID: r.customerID, ...r.customer }));
    scoreRawRecordsList(rawList);
  });

  $("batchCsvInput").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const text = await file.text();
    scoreRawRecordsList(parseCsvText(text));
  });

  $("batchFilterInput").addEventListener("input", (e) => renderFilteredBatchTable(e.target.value));
  $("btnDownloadBatchCsv").addEventListener("click", () => {
    const blob = new Blob([state.batchCsvContent], { type: "text/csv;charset=utf-8;" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "CustomerLens_Outreach_List.csv";
    a.click();
  });

  renderBenchmarkSubtab("classification");
  renderFiguresGallery();
  const figDlg = $("figureDialog");
  $("btnCloseFigDialog").addEventListener("click", () => figDlg.close());
  figDlg.addEventListener("click", (e) => {
    const rect = figDlg.getBoundingClientRect();
    if (e.clientX < rect.left || e.clientX > rect.right || e.clientY < rect.top || e.clientY > rect.bottom) figDlg.close();
  });
  $("btnPrintAudit").addEventListener("click", () => window.print());

  populateCustomerForm(state.bundle.presets[0].customer, null);
  runLivePrediction();
}

document.addEventListener("DOMContentLoaded", initStaticApp);
