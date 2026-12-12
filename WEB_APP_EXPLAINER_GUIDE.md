# CustomerLens — Web Application Explainer Report & User Guide

*A Plain-English Product Guide, Architecture Breakdown, User Manual & Live Demo Script*

---

## 1. What Is CustomerLens?

**CustomerLens** is a smart **Subscriber Retention, Fair Pricing & Customer Care Web Application** built for telecom, internet, and subscription-based businesses.

In most subscription companies, business owners only find out a customer is unhappy **after** the customer cancels their plan. Even worse, support teams often waste discount coupons on loyal customers who were never going to leave, while overlooking brand-new high-bill subscribers or customers who are quietly overpaying on outdated plans.

**CustomerLens turns complex Machine Learning into an everyday business assistant** with zero technical jargon on screen. Any business owner, store manager, or support agent can open a customer account (or upload a bulk CSV list of subscribers) and get **three immediate answers in under 0.05 seconds**:
1. **Will this customer stay or cancel soon — and why?**
2. **Is their current monthly bill fair compared to what they actually get?**
3. **Which customer group do they belong to, and what exact offer will keep them loyal?**

---

## 2. Why Should a Business Owner Use CustomerLens?

| Business Problem Without CustomerLens | How CustomerLens Solves It | Direct Financial Benefit |
|---|---|---|
| **Blind customer loss (Churn):** Owners only react after a subscriber cancels, when acquiring a new customer costs 5× more than keeping an existing one. | Flags at-risk accounts early (`≥ 38%` cancellation risk) and explains the exact plain-English reasons (e.g., *"New customer on Month-to-month Fiber paying manually"*). | Saves recurring monthly & annual subscription revenue before cancellation happens. |
| **Hidden overcharging frustration:** Legacy subscribers sometimes pay \$5–\$10/mo more than current rates for the same services, driving silent resentment and churn. | Automatically calculates the **Fair Plan Price** from active services and alerts staff whenever a customer is paying above typical rates. | Builds customer trust and eliminates price-driven cancellations with 1-click fair price matching. |
| **Guesswork on retention discounts:** Giving \$15/mo discounts to everyone destroys profit margins. | The **Retention Offer Planner** tests contract upgrades, free support bundles, auto-pay, and small credits, calculating **Estimated Yearly Revenue Saved** after discount costs. | Protects profit margins by recommending the highest-ROI offer that moves the customer into the **Safe Zone**. |
| **Unfocused daily support calls:** Support staff don't know which 20 customers out of 500 to call first today. | **Bulk Customer List** scores hundreds of accounts in one click and sorts the highest-risk **`Needs Call`** accounts right to the top. | Maximizes daily retention team productivity and tracks total **Monthly & Yearly Revenue at Risk**. |

---

## 3. How Does It Work Under the Hood?

Even though the user interface speaks 100% plain business English, every button and card is powered live by our **three winning full from-scratch Machine Learning models** plus **live SHAP Explainable AI**:

```
Customer Input (Form, ID Lookup, or Uploaded CSV)
        │
        ▼
Leak-Safe Preprocessor (Encodes services + applies train-only Median & StandardScaler)
        │
        ├──► 1. CLASSIFICATION ENGINE (From-Scratch 60-Tree Random Forest, t* = 0.38)
        │       ├─ Predicts exact Cancellation Probability (%) & Safe / Needs-Attention status
        │       └─ Runs Live SHAP Waterfall -> translated into plain-English "Top Reasons"
        │
        ├──► 2. REGRESSION ENGINE (From-Scratch Ridge Regression, α = 0.5, R² = 0.9987)
        │       ├─ Predicts Fair Monthly Plan Price ($/mo) within $0.81 average accuracy
        │       └─ Compares Actual Bill vs. Fair Price to detect Overpaying or Discounts
        │
        └──► 3. CLUSTERING ENGINE (From-Scratch Unsupervised K-Means++, K = 4)
                ├─ Maps (Tenure, Monthly Bill, Total Paid) to the nearest of 4 Customer Groups
                └─ Draws live 2D Group Map ("This Customer") & prescribes a Care Playbook
```

### Quick Viva Mapping (How Business Features Map to Your ML Syllabus)
- **"Will This Customer Stay?" Card** → **Classification (`Random Forest`) + `SHAP` (`PermutationExplainer`)** + **`ROC`-guided threshold (`0.38`)**.
- **"Is Their Monthly Bill Fair?" Card** → **Regression (`Ridge L2 Regression`) + Analytical Linear `SHAP`**.
- **"Customer Group & Care Tip" Card** → **Unsupervised Clustering (`K-Means, K = 4`)** in 3D behavioral space (`tenure`, `MonthlyCharges`, `TotalCharges`).

---

## 4. Complete Feature Breakdown (Tab by Tab)

### Tab 1: `Check a Customer` (Single-Account Health & Pricing Check)
- **4 One-Click Example Profiles:** Instantly load *At-Risk New Fiber Customer*, *Overpaying Subscriber*, *Happy Long-Term VIP*, or *New Basic Phone User* during demos.
- **Live Customer ID Search (`7,043` Real Accounts):** Type any ID (e.g., `9237` or `7590`) to load a real telecom subscriber and view their historical account outcome badge.
- **Friendly Service Form with Clickable Add-On Chips:** Clean slider for *Time With Our Service (`0–72` months)*, simple plan selectors, and **6 one-click toggle chips** (`🛡 Online Security`, `☁ Cloud Backup`, `📱 Device Care`, `🎧 Priority Support`, `📺 Streaming TV`, `🎬 Movies Pack`) that automatically disable if *No Internet* is chosen.
- **Top Executive Action Banner:** Instant color-coded summary (Red = *Retention Outreach Needed*, Amber = *Moderate Watchlist*, Green = *Healthy & Loyal Account*) with a **`Build Retention Offer →`** shortcut.
- **3 Side-by-Side Decision Cards:**
  1. **Retention Check (*Will This Customer Stay?*):** Animated risk gauge + top plain-English risk/loyalty reasons (`↑ +13% risk` / `↓ -16% safer`).
  2. **Price Check (*Is Their Monthly Bill Fair?*):** *They Currently Pay* vs. *Fair Price for Plan*, active service price breakdown, and a 1-click **`Match Bill to Fair Plan Price`** button.
  3. **Customer Profile (*Customer Group & Care Tip*):** Places **`This Customer`** on a visual 4-group map (*New Starter*, *Loyal Saver*, *New High-Spend*, *Loyal VIP*), shows historical group cancellation rates, and recommends a care action.

### Tab 2: `Retention Offer Planner` (What-If Deal & ROI Calculator)
- **Interactive Offer Controls:** Test upgrading the contract (`1-Year` / `2-Year`), switching to `Credit Card / Bank Auto-Pay`, bundling complimentary `Online Security` and `Priority Support`, or adjusting the monthly promotional price.
- **Ranked Retention Options:** Compares your custom offer against 4 proven retention packages, showing:
  - **Before → After Cancel Risk** (e.g., `72% → 19%`)
  - **`✓ Moves Customer to Safe Zone`** confirmation badge
  - **Estimated Yearly Revenue Saved (`+$/yr`)** after subtracting the promotional discount cost
- **1-Click Apply:** Click **`Apply Custom Offer to Customer`** to load the winning retention deal back into Tab 1 and verify the account turning green (`Safe & Loyal`).

### Tab 3: `Bulk Customer List` (Manager's Daily Outreach Queue)
- **1-Click Sample Cohort OR Custom CSV Upload:** Test immediately with **`⚡ Load 100-Customer Sample List`** or upload `sample_bulk_customers_test.csv` (or any subscriber CSV).
- **5 Executive Portfolio KPIs:** *Customers Checked*, *Need Retention Call Today*, *Monthly Revenue at Risk*, *Yearly Revenue at Risk*, and *Paying Above Fair Price*.
- **4 Customer Group Breakdown Cards:** Shows subscriber count, call alerts, and average monthly bill per group.
- **Priority Outreach Queue:** Automatically sorts customers from **highest cancellation risk (`80%+ Needs Call`) down to `1% Safe`**, includes instant search filtering, a 1-click **`Open →`** button on every row to inspect that individual customer in Tab 1, and **`⬇ Export Results CSV`**.

### Tab 4: `System Accuracy & Reports` (Stakeholder & Faculty Verification)
- **15-Algorithm Comparison Tables:** Cleanly separated from the daily business tabs so business users aren't overwhelmed, while giving stakeholders and faculty 1-click access to all 5 Churn models, 5 Pricing models, and 5 Grouping models.
- **Full-Screen Chart Lightbox:** Click any of the 11 high-resolution 300-DPI Seaborn, ROC Curve, Ward Dendrogram, and SHAP charts to zoom full-screen.
- **Offline Mobile App Bundle Download:** One-click download of `mobile_model_bundle.json` (`414 KB`) for offline Android integration.

### Header Utilities
- **🖨 Print Summary:** Formats the current customer health report cleanly for printing or saving as a PDF executive sheet.
- **🌙 Dark Mode / ☀️ Light Mode:** Instant high-contrast theme switching.

---

## 5. How to Launch & Use the Web App

### Starting the App Locally
- **Option A (1-Click on Windows):** Double-click `run_webapp.bat` in the project folder — it starts the server and opens `http://127.0.0.1:8000` automatically.
- **Option B (Terminal Command):**
  ```powershell
  python -m uvicorn app_web.main:app --host 127.0.0.1 --port 8000
  ```
  Then open **http://127.0.0.1:8000** in any browser.

### Testing the Bulk Customer List Module with `sample_bulk_customers_test.csv`
1. Open **http://127.0.0.1:8000** and click the **`Bulk Customer List`** tab.
2. Click **`📂 Upload Your Customer CSV`** and select `sample_bulk_customers_test.csv` from the project root (`50` realistic active customer accounts with no `Churn` answer column, just like a real CRM export).
3. Verify the instant portfolio results:
   - **Customers Checked:** `50`
   - **Need Retention Call Today:** `15 customers`
   - **Monthly Revenue at Risk:** `$1,130/mo` (`$13,565/yr`)
   - **Paying Above Fair Price:** `5 customers`
4. Click **`Open →`** on the top high-risk row to jump straight into **`Check a Customer`**, then click **`Build Retention Offer →`** to design a deal that moves them to the Safe Zone!

---

## 6. Recommended 3-Minute Live Faculty Presentation Script

1. **Minute 1 — Single Customer Check (`Tab 1`):**
   - Start on *At-Risk New Fiber Customer* (`72%` risk, paying `+$4.53` above fair price). Point out how **Classification + SHAP** explain *why* they might leave, **Regression** flags the `+$4.53` overcharge, and **K-Means Clustering** identifies them as a *New High-Spend Subscriber*.
   - Click **`Match Bill to Fair Plan Price`** and toggle **`🛡 Online Security`** to show real-time ~37 ms updates.
2. **Minute 2 — Saving the Customer (`Tab 2`):**
   - Click **`Build Retention Offer →`**, show how upgrading to a **1-Year Plan + Free Support + Auto-Pay** drops cancellation risk into the **Safe Zone** and calculates net yearly revenue saved, then click **`Apply Custom Offer to Customer`** to watch the banner turn **Green (`Healthy & Loyal`)**.
3. **Minute 3 — Manager Bulk Queue & Proof (`Tab 3` & `Tab 4`):**
   - Upload `sample_bulk_customers_test.csv` on **Bulk Customer List** to show the sorted call queue and revenue at risk, then briefly click **System Accuracy & Reports** to show the 15 from-scratch benchmark tables, ROC curves, and SHAP charts backing the product.

---

## 7. Free Hosting Options (`$0` Forever — No Docker & No Credit Card Required)

Because Hugging Face recently restricted **Docker Spaces** to paid PRO accounts (`$9/mo`), CustomerLens ships with **two 100% free (`$0`) no-Docker cloud setups**:

1. **Hugging Face Spaces (`SDK: Static` — 100% Free, Instant, Never Sleeps!):**
   - **Folder to upload:** `deploy_hf_static/` (`index.html`, `styles.css`, `app.js`, `bundle.json`, `README.md`, and `figures/`).
   - **How it works:** Runs all 3 exact trained from-scratch models (`60-Tree Random Forest + SHAP`, `Ridge Regression`, and `K-Means K=4`), the Retention Offer Planner, and CSV Bulk Customer List directly in the browser from `bundle.json` (`~1 ms` latency, zero backend server sleep, `$0` forever).
   - *(Bonus)* You can also drag-and-drop the `deploy_hf_static/` folder straight onto `https://app.netlify.com/drop` for a live HTTPS link in 10 seconds!
2. **Render.com (`Python 3` Free Web Service Tier — Full FastAPI Server):**
   - **Config files included:** `render.yaml` (`runtime: python`, `plan: free`) and `requirements-web.txt`.
   - **Cost:** `$0/month` connected to GitHub (`Build Command: pip install -r requirements-web.txt`, `Start Command: uvicorn app_web.main:app --host 0.0.0.0 --port $PORT`, `Instance Type: Free`).
   - **Note:** Sleeps after 15 minutes of zero traffic (~40 seconds to wake on first click — just open the link 2 minutes before your presentation).
3. **Cloudflare Quick Tunnel (Instant Free Public URL From Your Laptop in 5 Seconds):**
   - **Cost:** `$0`, no account or signup required (`cloudflared tunnel --url http://127.0.0.1:8000`).
   - Generates a live `https://*.trycloudflare.com` link straight from your running laptop so your professor and teammates can open the app on their own phones/laptops during class!
