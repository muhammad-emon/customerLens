# How to Open & Compile Your IEEE Report on Overleaf (1-Click Upload)

Everything needed for Overleaf is pre-packaged inside **`CustomerLens_Overleaf_IEEE.zip`** (and pre-compiled for preview in **`CustomerLens_IEEE_Report.pdf`** — strictly **6 pages**).

## 1-Minute Overleaf Steps

1. Go to **https://www.overleaf.com** and log in.
2. Click **`New Project`** → **`Upload Project`**.
3. Drag and drop **`CustomerLens_Overleaf_IEEE.zip`** (`main.tex` + `figures/` folder with all 8 300-DPI charts).
4. Once Overleaf opens **`main.tex`**, scroll to **lines 21–24** and replace the placeholder team names, student IDs, university name, and email addresses with yours:
   ```latex
   \author{
   \IEEEauthorblockN{Your Full Name\IEEEauthorrefmark{1}, Teammate Two\IEEEauthorrefmark{1}, and Teammate Three\IEEEauthorrefmark{1}}
   \IEEEauthorblockA{\IEEEauthorrefmark{1}Department of Computer Science and Engineering, Your University Name\\
   Email: \{your.email, teammate2, teammate3\}@university.edu}
   }
   ```
5. Click **`Recompile`** (`pdfLaTeX` — Overleaf's default compiler — works out of the box with zero extra settings) and click **`Download PDF`**.

## Faculty Requirement Checklist Verified Inside `main.tex`

- **Strict Page Limit:** Verified **6 pages** (`\documentclass[conference]{IEEEtran}`).
- **7.1 Complete Section Structure:** *Abstract*, *I. Introduction*, *II. Literature Review*, *III. Methodology*, *IV. Results and Analysis*, *V. Conclusion*, *VI. Future Work*, and *References* (`13` real, verifiable academic & benchmark citations).
- **7.2 Abstract (4 Mandatory Elements):** Summary of CustomerLens, gaps in prior single-task/leaky studies, how our leak-free 15-from-scratch-model + SHAP + SaaS pipeline is built, and exact holdout metrics across Classification, Regression, and Clustering.
- **7.4 Literature Review:** Reviews 8 real telecom churn & XAI studies (`Ullah et al.`, `Ahmad et al.`, `Wu et al.`, `Lalwani et al.`, `Asif et al.`, `Ali et al.`, `Gaddamwar`, `Roy`) + **Table I** comparing their gaps against CustomerLens.
- **7.5 Written + Graphical Results & Analysis:**
  - **Classification:** Table II (`5` from-scratch models + `t*` + `Train Time (s)`) + Seaborn Confusion Matrices (`Fig. 2`) + Grouped Metrics & Overlaid **ROC Curves** (`Fig. 3`) + Global Beeswarm & Local Waterfall **Churn SHAP** (`Fig. 4`).
  - **Regression:** Table III (`5` from-scratch models + `MAE/MSE/RMSE/R²` + `Train Time (s)`) + Error/Residual Diagnostics (`Fig. 5`) + **Billing SHAP** (`Fig. 6`).
  - **Clustering:** Table IV (`5` unsupervised models + Train/20%-Test Silhouette, Davies-Bouldin, Calinski-Harabasz, Unseen Assignment, `Train Time (s)`) + Table V (`4` discovered K-Means personas & post-hoc churn rates) + 5-Model Partition Grid & Seaborn Persona Heatmap (`Fig. 7`).
  - **Deployed Web App:** Live SaaS Web Application screenshot (`Fig. 8`) + single-customer triage, counterfactual What-If offer simulation, and 50-account CRM bulk evaluation.
