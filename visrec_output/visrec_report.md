# AI-Assisted Data Visualization Recommendation Report

**Generated:** 2026-06-06 08:36:51

**Dataset:** iris
**Rows:** 150 | **Columns:** 5

---

## 1. Data Profile

```
Dataset: 'iris'
Dimensions: 150 rows x 5 columns
Column composition: 4 numeric, 1 categorical, 0 temporal, 0 boolean
Missing values: 0 (0.0%)
Duplicate rows: 1
Numeric columns: sepal_length, sepal_width, petal_length, petal_width
Categorical columns: species

Key Insights (4 found):
  - [outliers] Column "sepal_width" has 4 outliers (2.7%)
  - [strong_correlation] Strong positive correlation between "sepal_length" and "petal_length" (r=0.87)
  - [strong_correlation] Strong positive correlation between "sepal_length" and "petal_width" (r=0.82)
  - [strong_correlation] Strong positive correlation between "petal_length" and "petal_width" (r=0.96)
```


## 2. Statistical Insights Detected

### 2.1. Outliers
- **Description:** Column "sepal_width" has 4 outliers (2.7%)
- **Severity:** low
- **Recommended Vis:** box

### 2.2. Strong Correlation
- **Description:** Strong positive correlation between "sepal_length" and "petal_length" (r=0.87)
- **Severity:** medium
- **Recommended Vis:** scatter

### 2.3. Strong Correlation
- **Description:** Strong positive correlation between "sepal_length" and "petal_width" (r=0.82)
- **Severity:** medium
- **Recommended Vis:** scatter

### 2.4. Strong Correlation
- **Description:** Strong positive correlation between "petal_length" and "petal_width" (r=0.96)
- **Severity:** medium
- **Recommended Vis:** scatter

## 3. GenAI Concepts Applied

### 3.1. Step-Wise Reasoning Pipeline
- **Reference:** DeepVIS (2025, Paper #24)
- **Implementation:** Multi-stage reasoning: Data Understanding -> Goal Determination -> Type Selection -> Encoding -> Ranking

### 3.2. Multi-Objective Alignment
- **Reference:** Aligning Text, Code, Vision (2026, Paper #25)
- **Implementation:** Balanced optimization across data fit, perceptual effectiveness, analytical coverage, and diversity

### 3.3. Knowledge Graph Rules
- **Reference:** KG4Vis (2022, Paper #8)
- **Implementation:** Rule-based vis type applicability conditions encoded from visualization best practices

### 3.4. Insight-Centric Ranking
- **Reference:** Insight-centric VisRec (2021, Paper #13)
- **Implementation:** Visualizations ranked by statistical insight significance and data characteristics

### 3.5. Schema-Aware Prompt Design
- **Reference:** Prompt4Vis (2024, Paper #22)
- **Implementation:** Context-aware column selection based on data schema and analytical goals

### 3.6. NL-to-Spec Mapping
- **Reference:** NL4DV-LLM (2024, Paper #21)
- **Implementation:** Natural language dataset description mapped to analytic specifications

### 3.7. Sentence Embedding Understanding
- **Reference:** GenAI Embedding Model
- **Implementation:** Semantic understanding of dataset context via sentence-transformers embeddings

## 4. Visualization Recommendations

### 4.1. SCATTER Chart
- **Description:** Showing relationships between two numerical variables
- **Columns:** sepal_length, sepal_width, species
- **Analytical Goal:** correlation_analysis
- **Confidence:** 1.00
- **Rationale:** Showing relationships between two numerical variables | Columns: sepal_length, sepal_width, species | Goal: Explore relationships between numeric variables | Confidence: 1.00 | Perceptual score: 0.85 | Data fit: satisfied
- **GenAI Step:** DeepVIS Step 3 -> Goal 'correlation_analysis' -> Type 'scatter'
- **Paper Reference:** KG4Vis(2022)+DeepVIS(2025)+MultiObjAlign(2026)

### 4.2. SCATTER Chart
- **Description:** Showing relationships between two numerical variables
- **Columns:** sepal_length, petal_length, species
- **Analytical Goal:** correlation_analysis
- **Confidence:** 1.00
- **Rationale:** Showing relationships between two numerical variables | Columns: sepal_length, petal_length, species | Goal: Explore relationships between numeric variables | Confidence: 1.00 | Perceptual score: 0.85 | Data fit: satisfied
- **GenAI Step:** DeepVIS Step 3 -> Goal 'correlation_analysis' -> Type 'scatter'
- **Paper Reference:** KG4Vis(2022)+DeepVIS(2025)+MultiObjAlign(2026)

### 4.3. SCATTER Chart
- **Description:** Showing relationships between two numerical variables
- **Columns:** sepal_length, petal_width, species
- **Analytical Goal:** correlation_analysis
- **Confidence:** 1.00
- **Rationale:** Showing relationships between two numerical variables | Columns: sepal_length, petal_width, species | Goal: Explore relationships between numeric variables | Confidence: 1.00 | Perceptual score: 0.85 | Data fit: satisfied
- **GenAI Step:** DeepVIS Step 3 -> Goal 'correlation_analysis' -> Type 'scatter'
- **Paper Reference:** KG4Vis(2022)+DeepVIS(2025)+MultiObjAlign(2026)

### 4.4. BAR Chart
- **Description:** Comparing values across categories
- **Columns:** species, sepal_length
- **Analytical Goal:** comparison_analysis
- **Confidence:** 1.00
- **Rationale:** Comparing values across categories | Columns: species, sepal_length | Goal: Compare numeric values across categories | Confidence: 1.00 | Perceptual score: 0.92 | Data fit: satisfied
- **GenAI Step:** DeepVIS Step 3 -> Goal 'comparison_analysis' -> Type 'bar'
- **Paper Reference:** KG4Vis(2022)+DeepVIS(2025)+MultiObjAlign(2026)

### 4.5. BAR Chart
- **Description:** Comparing values across categories
- **Columns:** species, sepal_width
- **Analytical Goal:** comparison_analysis
- **Confidence:** 1.00
- **Rationale:** Comparing values across categories | Columns: species, sepal_width | Goal: Compare numeric values across categories | Confidence: 1.00 | Perceptual score: 0.92 | Data fit: satisfied
- **GenAI Step:** DeepVIS Step 3 -> Goal 'comparison_analysis' -> Type 'bar'
- **Paper Reference:** KG4Vis(2022)+DeepVIS(2025)+MultiObjAlign(2026)

### 4.6. BAR Chart
- **Description:** Comparing values across categories
- **Columns:** species, petal_length
- **Analytical Goal:** comparison_analysis
- **Confidence:** 1.00
- **Rationale:** Comparing values across categories | Columns: species, petal_length | Goal: Compare numeric values across categories | Confidence: 1.00 | Perceptual score: 0.92 | Data fit: satisfied
- **GenAI Step:** DeepVIS Step 3 -> Goal 'comparison_analysis' -> Type 'bar'
- **Paper Reference:** KG4Vis(2022)+DeepVIS(2025)+MultiObjAlign(2026)

### 4.7. HEATMAP Chart
- **Description:** Correlation matrix or grid of values
- **Columns:** sepal_length, sepal_width, petal_length, petal_width
- **Analytical Goal:** correlation_analysis
- **Confidence:** 1.00
- **Rationale:** Correlation matrix or grid of values | Columns: sepal_length, sepal_width, petal_length | Goal: Explore relationships between numeric variables | Confidence: 1.00 | Perceptual score: 0.80 | Data fit: satisfied
- **GenAI Step:** DeepVIS Step 3 -> Goal 'correlation_analysis' -> Type 'heatmap'
- **Paper Reference:** KG4Vis(2022)+DeepVIS(2025)+MultiObjAlign(2026)

### 4.8. BOX Chart
- **Description:** Distribution comparison across categories
- **Columns:** species, sepal_length
- **Analytical Goal:** comparison_analysis
- **Confidence:** 0.99
- **Rationale:** Distribution comparison across categories | Columns: species, sepal_length | Goal: Compare numeric values across categories | Confidence: 0.99 | Perceptual score: 0.78 | Data fit: satisfied
- **GenAI Step:** DeepVIS Step 3 -> Goal 'comparison_analysis' -> Type 'box'
- **Paper Reference:** KG4Vis(2022)+DeepVIS(2025)+MultiObjAlign(2026)

### 4.9. BOX Chart
- **Description:** Distribution comparison across categories
- **Columns:** species, sepal_width
- **Analytical Goal:** comparison_analysis
- **Confidence:** 0.99
- **Rationale:** Distribution comparison across categories | Columns: species, sepal_width | Goal: Compare numeric values across categories | Confidence: 0.99 | Perceptual score: 0.78 | Data fit: satisfied
- **GenAI Step:** DeepVIS Step 3 -> Goal 'comparison_analysis' -> Type 'box'
- **Paper Reference:** KG4Vis(2022)+DeepVIS(2025)+MultiObjAlign(2026)

### 4.10. BOX Chart
- **Description:** Distribution comparison across categories
- **Columns:** species, petal_length
- **Analytical Goal:** comparison_analysis
- **Confidence:** 0.99
- **Rationale:** Distribution comparison across categories | Columns: species, petal_length | Goal: Compare numeric values across categories | Confidence: 0.99 | Perceptual score: 0.78 | Data fit: satisfied
- **GenAI Step:** DeepVIS Step 3 -> Goal 'comparison_analysis' -> Type 'box'
- **Paper Reference:** KG4Vis(2022)+DeepVIS(2025)+MultiObjAlign(2026)

### 4.11. HISTOGRAM Chart
- **Description:** Distribution of a single numerical variable
- **Columns:** sepal_length
- **Analytical Goal:** distribution_analysis
- **Confidence:** 0.98
- **Rationale:** Distribution of a single numerical variable | Columns: sepal_length | Goal: Understand data distributions and spread | Confidence: 0.98 | Perceptual score: 0.82 | Data fit: satisfied
- **GenAI Step:** DeepVIS Step 3 -> Goal 'distribution_analysis' -> Type 'histogram'
- **Paper Reference:** KG4Vis(2022)+DeepVIS(2025)+MultiObjAlign(2026)

### 4.12. HISTOGRAM Chart
- **Description:** Distribution of a single numerical variable
- **Columns:** sepal_width
- **Analytical Goal:** distribution_analysis
- **Confidence:** 0.98
- **Rationale:** Distribution of a single numerical variable | Columns: sepal_width | Goal: Understand data distributions and spread | Confidence: 0.98 | Perceptual score: 0.82 | Data fit: satisfied
- **GenAI Step:** DeepVIS Step 3 -> Goal 'distribution_analysis' -> Type 'histogram'
- **Paper Reference:** KG4Vis(2022)+DeepVIS(2025)+MultiObjAlign(2026)

## 5. Generated Visualizations

### 5.1. SCATTER Chart
![scatter](png\scatter_sepal_length_sepal_width.png)
[Interactive Version](html\scatter_sepal_length_sepal_width.html)

### 5.2. SCATTER Chart
![scatter](png\scatter_sepal_length_petal_length.png)
[Interactive Version](html\scatter_sepal_length_petal_length.html)

### 5.3. SCATTER Chart
![scatter](png\scatter_sepal_length_petal_width.png)
[Interactive Version](html\scatter_sepal_length_petal_width.html)

### 5.4. BAR Chart
![bar](png\bar_species_sepal_length.png)
[Interactive Version](html\bar_species_sepal_length.html)

### 5.5. BAR Chart
![bar](png\bar_species_sepal_width.png)
[Interactive Version](html\bar_species_sepal_width.html)

### 5.6. BAR Chart
![bar](png\bar_species_petal_length.png)
[Interactive Version](html\bar_species_petal_length.html)

### 5.7. HEATMAP Chart
![heatmap](png\heatmap_sepal_length_sepal_width.png)
[Interactive Version](html\heatmap_sepal_length_sepal_width.html)

### 5.8. BOX Chart
![box](png\box_species_sepal_length.png)
[Interactive Version](html\box_species_sepal_length.html)

### 5.9. BOX Chart
![box](png\box_species_sepal_width.png)
[Interactive Version](html\box_species_sepal_width.html)

### 5.10. BOX Chart
![box](png\box_species_petal_length.png)
[Interactive Version](html\box_species_petal_length.html)

### 5.11. HISTOGRAM Chart
![histogram](png\histogram_sepal_length.png)
[Interactive Version](html\histogram_sepal_length.html)

### 5.12. HISTOGRAM Chart
![histogram](png\histogram_sepal_width.png)
[Interactive Version](html\histogram_sepal_width.html)

## 6. Recommended Dashboard Layout

- **Grid:** 4x2
- **Charts:** 8
- **Analytical Goals Covered:** correlation_analysis, comparison_analysis

### Dashboard Grid Layout:

- Row 1, Col 1: SCATTER (Goal: correlation_analysis)

- Row 1, Col 2: SCATTER (Goal: correlation_analysis)

- Row 2, Col 1: SCATTER (Goal: correlation_analysis)

- Row 2, Col 2: BAR (Goal: comparison_analysis)

- Row 3, Col 1: BAR (Goal: comparison_analysis)

- Row 3, Col 2: BAR (Goal: comparison_analysis)

- Row 4, Col 1: HEATMAP (Goal: correlation_analysis)

- Row 4, Col 2: BOX (Goal: comparison_analysis)

## 7. References

| ID | Year | Title | Venue |
|----|------|-------|-------|
| #01 | 2020 | ML-based Visualization Recommendation | KDD |
| #02 | 2020 | NL4DV Toolkit | IEEE VIS |
| #08 | 2022 | KG4Vis: Knowledge Graph for VisRec | IEEE TVCG |
| #11 | 2021 | MultiVision: Deep Learning Dashboard Rec | IEEE TVCG |
| #13 | 2021 | Insight-centric Visualization Recommendation | arXiv |
| #14 | 2022 | DashBot: Deep RL Dashboard Generation | IEEE TVCG |
| #16 | 2023 | LIDA: LLM-based Visualization Generation | ACL Demo |
| #17 | 2023 | LLM4Vis: Explainable VisRec using ChatGPT | EMNLP |
| #21 | 2024 | NL4DV-LLM: Analytic Specs from NL | NLVIZ |
| #22 | 2024 | Prompt4Vis: LLM Prompting for VisRec | arXiv/VLDB |
| #24 | 2025 | DeepVIS: Step-Wise Reasoning NL2VIS | arXiv |
| #25 | 2026 | Multi-Objective Instruction-Tuning for Text2VIS | EACL |

---

*Report generated by AI-Assisted Data Visualization Recommendation System
*Based on 25 research papers (2020-2026)
*Latest GenAI concepts: DeepVIS (2025) + Multi-Objective Alignment (2026)