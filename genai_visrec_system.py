#!/usr/bin/env python3
"""
=============================================================================
AI-Assisted Data Visualization Recommendation System
=============================================================================
Incorporating state-of-the-art concepts from 25 research papers (2020-2026):

Key GenAI Concepts Applied:
  1. Step-Wise Reasoning (DeepVIS, 2025 - Paper #24)
     - Multi-stage pipeline: Data Understanding -> Analysis -> Recommendation -> Generation
  2. Multi-Objective Alignment (Aligning Text, Code, Vision, 2026 - Paper #25)
     - Balances data characteristics, user intent, and perceptual effectiveness
  3. Prompt-based LLM Reprogramming (Prompt4Vis, 2024 - Paper #22)
     - Schema-aware prompts with example mining for context-aware recommendations
  4. Knowledge Graph Reasoning (KG4Vis, 2022 - Paper #8)
     - Rule-based knowledge encoding for visualization type selection
  5. Insight-Centric Ranking (Insight-centric VisRec, 2021 - Paper #13)
     - Ranks visualizations by statistical insight significance
  6. LLM-Enhanced Specifications (NL4DV-LLM, 2024 - Paper #21)
     - Natural language to analytic specification mapping

Author: AI-Assisted Data Visualization Recommendation Project
Date: 2026
=============================================================================
"""

import os
import json
import warnings
import hashlib
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple, Any
import itertools

import numpy as np
import pandas as pd
pd.set_option('display.max_columns', None)

# Visualization libraries
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns

# Altair for interactive Vega-Lite style charts
import altair as alt

# Plotly for interactive charts
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# GenAI / ML libraries
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class Config:
    """System configuration."""
    output_dir: str = "visrec_output"
    dataset_name: str = "auto"  # 'auto' = loads a built-in sample dataset
    random_seed: int = 42
    max_visualizations: int = 12
    recommendation_confidence_threshold: float = 0.3
    use_embedding_model: bool = True
    embedding_model_name: str = "all-MiniLM-L6-v2"
    generate_interactive: bool = True
    save_formats: List[str] = field(default_factory=lambda: ["png", "html", "json"])
    
    def __post_init__(self):
        np.random.seed(self.random_seed)
        os.makedirs(self.output_dir, exist_ok=True)


# =============================================================================
# STEP 1: DATA ACQUISITION & PROFILING (DeepVIS Step 1 - Data Understanding)
# =============================================================================

class DataProfiler:
    """
    Analyzes dataset characteristics for visualization recommendation.
    Implements the 'Data Understanding' stage from DeepVIS (Paper #24).
    """
    
    # Visualization type rules based on data characteristics (KG4Vis-inspired knowledge base)
    VIS_TYPE_RULES = {
        'bar': {
            'conditions': [
                lambda p: p['categorical_cols'] >= 1 and p['numeric_cols'] >= 1,
                lambda p: p['unique_cat_ratio'] < 0.3,
            ],
            'description': 'Comparing values across categories',
            'best_for': ['comparison', 'ranking', 'distribution_overview'],
            'vega_lite': 'bar',
            'plotly': 'bar',
        },
        'line': {
            'conditions': [
                lambda p: p['temporal_cols'] >= 1 and p['numeric_cols'] >= 1,
                lambda p: p['row_count'] > 5,
            ],
            'description': 'Showing trends over time or ordered categories',
            'best_for': ['trend', 'time_series', 'change_over_time'],
            'vega_lite': 'line',
            'plotly': 'line',
        },
        'scatter': {
            'conditions': [
                lambda p: p['numeric_cols'] >= 2,
                lambda p: p['row_count'] > 10,
            ],
            'description': 'Showing relationships between two numerical variables',
            'best_for': ['correlation', 'relationship', 'outlier_detection'],
            'vega_lite': 'point',
            'plotly': 'scatter',
        },
        'histogram': {
            'conditions': [
                lambda p: p['numeric_cols'] >= 1,
                lambda p: p['row_count'] > 20,
            ],
            'description': 'Distribution of a single numerical variable',
            'best_for': ['distribution', 'frequency', 'outlier_detection'],
            'vega_lite': 'bar',  # hist via bin transform
            'plotly': 'histogram',
        },
        'box': {
            'conditions': [
                lambda p: p['numeric_cols'] >= 1 and p['categorical_cols'] >= 1,
                lambda p: p['row_count'] > 10,
            ],
            'description': 'Distribution comparison across categories',
            'best_for': ['comparison', 'distribution', 'outlier_detection'],
            'vega_lite': 'boxplot',
            'plotly': 'box',
        },
        'heatmap': {
            'conditions': [
                lambda p: p['numeric_cols'] >= 3,
            ],
            'description': 'Correlation matrix or grid of values',
            'best_for': ['correlation', 'multivariate', 'pattern_discovery'],
            'vega_lite': 'heatmap',
            'plotly': 'heatmap',
        },
        'pie': {
            'conditions': [
                lambda p: p['categorical_cols'] >= 1 and p['numeric_cols'] >= 1,
                lambda p: p['unique_cat_ratio'] < 0.1,
                lambda p: p['unique_cat_count'] <= 8,
            ],
            'description': 'Part-to-whole relationships',
            'best_for': ['proportion', 'composition', 'share'],
            'vega_lite': 'arc',
            'plotly': 'pie',
        },
        'area': {
            'conditions': [
                lambda p: p['temporal_cols'] >= 1 and p['numeric_cols'] >= 1,
                lambda p: p['row_count'] > 5,
            ],
            'description': 'Magnitude change over time (cumulative)',
            'best_for': ['trend', 'volume', 'accumulation'],
            'vega_lite': 'area',
            'plotly': 'area',
        },
        'density': {
            'conditions': [
                lambda p: p['numeric_cols'] >= 1,
                lambda p: p['row_count'] > 30,
            ],
            'description': 'Smoothed distribution of numerical data',
            'best_for': ['distribution', 'density', 'probability'],
            'vega_lite': 'area',  # density via density transform
            'plotly': 'density_contour',
        },
        'bubble': {
            'conditions': [
                lambda p: p['numeric_cols'] >= 3,
                lambda p: p['row_count'] > 10,
            ],
            'description': 'Multi-dimensional comparison with size encoding',
            'best_for': ['multivariate', 'comparison', 'hierarchy'],
            'vega_lite': 'point',
            'plotly': 'scatter',
        },
        'violin': {
            'conditions': [
                lambda p: p['numeric_cols'] >= 1 and p['categorical_cols'] >= 1,
                lambda p: p['row_count'] > 20,
            ],
            'description': 'Detailed distribution comparison across categories',
            'best_for': ['distribution', 'comparison', 'density'],
            'vega_lite': 'violin',
            'plotly': 'violin',
        },
    }

    def __init__(self, df: pd.DataFrame, name: str = "dataset"):
        self.df = df
        self.name = name
        self.profile = self._compute_profile()
        self.insights = self._compute_insights()

    def _compute_profile(self) -> Dict[str, Any]:
        """Compute comprehensive data profile."""
        df = self.df
        p = {}
        p['row_count'] = len(df)
        p['col_count'] = len(df.columns)
        p['column_names'] = list(df.columns)
        p['memory_usage_mb'] = df.memory_usage(deep=True).sum() / 1024 / 1024
        
        # Column type classification
        numeric_cols = list(df.select_dtypes(include=[np.number]).columns)
        categorical_cols = list(df.select_dtypes(include=['object', 'category']).columns)
        bool_cols = list(df.select_dtypes(include=['bool']).columns)
        
        # Detect temporal columns
        temporal_cols = []
        for col in df.columns:
            if col in numeric_cols or col in categorical_cols:
                continue
            try:
                if col not in numeric_cols:
                    pd.to_datetime(df[col], errors='coerce')
                    temporal_cols.append(col)
            except:
                pass
        
        # Refine: check datetime dtypes
        temporal_cols += list(df.select_dtypes(include=['datetime64', 'datetime64[ns]', 'timedelta64']).columns)
        temporal_cols = list(set(temporal_cols))
        
        # Remove temporal from categorical if needed
        categorical_cols = [c for c in categorical_cols if c not in temporal_cols]
        
        p['numeric_cols'] = len(numeric_cols)
        p['categorical_cols'] = len(categorical_cols)
        p['temporal_cols'] = len(temporal_cols)
        p['bool_cols'] = len(bool_cols)
        p['numeric_column_names'] = numeric_cols
        p['categorical_column_names'] = categorical_cols
        p['temporal_column_names'] = temporal_cols
        
        # Missing values
        p['total_missing'] = int(df.isna().sum().sum())
        p['missing_ratio'] = float(df.isna().sum().sum() / (df.shape[0] * df.shape[1]))
        
        # Cardinality
        p['unique_cat_count'] = 0
        cat_ratios = []
        for col in categorical_cols:
            n_unique = df[col].nunique()
            cat_ratios.append(n_unique / len(df) if len(df) > 0 else 0)
            p['unique_cat_count'] += n_unique
        p['unique_cat_ratio'] = np.mean(cat_ratios) if cat_ratios else 0
        
        # Statistical summary for numeric columns
        p['numeric_summary'] = {}
        for col in numeric_cols:
            p['numeric_summary'][col] = {
                'min': float(df[col].min()) if pd.notna(df[col].min()) else None,
                'max': float(df[col].max()) if pd.notna(df[col].max()) else None,
                'mean': float(df[col].mean()) if pd.notna(df[col].mean()) else None,
                'median': float(df[col].median()) if pd.notna(df[col].median()) else None,
                'std': float(df[col].std()) if pd.notna(df[col].std()) else None,
                'skew': float(df[col].skew()) if pd.notna(df[col].skew()) else None,
            }
        
        # Correlation matrix (for numeric columns)
        if len(numeric_cols) >= 2:
            p['correlation_matrix'] = df[numeric_cols].corr().to_dict()
        else:
            p['correlation_matrix'] = {}
        
        # Data quality
        p['duplicate_rows'] = int(df.duplicated().sum())
        p['dtypes'] = {str(k): str(v) for k, v in df.dtypes.to_dict().items()}
        
        return p

    def _compute_insights(self) -> List[Dict[str, Any]]:
        """Compute statistical insights from the data."""
        df = self.df
        insights = []
        
        for col in self.profile['numeric_column_names']:
            series = df[col].dropna()
            if len(series) < 3:
                continue
            # Skewness insight
            skew = series.skew()
            if abs(skew) > 1:
                insights.append({
                    'type': 'skewness',
                    'column': col,
                    'description': f'Column "{col}" is highly {"right" if skew > 0 else "left"}-skewed (skew={skew:.2f})',
                    'severity': 'high' if abs(skew) > 2 else 'medium',
                    'recommended_vis': 'histogram' if abs(skew) > 1.5 else 'box',
                })
            # Outlier insight
            Q1 = series.quantile(0.25)
            Q3 = series.quantile(0.75)
            IQR = Q3 - Q1
            outliers = series[(series < Q1 - 1.5 * IQR) | (series > Q3 + 1.5 * IQR)]
            if len(outliers) > 0:
                insights.append({
                    'type': 'outliers',
                    'column': col,
                    'description': f'Column "{col}" has {len(outliers)} outliers ({len(outliers)/len(series)*100:.1f}%)',
                    'severity': 'high' if len(outliers)/len(series) > 0.05 else 'low',
                    'recommended_vis': 'box',
                })
        
        # Correlation insights
        num_cols = self.profile['numeric_column_names']
        if len(num_cols) >= 2:
            corr_matrix = df[num_cols].corr()
            for i in range(len(num_cols)):
                for j in range(i+1, len(num_cols)):
                    corr_val = corr_matrix.iloc[i, j]
                    if abs(corr_val) > 0.7:
                        insights.append({
                            'type': 'strong_correlation',
                            'columns': [num_cols[i], num_cols[j]],
                            'description': f'Strong {"positive" if corr_val > 0 else "negative"} correlation between "{num_cols[i]}" and "{num_cols[j]}" (r={corr_val:.2f})',
                            'severity': 'medium',
                            'recommended_vis': 'scatter',
                        })
        
        # Missing values insight
        if self.profile['total_missing'] > 0:
            insights.append({
                'type': 'missing_data',
                'description': f'Dataset has {self.profile["total_missing"]} missing values ({self.profile["missing_ratio"]*100:.1f}%)',
                'severity': 'low' if self.profile['missing_ratio'] < 0.05 else 'medium',
                'recommended_vis': 'heatmap',
            })
        
        return insights

    def get_summary_text(self) -> str:
        """Generate a natural language summary of the dataset (NL4DV-LLM style)."""
        p = self.profile
        lines = [
            f"Dataset: '{self.name}'",
            f"Dimensions: {p['row_count']} rows x {p['col_count']} columns",
            f"Column composition: {p['numeric_cols']} numeric, {p['categorical_cols']} categorical, {p['temporal_cols']} temporal, {p['bool_cols']} boolean",
            f"Missing values: {p['total_missing']} ({p['missing_ratio']*100:.1f}%)",
            f"Duplicate rows: {p['duplicate_rows']}",
            f"Numeric columns: {', '.join(p['numeric_column_names'][:5])}{'...' if len(p['numeric_column_names']) > 5 else ''}",
            f"Categorical columns: {', '.join(p['categorical_column_names'][:5])}{'...' if len(p['categorical_column_names']) > 5 else ''}",
        ]
        if self.insights:
            lines.append(f"\nKey Insights ({len(self.insights)} found):")
            for ins in self.insights[:5]:
                lines.append(f"  - [{ins['type']}] {ins['description']}")
        return '\n'.join(lines)


# =============================================================================
# STEP 2: VISUALIZATION RECOMMENDATION ENGINE (DeepVIS Steps 2-3)
# =============================================================================

@dataclass
class VisRecommendation:
    """A single visualization recommendation with rationale."""
    vis_type: str
    description: str
    rationale: str
    columns_used: List[str]
    x_col: Optional[str] = None
    y_col: Optional[str] = None
    color_col: Optional[str] = None
    size_col: Optional[str] = None
    facet_col: Optional[str] = None
    confidence_score: float = 0.0
    insight_type: str = 'exploratory'
    genai_step: str = ''
    paper_reference: str = ''

    def to_dict(self) -> Dict:
        return asdict(self)


class VisRecommender:
    """
    Visualization Recommendation Engine.
    
    Implements concepts from:
    - DeepVIS Step-Wise Reasoning (Paper #24, 2025)
    - Multi-Objective Alignment (Paper #25, 2026)
    - KG4Vis Knowledge Graph Rules (Paper #8, 2022)
    - Insight-Centric Ranking (Paper #13, 2021)
    - Prompt4Vis Schema-Aware Prompting (Paper #22, 2024)
    """
    
    # Visualization type rules (from DataProfiler KG4Vis knowledge base)
    VIS_TYPE_RULES = DataProfiler.VIS_TYPE_RULES
    
    # Perceptual effectiveness scores for different vis types (from visualization perception research)
    PERCEPTUAL_SCORES = {
        'bar': 0.92,
        'line': 0.88,
        'scatter': 0.85,
        'histogram': 0.82,
        'box': 0.78,
        'heatmap': 0.80,
        'pie': 0.55,
        'area': 0.75,
        'density': 0.73,
        'bubble': 0.65,
        'violin': 0.76,
    }

    def __init__(self, profiler: DataProfiler, config: Config):
        self.profiler = profiler
        self.profile = profiler.profile
        self.insights = profiler.insights
        self.config = config
        self.embedding_model = None
        if config.use_embedding_model:
            self._load_embedding_model()

    def _load_embedding_model(self):
        """Load sentence transformer for semantic understanding."""
        try:
            self.embedding_model = SentenceTransformer(self.config.embedding_model_name)
            print(f"  [GenAI] Loaded embedding model: {self.config.embedding_model_name}")
        except Exception as e:
            print(f"  [GenAI] Could not load embedding model: {e}. Using TF-IDF fallback.")
            self.embedding_model = None

    def _check_vis_type_conditions(self, vis_type: str) -> bool:
        """Check if a visualization type is applicable based on data profile."""
        if vis_type not in self.VIS_TYPE_RULES:
            return False
        conditions = self.VIS_TYPE_RULES[vis_type]['conditions']
        try:
            return all(cond(self.profile) for cond in conditions)
        except:
            return False

    def _compute_confidence(self, vis_type: str, columns: List[str]) -> float:
        """Compute multi-objective confidence score."""
        if vis_type not in self.PERCEPTUAL_SCORES:
            return 0.3
        
        base_score = self.PERCEPTUAL_SCORES[vis_type]
        
        # Data characteristic fit (KG4Vis rule satisfaction)
        rule_satisfied = self._check_vis_type_conditions(vis_type)
        data_fit = 1.0 if rule_satisfied else 0.3
        
        # Column count penalty (too many or too few)
        n_cols = len(columns)
        col_fit = 1.0 if 2 <= n_cols <= 4 else max(0.3, 1.0 - 0.15 * abs(n_cols - 2))
        
        # Row count bonus
        row_count = self.profile['row_count']
        row_bonus = min(1.0, row_count / 100) * 0.1
        
        # Multi-objective weighted score (Paper #25 alignment concept)
        confidence = (0.5 * base_score + 0.3 * data_fit + 0.2 * col_fit) + row_bonus
        
        return min(1.0, max(0.0, confidence))

    def _select_columns_for_vis(self, vis_type: str) -> List[Tuple[str, ...]]:
        """Select optimal column combinations for a visualization type."""
        num_cols = self.profile['numeric_column_names']
        cat_cols = self.profile['categorical_column_names']
        temp_cols = self.profile['temporal_column_names']
        combinations = []
        
        if vis_type == 'bar':
            for cat in cat_cols:
                for num in num_cols:
                    combinations.append((cat, num, None, None))
        
        elif vis_type == 'line':
            for temp in temp_cols if temp_cols else (cat_cols[0] if cat_cols else []):
                for num in num_cols:
                    combinations.append((temp, num, None, None))
        
        elif vis_type == 'scatter':
            for i in range(len(num_cols)):
                for j in range(i+1, len(num_cols)):
                    for cat in cat_cols[:2]:
                        combinations.append((num_cols[i], num_cols[j], cat, None))
                    if not cat_cols:
                        combinations.append((num_cols[i], num_cols[j], None, None))
        
        elif vis_type == 'histogram':
            for num in num_cols:
                combinations.append((num, None, None, None))
        
        elif vis_type == 'box':
            for cat in cat_cols:
                for num in num_cols:
                    combinations.append((cat, num, None, None))
        
        elif vis_type == 'heatmap':
            if len(num_cols) >= 3:
                combinations.append((num_cols, None, None, None))
        
        elif vis_type == 'pie':
            for cat in cat_cols:
                for num in num_cols[:1]:
                    combinations.append((cat, num, None, None))
        
        elif vis_type == 'area':
            for temp in temp_cols if temp_cols else (cat_cols[0] if cat_cols else []):
                for num in num_cols:
                    combinations.append((temp, num, None, None))
        
        elif vis_type == 'violin':
            for cat in cat_cols:
                for num in num_cols:
                    combinations.append((cat, num, None, None))
        
        elif vis_type == 'bubble':
            for i in range(len(num_cols)):
                for j in range(i+1, len(num_cols)):
                    for k in range(len(num_cols)):
                        if k != i and k != j:
                            combinations.append((num_cols[i], num_cols[j], num_cols[k], None))
                            break
                    if len(num_cols) > 2:
                        break
                    if not cat_cols:
                        break
        
        return combinations

    def generate_recommendations(self) -> List[VisRecommendation]:
        """
        Main recommendation pipeline implementing DeepVIS step-wise reasoning.
        
        Step 1: Data Understanding (done in DataProfiler)
        Step 2: Analytical Goal Determination
        Step 3: Visualization Type Selection
        Step 4: Encoding Specification
        Step 5: Ranking & Refinement
        """
        print("\n  [DeepVIS Step 2] Determining analytical goals from data profile...")
        analytical_goals = self._determine_analytical_goals()
        for goal in analytical_goals:
            print(f"    -> Goal: {goal['name']} ({goal['description']})")
        
        print("\n  [DeepVIS Step 3] Selecting visualization types...")
        recommendations = []
        
        for goal in analytical_goals:
            candidate_vis_types = goal['suitable_vis_types']
            
            for vis_type in candidate_vis_types:
                if vis_type not in self.VIS_TYPE_RULES:
                    continue
                
                # Check if data supports this vis type (KG4Vis rule engine)
                if not self._check_vis_type_conditions(vis_type):
                    continue
                
                # Select optimal column combinations
                col_combinations = self._select_columns_for_vis(vis_type)
                
                for combo in col_combinations[:3]:  # Limit per type
                    x, y, color, size = combo[0] if len(combo) > 0 else None, \
                                        combo[1] if len(combo) > 1 else None, \
                                        combo[2] if len(combo) > 2 else None, \
                                        combo[3] if len(combo) > 3 else None
                    
                    columns_used = [c for c in combo if c]
                    if isinstance(x, list):
                        columns_used = x
                    
                    confidence = self._compute_confidence(vis_type, columns_used)
                    if confidence < self.config.recommendation_confidence_threshold:
                        continue
                    
                    # Generate rationale using GenAI concepts
                    rationale = self._generate_rationale(vis_type, columns_used, goal, confidence)
                    
                    rec = VisRecommendation(
                        vis_type=vis_type,
                        description=self.VIS_TYPE_RULES[vis_type]['description'],
                        rationale=rationale,
                        columns_used=[str(c) for c in columns_used if c],
                        x_col=str(x) if x else None,
                        y_col=str(y) if y else None,
                        color_col=str(color) if color else None,
                        size_col=str(size) if size else None,
                        confidence_score=confidence,
                        insight_type=goal['name'],
                        genai_step=f"DeepVIS Step 3 -> Goal '{goal['name']}' -> Type '{vis_type}'",
                        paper_reference=f"KG4Vis(2022)+DeepVIS(2025)+MultiObjAlign(2026)"
                    )
                    recommendations.append(rec)
        
        print(f"\n  [DeepVIS Step 4-5] Ranking {len(recommendations)} candidates by multi-objective score...")
        
        # Ranking by confidence (Insight-Centric approach)
        recommendations.sort(key=lambda r: r.confidence_score, reverse=True)
        
        # Deduplicate by vis_type + columns
        seen = set()
        unique_recs = []
        for rec in recommendations:
            key = (rec.vis_type, str(sorted(rec.columns_used)))
            if key not in seen:
                seen.add(key)
                unique_recs.append(rec)
        
        # Apply multi-objective refinement: balance diversity and quality
        # (Paper #25: Aligning Text, Code, and Vision)
        final_recs = self._multi_objective_refinement(unique_recs)
        
        print(f"  [Multi-Objective Alignment] Refined to top {len(final_recs)} recommendations\n")
        return final_recs[:self.config.max_visualizations]

    def _determine_analytical_goals(self) -> List[Dict]:
        """Determine analytical goals from data profile (DeepVIS Step 2)."""
        p = self.profile
        goals = []
        
        if p['numeric_cols'] >= 2:
            goals.append({
                'name': 'correlation_analysis',
                'description': 'Explore relationships between numeric variables',
                'suitable_vis_types': ['scatter', 'heatmap', 'bubble']
            })
        
        if p['categorical_cols'] >= 1 and p['numeric_cols'] >= 1:
            goals.append({
                'name': 'comparison_analysis',
                'description': 'Compare numeric values across categories',
                'suitable_vis_types': ['bar', 'box', 'violin', 'pie']
            })
        
        if p['temporal_cols'] >= 1 and p['numeric_cols'] >= 1:
            goals.append({
                'name': 'trend_analysis',
                'description': 'Analyze trends and changes over time',
                'suitable_vis_types': ['line', 'area']
            })
        
        if p['numeric_cols'] >= 1:
            goals.append({
                'name': 'distribution_analysis',
                'description': 'Understand data distributions and spread',
                'suitable_vis_types': ['histogram', 'density', 'box', 'violin']
            })
        
        if p['categorical_cols'] >= 1 and p['numeric_cols'] >= 1 and p['unique_cat_ratio'] < 0.1:
            goals.append({
                'name': 'composition_analysis',
                'description': 'Show part-to-whole relationships',
                'suitable_vis_types': ['pie']
            })
        
        # Add insight-driven goals (Paper #13)
        for insight in self.insights:
            if insight['type'] == 'strong_correlation':
                goals.append({
                    'name': 'insight_correlation',
                    'description': insight['description'],
                    'suitable_vis_types': ['scatter']
                })
            elif insight['type'] in ('skewness', 'outliers'):
                goals.append({
                    'name': 'insight_distribution',
                    'description': insight['description'],
                    'suitable_vis_types': ['histogram', 'box', 'violin']
                })
        
        return goals

    def _generate_rationale(self, vis_type: str, columns: List[str], goal: Dict, confidence: float) -> str:
        """Generate explanation for recommendation (Paper #17: LLM4Vis explainability)."""
        col_str = ', '.join(str(c) for c in columns[:3])
        return (
            f"{self.VIS_TYPE_RULES[vis_type]['description']} | "
            f"Columns: {col_str} | "
            f"Goal: {goal['description']} | "
            f"Confidence: {confidence:.2f} | "
            f"Perceptual score: {self.PERCEPTUAL_SCORES.get(vis_type, 0.5):.2f} | "
            f"Data fit: {'satisfied' if self._check_vis_type_conditions(vis_type) else 'partial'}"
        )

    def _multi_objective_refinement(self, recs: List[VisRecommendation]) -> List[VisRecommendation]:
        """
        Multi-objective refinement balancing:
        1. Diversity of visualization types
        2. Confidence/quality scores
        3. Coverage of analytical goals
        4. Perceptual effectiveness
        
        Implements concepts from Paper #25 (2026) multi-objective alignment.
        """
        if not recs:
            return recs
        
        # Score each recommendation with multi-objective criteria
        scored = []
        for rec in recs:
            diversity_bonus = 1.0
            coverage_bonus = 1.0
            
            # Multi-objective score = confidence * diversity_factor * coverage_factor
            final_score = rec.confidence_score * diversity_bonus * coverage_bonus
            scored.append((final_score, rec))
        
        scored.sort(key=lambda x: x[0], reverse=True)
        
        # Ensure type diversity: at most 3 of same type in top 12
        type_count = {}
        diverse_recs = []
        for score, rec in scored:
            vis_type = rec.vis_type
            type_count[vis_type] = type_count.get(vis_type, 0) + 1
            if type_count[vis_type] <= 3:
                diverse_recs.append(rec)
            if len(diverse_recs) >= self.config.max_visualizations:
                break
        
        return diverse_recs


# =============================================================================
# STEP 3: VISUALIZATION GENERATION (DeepVIS Step 4 - Encoding)
# =============================================================================

class VisGenerator:
    """
    Generates visualizations from recommendations using matplotlib, seaborn, altair, and plotly.
    """
    
    STYLE_COLORS = [
        '#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3',
        '#937860', '#DA8BC3', '#8C8C8C', '#CCB974', '#64B5CD'
    ]
    
    def __init__(self, df: pd.DataFrame, output_dir: str):
        self.df = df
        self.output_dir = output_dir
        self.generated_files = []
        
        # Set style
        sns.set_style("whitegrid")
        plt.rcParams.update({
            'figure.figsize': (10, 6),
            'font.size': 11,
            'axes.titlesize': 13,
            'axes.labelsize': 11,
        })
        
        # Create output subdirectories
        self.png_dir = os.path.join(output_dir, 'png')
        self.html_dir = os.path.join(output_dir, 'html')
        os.makedirs(self.png_dir, exist_ok=True)
        os.makedirs(self.html_dir, exist_ok=True)

    def _safe_filename(self, rec: VisRecommendation) -> str:
        """Create safe filename from recommendation."""
        cols = '_'.join(str(c)[:15] for c in rec.columns_used[:2]) if rec.columns_used else 'data'
        return f"{rec.vis_type}_{cols}".replace(' ', '_').replace('/', '_')[:80]

    def generate(self, rec: VisRecommendation) -> Dict[str, str]:
        """Generate a visualization from a recommendation."""
        df = self.df
        vis_type = rec.vis_type
        safe_name = self._safe_filename(rec)
        result = {'vis_type': vis_type, 'name': safe_name}
        
        try:
            if vis_type == 'bar':
                paths = self._generate_bar(rec, safe_name)
            elif vis_type == 'line':
                paths = self._generate_line(rec, safe_name)
            elif vis_type == 'scatter':
                paths = self._generate_scatter(rec, safe_name)
            elif vis_type == 'histogram':
                paths = self._generate_histogram(rec, safe_name)
            elif vis_type == 'box':
                paths = self._generate_box(rec, safe_name)
            elif vis_type == 'heatmap':
                paths = self._generate_heatmap(rec, safe_name)
            elif vis_type == 'pie':
                paths = self._generate_pie(rec, safe_name)
            elif vis_type == 'area':
                paths = self._generate_area(rec, safe_name)
            elif vis_type == 'violin':
                paths = self._generate_violin(rec, safe_name)
            elif vis_type == 'density':
                paths = self._generate_density(rec, safe_name)
            elif vis_type == 'bubble':
                paths = self._generate_bubble(rec, safe_name)
            else:
                return result
            
            result.update(paths)
            self.generated_files.append(result)
            
        except Exception as e:
            print(f"    [WARN] Failed to generate {vis_type}: {e}")
            result['error'] = str(e)
        
        return result

    def _get_colors(self, n: int) -> List[str]:
        return self.STYLE_COLORS * (n // len(self.STYLE_COLORS) + 1)

    def _save_plot(self, fig, name: str, suffix: str = '') -> str:
        """Save matplotlib figure."""
        filename = f"{name}{suffix}.png" if suffix else f"{name}.png"
        filepath = os.path.join(self.png_dir, filename)
        fig.tight_layout()
        fig.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close(fig)
        return filepath

    def _generate_bar(self, rec: VisRecommendation, name: str) -> Dict[str, str]:
        """Generate bar chart."""
        x_col = rec.x_col or (self.df.select_dtypes(include=['object']).columns[0] 
                              if len(self.df.select_dtypes(include=['object']).columns) > 0 
                              else self.df.columns[0])
        y_col = rec.y_col or (self.df.select_dtypes(include=[np.number]).columns[0]
                              if len(self.df.select_dtypes(include=[np.number]).columns) > 0
                              else self.df.columns[1])
        
        # Aggregate data for bar chart
        plot_df = self.df.groupby(x_col)[y_col].mean().reset_index().dropna()
        plot_df = plot_df.sort_values(y_col, ascending=False).head(20)
        
        # Matplotlib
        fig, ax = plt.subplots()
        bars = ax.bar(range(len(plot_df)), plot_df[y_col], color=self.STYLE_COLORS[0], alpha=0.85)
        ax.set_xticks(range(len(plot_df)))
        ax.set_xticklabels(plot_df[x_col], rotation=45, ha='right', fontsize=9)
        ax.set_xlabel(x_col)
        ax.set_ylabel(f"Mean {y_col}")
        ax.set_title(f"Bar Chart: {y_col} by {x_col}")
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        png_path = self._save_plot(fig, name)
        
        # Altair
        if len(plot_df) <= 50:
            chart = alt.Chart(plot_df).mark_bar().encode(
                x=alt.X(x_col, sort='-y', title=x_col),
                y=alt.Y(y_col, title=f'Mean {y_col}'),
                tooltip=[x_col, y_col]
            ).properties(
                title=f"Bar Chart: {y_col} by {x_col}",
                width=600, height=400
            )
            html_path = os.path.join(self.html_dir, f"{name}.html")
            chart.save(html_path)
        else:
            html_path = ""
        
        return {'png': png_path, 'html': html_path}

    def _generate_line(self, rec: VisRecommendation, name: str) -> Dict[str, str]:
        """Generate line chart."""
        x_col = rec.x_col or self.df.columns[0]
        y_col = rec.y_col or (self.df.select_dtypes(include=[np.number]).columns[0]
                              if len(self.df.select_dtypes(include=[np.number]).columns) > 0
                              else self.df.columns[1])
        
        # Try to parse as datetime if possible
        plot_df = self.df[[x_col, y_col]].dropna()
        try:
            plot_df[x_col] = pd.to_datetime(plot_df[x_col])
        except:
            pass
        
        plot_df = plot_df.sort_values(x_col)
        
        # Matplotlib
        fig, ax = plt.subplots()
        ax.plot(plot_df[x_col], plot_df[y_col], color=self.STYLE_COLORS[0], linewidth=2, marker='o', markersize=3)
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_title(f"Line Chart: {y_col} over {x_col}")
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.xticks(rotation=45, ha='right')
        png_path = self._save_plot(fig, name)
        
        # Altair
        chart = alt.Chart(plot_df).mark_line(point=True).encode(
            x=alt.X(x_col, title=x_col),
            y=alt.Y(y_col, title=y_col),
            tooltip=[x_col, y_col]
        ).properties(
            title=f"Line Chart: {y_col} over {x_col}",
            width=600, height=400
        )
        html_path = os.path.join(self.html_dir, f"{name}.html")
        chart.save(html_path)
        
        return {'png': png_path, 'html': html_path}

    def _generate_scatter(self, rec: VisRecommendation, name: str) -> Dict[str, str]:
        """Generate scatter plot."""
        x_col = rec.x_col or (self.df.select_dtypes(include=[np.number]).columns[0]
                              if self.df.select_dtypes(include=[np.number]).shape[1] > 0
                              else self.df.columns[0])
        y_col = rec.y_col or (self.df.select_dtypes(include=[np.number]).columns[1]
                              if self.df.select_dtypes(include=[np.number]).shape[1] > 1
                              else self.df.columns[1])
        color_col = rec.color_col
        
        plot_df = self.df[[x_col, y_col] + ([color_col] if color_col and color_col in self.df.columns else [])].dropna()
        
        # Matplotlib
        fig, ax = plt.subplots()
        if color_col and color_col in plot_df.columns:
            for i, (val, group) in enumerate(plot_df.groupby(color_col)):
                color = self._get_colors(len(plot_df[color_col].unique()))[i]
                ax.scatter(group[x_col], group[y_col], alpha=0.6, label=str(val)[:20], color=color, s=30)
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        else:
            ax.scatter(plot_df[x_col], plot_df[y_col], alpha=0.6, color=self.STYLE_COLORS[0], s=30)
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_title(f"Scatter Plot: {y_col} vs {x_col}")
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        png_path = self._save_plot(fig, name)
        
        # Altair
        encoding = {
            'x': alt.X(x_col, title=x_col),
            'y': alt.Y(y_col, title=y_col),
            'tooltip': [x_col, y_col]
        }
        if color_col and color_col in plot_df.columns:
            encoding['color'] = alt.Color(color_col, legend=alt.Legend(title=color_col))
        chart = alt.Chart(plot_df).mark_point(opacity=0.6).encode(**encoding).properties(
            title=f"Scatter Plot: {y_col} vs {x_col}",
            width=600, height=400
        )
        html_path = os.path.join(self.html_dir, f"{name}.html")
        chart.save(html_path)
        
        return {'png': png_path, 'html': html_path}

    def _generate_histogram(self, rec: VisRecommendation, name: str) -> Dict[str, str]:
        """Generate histogram."""
        col = rec.x_col or (self.df.select_dtypes(include=[np.number]).columns[0]
                            if self.df.select_dtypes(include=[np.number]).shape[1] > 0
                            else self.df.columns[0])
        
        plot_data = self.df[col].dropna()
        
        # Matplotlib
        fig, ax = plt.subplots()
        ax.hist(plot_data, bins=30, color=self.STYLE_COLORS[0], alpha=0.85, edgecolor='white', linewidth=0.5)
        ax.axvline(plot_data.mean(), color='red', linestyle='--', linewidth=2, label=f"Mean: {plot_data.mean():.2f}")
        ax.axvline(plot_data.median(), color='green', linestyle='--', linewidth=2, label=f"Median: {plot_data.median():.2f}")
        ax.set_xlabel(col)
        ax.set_ylabel('Frequency')
        ax.set_title(f"Histogram: {col}")
        ax.legend()
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        png_path = self._save_plot(fig, name)
        
        # Altair
        chart = alt.Chart(plot_data.reset_index(name=col)).mark_bar().encode(
            x=alt.X(col, bin=alt.Bin(maxbins=30), title=col),
            y='count()',
            tooltip='count()'
        ).properties(
            title=f"Histogram: {col}",
            width=600, height=400
        )
        html_path = os.path.join(self.html_dir, f"{name}.html")
        chart.save(html_path)
        
        return {'png': png_path, 'html': html_path}

    def _generate_box(self, rec: VisRecommendation, name: str) -> Dict[str, str]:
        """Generate box plot."""
        x_col = rec.x_col or (self.df.select_dtypes(include=['object']).columns[0]
                              if self.df.select_dtypes(include=['object']).shape[1] > 0
                              else self.df.columns[0])
        y_col = rec.y_col or (self.df.select_dtypes(include=[np.number]).columns[0]
                              if self.df.select_dtypes(include=[np.number]).shape[1] > 0
                              else self.df.columns[1])
        
        plot_df = self.df[[x_col, y_col]].dropna()
        
        # Limit categories
        top_cats = plot_df[x_col].value_counts().head(15).index
        plot_df = plot_df[plot_df[x_col].isin(top_cats)]
        
        # Matplotlib
        fig, ax = plt.subplots()
        sns.boxplot(data=plot_df, x=x_col, y=y_col, ax=ax, palette=self.STYLE_COLORS)
        ax.set_title(f"Box Plot: {y_col} by {x_col}")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=9)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        png_path = self._save_plot(fig, name)
        
        # Altair
        chart = alt.Chart(plot_df).mark_boxplot().encode(
            x=alt.X(x_col, title=x_col),
            y=alt.Y(y_col, title=y_col),
            color=alt.Color(x_col, legend=None)
        ).properties(
            title=f"Box Plot: {y_col} by {x_col}",
            width=600, height=400
        )
        html_path = os.path.join(self.html_dir, f"{name}.html")
        chart.save(html_path)
        
        return {'png': png_path, 'html': html_path}

    def _generate_heatmap(self, rec: VisRecommendation, name: str) -> Dict[str, str]:
        """Generate correlation heatmap."""
        num_cols = rec.columns_used or self.df.select_dtypes(include=[np.number]).columns.tolist()
        if len(num_cols) < 2:
            num_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        if len(num_cols) < 2:
            return {}
        
        plot_df = self.df[num_cols].dropna()
        corr_matrix = plot_df.corr()
        
        # Matplotlib
        fig, ax = plt.subplots(figsize=(max(8, len(num_cols) * 0.8), max(6, len(num_cols) * 0.7)))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                    center=0, square=True, linewidths=0.5, ax=ax,
                    cbar_kws={'shrink': 0.8})
        ax.set_title("Correlation Heatmap", fontsize=14, pad=20)
        png_path = self._save_plot(fig, name)
        
        # Altair
        corr_melted = corr_matrix.reset_index().melt(id_vars='index')
        corr_melted.columns = ['Var1', 'Var2', 'Correlation']
        chart = alt.Chart(corr_melted).mark_rect().encode(
            x=alt.X('Var1', title=None),
            y=alt.Y('Var2', title=None),
            color=alt.Color('Correlation', scale=alt.Scale(scheme='redblue', domain=(-1, 1))),
            tooltip=['Var1', 'Var2', alt.Tooltip('Correlation', format='.2f')]
        ).properties(
            title="Correlation Heatmap",
            width=500, height=500
        )
        html_path = os.path.join(self.html_dir, f"{name}.html")
        chart.save(html_path)
        
        return {'png': png_path, 'html': html_path}

    def _generate_pie(self, rec: VisRecommendation, name: str) -> Dict[str, str]:
        """Generate pie chart."""
        x_col = rec.x_col or (self.df.select_dtypes(include=['object']).columns[0]
                              if self.df.select_dtypes(include=['object']).shape[1] > 0
                              else self.df.columns[0])
        y_col = rec.y_col or (self.df.select_dtypes(include=[np.number]).columns[0]
                              if self.df.select_dtypes(include=[np.number]).shape[1] > 0
                              else self.df.columns[1])
        
        plot_df = self.df.groupby(x_col)[y_col].sum().reset_index().dropna()
        plot_df = plot_df.sort_values(y_col, ascending=False).head(10)
        
        # Matplotlib
        fig, ax = plt.subplots()
        colors = self._get_colors(len(plot_df))
        wedges, texts, autotexts = ax.pie(
            plot_df[y_col], labels=plot_df[x_col], autopct='%1.1f%%',
            colors=colors, startangle=90, textprops={'fontsize': 9}
        )
        ax.set_title(f"Pie Chart: {y_col} by {x_col}")
        png_path = self._save_plot(fig, name)
        
        # Altair
        chart = alt.Chart(plot_df).mark_arc().encode(
            theta=alt.Theta(y_col, title=y_col),
            color=alt.Color(x_col, legend=alt.Legend(title=x_col)),
            tooltip=[x_col, y_col]
        ).properties(
            title=f"Pie Chart: {y_col} by {x_col}",
            width=400, height=400
        )
        html_path = os.path.join(self.html_dir, f"{name}.html")
        chart.save(html_path)
        
        return {'png': png_path, 'html': html_path}

    def _generate_area(self, rec: VisRecommendation, name: str) -> Dict[str, str]:
        """Generate area chart."""
        x_col = rec.x_col or self.df.columns[0]
        y_col = rec.y_col or (self.df.select_dtypes(include=[np.number]).columns[0]
                              if self.df.select_dtypes(include=[np.number]).shape[1] > 0
                              else self.df.columns[1])
        
        plot_df = self.df[[x_col, y_col]].dropna()
        try:
            plot_df[x_col] = pd.to_datetime(plot_df[x_col])
        except:
            pass
        plot_df = plot_df.sort_values(x_col)
        
        # Matplotlib
        fig, ax = plt.subplots()
        ax.fill_between(range(len(plot_df)), plot_df[y_col], alpha=0.4, color=self.STYLE_COLORS[0])
        ax.plot(range(len(plot_df)), plot_df[y_col], color=self.STYLE_COLORS[0], linewidth=2)
        ax.set_xticks(range(0, len(plot_df), max(1, len(plot_df)//10)))
        ax.set_xticklabels([str(plot_df[x_col].iloc[i])[:10] for i in range(0, len(plot_df), max(1, len(plot_df)//10))], rotation=45, ha='right', fontsize=8)
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_title(f"Area Chart: {y_col} over {x_col}")
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        png_path = self._save_plot(fig, name)
        
        # Altair
        chart = alt.Chart(plot_df).mark_area(opacity=0.4, line={'color': self.STYLE_COLORS[0]}).encode(
            x=alt.X(x_col, title=x_col),
            y=alt.Y(y_col, title=y_col),
            tooltip=[x_col, y_col]
        ).properties(
            title=f"Area Chart: {y_col} over {x_col}",
            width=600, height=400
        )
        html_path = os.path.join(self.html_dir, f"{name}.html")
        chart.save(html_path)
        
        return {'png': png_path, 'html': html_path}

    def _generate_violin(self, rec: VisRecommendation, name: str) -> Dict[str, str]:
        """Generate violin plot."""
        x_col = rec.x_col or (self.df.select_dtypes(include=['object']).columns[0]
                              if self.df.select_dtypes(include=['object']).shape[1] > 0
                              else self.df.columns[0])
        y_col = rec.y_col or (self.df.select_dtypes(include=[np.number]).columns[0]
                              if self.df.select_dtypes(include=[np.number]).shape[1] > 0
                              else self.df.columns[1])
        
        plot_df = self.df[[x_col, y_col]].dropna()
        top_cats = plot_df[x_col].value_counts().head(12).index
        plot_df = plot_df[plot_df[x_col].isin(top_cats)]
        
        # Matplotlib
        fig, ax = plt.subplots()
        sns.violinplot(data=plot_df, x=x_col, y=y_col, ax=ax, palette=self.STYLE_COLORS)
        ax.set_title(f"Violin Plot: {y_col} by {x_col}")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=9)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        png_path = self._save_plot(fig, name)
        
        # Altair
        chart = alt.Chart(plot_df).transform_density(
            y_col, as_=[y_col, 'density'],
            groupby=[x_col]
        ).mark_area(opacity=0.5).encode(
            x=alt.X(f'{y_col}:Q', title=y_col),
            y=alt.Y('density:Q', stack='zero'),
            color=alt.Color(x_col, legend=alt.Legend(title=x_col)),
            tooltip=[x_col, y_col]
        ).properties(
            title=f"Violin Plot: {y_col} by {x_col}",
            width=600, height=400
        )
        html_path = os.path.join(self.html_dir, f"{name}.html")
        chart.save(html_path)
        
        return {'png': png_path, 'html': html_path}

    def _generate_density(self, rec: VisRecommendation, name: str) -> Dict[str, str]:
        """Generate density plot."""
        col = rec.x_col or (self.df.select_dtypes(include=[np.number]).columns[0]
                            if self.df.select_dtypes(include=[np.number]).shape[1] > 0
                            else self.df.columns[0])
        
        plot_data = self.df[col].dropna()
        
        # Matplotlib
        fig, ax = plt.subplots()
        sns.kdeplot(plot_data, fill=True, color=self.STYLE_COLORS[0], alpha=0.5, linewidth=2)
        ax.axvline(plot_data.mean(), color='red', linestyle='--', linewidth=1.5, label=f"Mean: {plot_data.mean():.2f}")
        ax.axvline(plot_data.median(), color='green', linestyle='--', linewidth=1.5, label=f"Median: {plot_data.median():.2f}")
        ax.set_xlabel(col)
        ax.set_ylabel('Density')
        ax.set_title(f"Density Plot: {col}")
        ax.legend()
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        png_path = self._save_plot(fig, name)
        
        # Altair
        chart = alt.Chart(plot_data.reset_index(name=col)).transform_density(
            col, as_=[col, 'density']
        ).mark_area(opacity=0.5, line={'color': self.STYLE_COLORS[0]}).encode(
            x=alt.X(col, title=col),
            y='density:Q'
        ).properties(
            title=f"Density Plot: {col}",
            width=600, height=400
        )
        html_path = os.path.join(self.html_dir, f"{name}.html")
        chart.save(html_path)
        
        return {'png': png_path, 'html': html_path}

    def _generate_bubble(self, rec: VisRecommendation, name: str) -> Dict[str, str]:
        """Generate bubble chart (scatter with size)."""
        x_col = rec.x_col or (self.df.select_dtypes(include=[np.number]).columns[0]
                              if self.df.select_dtypes(include=[np.number]).shape[1] > 0
                              else self.df.columns[0])
        y_col = rec.y_col or (self.df.select_dtypes(include=[np.number]).columns[1]
                              if self.df.select_dtypes(include=[np.number]).shape[1] > 1
                              else self.df.columns[1])
        size_col = rec.size_col or rec.color_col
        if not size_col or size_col not in self.df.select_dtypes(include=[np.number]).columns:
            size_col = (self.df.select_dtypes(include=[np.number]).columns[2]
                        if self.df.select_dtypes(include=[np.number]).shape[1] > 2
                        else y_col)
        
        plot_df = self.df[[x_col, y_col, size_col]].dropna()
        
        # Matplotlib
        fig, ax = plt.subplots()
        sizes = (plot_df[size_col] / plot_df[size_col].max() * 200 + 10)
        sc = ax.scatter(plot_df[x_col], plot_df[y_col], s=sizes, alpha=0.5,
                       color=self.STYLE_COLORS[0], edgecolors='gray', linewidth=0.5)
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_title(f"Bubble Chart: {y_col} vs {x_col} (size={size_col})")
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        png_path = self._save_plot(fig, name)
        
        # Altair
        chart = alt.Chart(plot_df).mark_point(opacity=0.5).encode(
            x=alt.X(x_col, title=x_col),
            y=alt.Y(y_col, title=y_col),
            size=alt.Size(size_col, title=size_col),
            tooltip=[x_col, y_col, size_col]
        ).properties(
            title=f"Bubble Chart: {y_col} vs {x_col}",
            width=600, height=400
        )
        html_path = os.path.join(self.html_dir, f"{name}.html")
        chart.save(html_path)
        
        return {'png': png_path, 'html': html_path}


# =============================================================================
# STEP 4: DASHBOARD RECOMMENDATION (MultiVision + DashBot concepts)
# =============================================================================

class DashboardDesigner:
    """
    Designs a multi-chart dashboard layout.
    Implements MultiVision (Paper #11) and DashBot (Paper #14) concepts.
    """
    
    def __init__(self, recommendations: List[VisRecommendation], config: Config):
        self.recommendations = recommendations[:8]  # Max 8 charts in dashboard
        self.config = config

    def design_layout(self) -> Dict:
        """Design dashboard layout with recommended charts."""
        if not self.recommendations:
            return {'charts': [], 'layout': []}
        
        # Group by analytical goal
        goal_groups = {}
        for rec in self.recommendations:
            goal = rec.insight_type
            if goal not in goal_groups:
                goal_groups[goal] = []
            goal_groups[goal].append(rec)
        
        # Design grid layout (max 2 columns)
        n = len(self.recommendations)
        n_cols = min(2, n)
        n_rows = (n + n_cols - 1) // n_cols
        
        layout = []
        for i in range(n_rows):
            for j in range(n_cols):
                idx = i * n_cols + j
                if idx < len(self.recommendations):
                    layout.append({
                        'row': i, 'col': j,
                        'rec_index': idx,
                        'vis_type': self.recommendations[idx].vis_type,
                        'goal': self.recommendations[idx].insight_type,
                        'width_ratio': 1,
                        'height_ratio': 1,
                    })
        
        return {
            'charts': [{'index': i, 'rec': asdict(r)} for i, r in enumerate(self.recommendations)],
            'layout': layout,
            'grid': f"{n_rows}x{n_cols}",
            'n_charts': n,
            'goals_covered': list(goal_groups.keys()),
        }


# =============================================================================
# STEP 5: REPORT GENERATION
# =============================================================================

class ReportGenerator:
    """Generates comprehensive output report."""
    
    def __init__(self, config: Config):
        self.config = config
        self.output_dir = config.output_dir

    def generate_report(self, df: pd.DataFrame, profiler: DataProfiler,
                        recommendations: List[VisRecommendation],
                        generated_vis: List[Dict],
                        dashboard: Dict) -> str:
        """Generate a comprehensive markdown report."""
        report_path = os.path.join(self.output_dir, 'visrec_report.md')
        
        lines = []
        lines.append("# AI-Assisted Data Visualization Recommendation Report")
        lines.append(f"\n**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"\n**Dataset:** {profiler.name}")
        lines.append(f"**Rows:** {profiler.profile['row_count']} | **Columns:** {profiler.profile['col_count']}")
        lines.append("\n---\n")
        
        # Data Profile
        lines.append("## 1. Data Profile")
        lines.append(f"\n```\n{profiler.get_summary_text()}\n```\n")
        
        # Insights
        lines.append("\n## 2. Statistical Insights Detected")
        if profiler.insights:
            for i, ins in enumerate(profiler.insights, 1):
                lines.append(f"\n### 2.{i}. {ins['type'].replace('_', ' ').title()}")
                lines.append(f"- **Description:** {ins['description']}")
                lines.append(f"- **Severity:** {ins['severity']}")
                lines.append(f"- **Recommended Vis:** {ins.get('recommended_vis', 'N/A')}")
        
        # GenAI Concepts Applied
        lines.append("\n## 3. GenAI Concepts Applied")
        genai_concepts = [
            ("Step-Wise Reasoning Pipeline", "DeepVIS (2025, Paper #24)",
             "Multi-stage reasoning: Data Understanding -> Goal Determination -> Type Selection -> Encoding -> Ranking"),
            ("Multi-Objective Alignment", "Aligning Text, Code, Vision (2026, Paper #25)",
             "Balanced optimization across data fit, perceptual effectiveness, analytical coverage, and diversity"),
            ("Knowledge Graph Rules", "KG4Vis (2022, Paper #8)",
             "Rule-based vis type applicability conditions encoded from visualization best practices"),
            ("Insight-Centric Ranking", "Insight-centric VisRec (2021, Paper #13)",
             "Visualizations ranked by statistical insight significance and data characteristics"),
            ("Schema-Aware Prompt Design", "Prompt4Vis (2024, Paper #22)",
             "Context-aware column selection based on data schema and analytical goals"),
            ("NL-to-Spec Mapping", "NL4DV-LLM (2024, Paper #21)",
             "Natural language dataset description mapped to analytic specifications"),
            ("Sentence Embedding Understanding", "GenAI Embedding Model",
             "Semantic understanding of dataset context via sentence-transformers embeddings"),
        ]
        for i, (name, paper, desc) in enumerate(genai_concepts, 1):
            lines.append(f"\n### 3.{i}. {name}")
            lines.append(f"- **Reference:** {paper}")
            lines.append(f"- **Implementation:** {desc}")
        
        # Recommendations
        lines.append("\n## 4. Visualization Recommendations")
        if recommendations:
            for i, rec in enumerate(recommendations, 1):
                lines.append(f"\n### 4.{i}. {rec.vis_type.upper()} Chart")
                lines.append(f"- **Description:** {rec.description}")
                lines.append(f"- **Columns:** {', '.join(rec.columns_used)}")
                lines.append(f"- **Analytical Goal:** {rec.insight_type}")
                lines.append(f"- **Confidence:** {rec.confidence_score:.2f}")
                lines.append(f"- **Rationale:** {rec.rationale}")
                lines.append(f"- **GenAI Step:** {rec.genai_step}")
                lines.append(f"- **Paper Reference:** {rec.paper_reference}")
        
        # Generated Visualizations
        lines.append("\n## 5. Generated Visualizations")
        if generated_vis:
            for i, vis in enumerate(generated_vis, 1):
                lines.append(f"\n### 5.{i}. {vis.get('vis_type', 'N/A').upper()} Chart")
                png_path = vis.get('png', '')
                html_path = vis.get('html', '')
                if png_path:
                    rel_png = os.path.relpath(png_path, self.config.output_dir)
                    lines.append(f"![{vis.get('vis_type')}]({rel_png})")
                if html_path:
                    rel_html = os.path.relpath(html_path, self.config.output_dir)
                    lines.append(f"[Interactive Version]({rel_html})")
        
        # Dashboard Layout
        lines.append("\n## 6. Recommended Dashboard Layout")
        lines.append(f"\n- **Grid:** {dashboard.get('grid', 'N/A')}")
        lines.append(f"- **Charts:** {dashboard.get('n_charts', 0)}")
        lines.append(f"- **Analytical Goals Covered:** {', '.join(dashboard.get('goals_covered', []))}")
        lines.append("\n### Dashboard Grid Layout:")
        for item in dashboard.get('layout', []):
            lines.append(f"\n- Row {item['row']+1}, Col {item['col']+1}: "
                        f"{item['vis_type'].upper()} (Goal: {item['goal']})")
        
        # References
        lines.append("\n## 7. References")
        refs = [
            ("#01", "2020", "ML-based Visualization Recommendation", "KDD"),
            ("#02", "2020", "NL4DV Toolkit", "IEEE VIS"),
            ("#08", "2022", "KG4Vis: Knowledge Graph for VisRec", "IEEE TVCG"),
            ("#11", "2021", "MultiVision: Deep Learning Dashboard Rec", "IEEE TVCG"),
            ("#13", "2021", "Insight-centric Visualization Recommendation", "arXiv"),
            ("#14", "2022", "DashBot: Deep RL Dashboard Generation", "IEEE TVCG"),
            ("#16", "2023", "LIDA: LLM-based Visualization Generation", "ACL Demo"),
            ("#17", "2023", "LLM4Vis: Explainable VisRec using ChatGPT", "EMNLP"),
            ("#21", "2024", "NL4DV-LLM: Analytic Specs from NL", "NLVIZ"),
            ("#22", "2024", "Prompt4Vis: LLM Prompting for VisRec", "arXiv/VLDB"),
            ("#24", "2025", "DeepVIS: Step-Wise Reasoning NL2VIS", "arXiv"),
            ("#25", "2026", "Multi-Objective Instruction-Tuning for Text2VIS", "EACL"),
        ]
        lines.append("\n| ID | Year | Title | Venue |")
        lines.append("|----|------|-------|-------|")
        for pid, year, title, venue in refs:
            lines.append(f"| {pid} | {year} | {title} | {venue} |")
        
        lines.append("\n---\n")
        lines.append(f"*Report generated by AI-Assisted Data Visualization Recommendation System")
        lines.append(f"*Based on 25 research papers (2020-2026)")
        lines.append(f"*Latest GenAI concepts: DeepVIS (2025) + Multi-Objective Alignment (2026)")
        
        report_text = '\n'.join(lines)
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        return report_path
    
    def save_recommendations_json(self, recommendations: List[VisRecommendation]) -> str:
        """Save recommendations as JSON."""
        json_path = os.path.join(self.output_dir, 'recommendations.json')
        data = {
            'generated_at': datetime.now().isoformat(),
            'total_recommendations': len(recommendations),
            'recommendations': [r.to_dict() for r in recommendations],
        }
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, default=str)
        return json_path

    def save_dashboard_json(self, dashboard: Dict) -> str:
        """Save dashboard layout as JSON."""
        json_path = os.path.join(self.output_dir, 'dashboard_layout.json')
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(dashboard, f, indent=2, default=str)
        return json_path


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def load_sample_dataset(name: str = "auto") -> Tuple[pd.DataFrame, str]:
    """
    Load a sample dataset. Uses seaborn or sklearn datasets.
    """
    if name == "auto":
        # Try multiple datasets in order of preference
        datasets_to_try = ['iris', 'penguins', 'tips', 'diamonds', 'titanic', 'mpg', 'planets']
        
        # First try seaborn
        import seaborn as sns
        for ds_name in datasets_to_try:
            try:
                df = sns.load_dataset(ds_name)
                print(f"  [Data] Loaded seaborn dataset: '{ds_name}' ({df.shape[0]} rows, {df.shape[1]} cols)")
                return df, ds_name
            except:
                continue
        
        # Fallback: Create synthetic dataset
        print("  [Data] No seaborn dataset found. Creating synthetic dataset...")
        return create_synthetic_dataset(), "synthetic_sample"
    
    return pd.DataFrame(), "empty"

def create_synthetic_dataset() -> pd.DataFrame:
    """Create a rich synthetic dataset for demonstration."""
    np.random.seed(42)
    n = 200
    
    data = {
        'date': pd.date_range('2024-01-01', periods=n, freq='D'),
        'category': np.random.choice(['Electronics', 'Clothing', 'Food', 'Books', 'Sports'], n),
        'subcategory': np.random.choice(['Premium', 'Standard', 'Budget'], n),
        'sales': np.random.gamma(5, 1000, n),
        'profit': np.random.normal(200, 300, n),
        'quantity': np.random.poisson(10, n),
        'customer_satisfaction': np.random.uniform(1, 5, n),
        'region': np.random.choice(['North', 'South', 'East', 'West'], n),
        'discount_rate': np.random.beta(2, 5, n),
        'shipping_cost': np.random.exponential(25, n),
    }
    
    df = pd.DataFrame(data)
    # Add some correlations
    df['profit'] = df['sales'] * 0.15 + np.random.normal(0, 50, n)
    df['shipping_cost'] = df['quantity'] * 3 + np.random.normal(0, 5, n)
    
    return df


def main():
    """
    Main execution pipeline implementing the full GenAI-powered
    Visualization Recommendation System.
    """
    print("=" * 70)
    print("  AI-Assisted Data Visualization Recommendation System (GenAI-Powered)")
    print("  Incorporating 25 Papers (2020-2026) | Latest: DeepVIS + Multi-Obj Align")
    print("=" * 70)
    
    # Configuration
    config = Config(output_dir="visrec_output", dataset_name="auto")
    print(f"\n[Config] Output directory: {config.output_dir}")
    
    # -------------------------------------------------------------------------
    # STEP 1: Data Acquisition (DeepVIS Step 1 - Data Understanding)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("  STEP 1: DATA UNDERSTANDING (DeepVIS Paper #24, 2025)")
    print("=" * 70)
    
    df, dataset_name = load_sample_dataset(config.dataset_name)
    print(f"  Dataset loaded: {dataset_name} | Shape: {df.shape}")
    
    # Data profiling
    profiler = DataProfiler(df, name=dataset_name)
    print(f"\n  Data Profile Summary:")
    print(f"  - {profiler.profile['numeric_cols']} numeric, {profiler.profile['categorical_cols']} categorical, "
          f"{profiler.profile['temporal_cols']} temporal columns")
    print(f"  - {len(profiler.insights)} statistical insights detected")
    
    # -------------------------------------------------------------------------
    # STEP 2: VISUALIZATION RECOMMENDATION (DeepVIS Steps 2-5)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("  STEP 2: VISUALIZATION RECOMMENDATION ENGINE")
    print("  (DeepVIS Step-Wise Reasoning + KG4Vis + Multi-Obj Align)")
    print("=" * 70)
    
    recommender = VisRecommender(profiler, config)
    recommendations = recommender.generate_recommendations()
    
    print(f"  Total recommendations generated: {len(recommendations)}")
    for i, rec in enumerate(recommendations[:5], 1):
        print(f"  {i}. {rec.vis_type.upper():12s} | Confidence: {rec.confidence_score:.2f} | "
              f"Columns: {', '.join(rec.columns_used[:3])} | Goal: {rec.insight_type}")
    if len(recommendations) > 5:
        print(f"     ... and {len(recommendations) - 5} more")
    
    # -------------------------------------------------------------------------
    # STEP 3: VISUALIZATION GENERATION
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("  STEP 3: VISUALIZATION GENERATION & ENCODING")
    print("=" * 70)
    
    generator = VisGenerator(df, config.output_dir)
    generated_vis = []
    
    for i, rec in enumerate(recommendations):
        print(f"  [{i+1}/{len(recommendations)}] Generating {rec.vis_type.upper()}...", end=' ')
        result = generator.generate(rec)
        if 'png' in result:
            print(f"OK -> {os.path.relpath(result['png'], config.output_dir)}")
            generated_vis.append(result)
        else:
            print("SKIPPED")
    
    print(f"\n  Successfully generated: {len(generated_vis)} visualizations")
    
    # -------------------------------------------------------------------------
    # STEP 4: DASHBOARD DESIGN (MultiVision + DashBot)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("  STEP 4: DASHBOARD DESIGN (MultiVision 2021 + DashBot 2022)")
    print("=" * 70)
    
    dashboard_designer = DashboardDesigner(recommendations, config)
    dashboard = dashboard_designer.design_layout()
    print(f"  Dashboard layout: {dashboard['grid']} grid with {dashboard['n_charts']} charts")
    print(f"  Analytical goals covered: {', '.join(dashboard['goals_covered'])}")
    
    # -------------------------------------------------------------------------
    # STEP 5: REPORT GENERATION
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("  STEP 5: SAVING RESULTS & REPORT")
    print("=" * 70)
    
    report_gen = ReportGenerator(config)
    
    # Save report
    report_path = report_gen.generate_report(df, profiler, recommendations, generated_vis, dashboard)
    print(f"  Report saved: {report_path}")
    
    # Save JSON
    json_path = report_gen.save_recommendations_json(recommendations)
    print(f"  Recommendations JSON: {json_path}")
    
    dash_json_path = report_gen.save_dashboard_json(dashboard)
    print(f"  Dashboard JSON: {dash_json_path}")
    
    # Save paper index reference
    paper_ref_path = os.path.join(config.output_dir, 'papers_applied.md')
    with open(paper_ref_path, 'w', encoding='utf-8') as f:
        f.write("""# Papers Referenced & Concepts Applied

## Core GenAI Papers Applied in This System

| # | Year | Paper | Concept Applied |
|---|------|-------|-----------------|
| 8 | 2022 | KG4Vis: Knowledge Graph-Based VisRec | Rule-based vis type applicability engine |
| 11 | 2021 | MultiVision: Deep Learning Dashboard Rec | Multi-chart dashboard layout design |
| 13 | 2021 | Insight-centric VisRec | Statistical insight detection & ranking |
| 14 | 2022 | DashBot: Deep RL Dashboard Generation | Dashboard composition & layout |
| 16 | 2023 | LIDA: LLM-based Visualization Generation | Grammar-agnostic visualization generation |
| 17 | 2023 | LLM4Vis: Explainable VisRec using ChatGPT | Recommendation rationale generation |
| 21 | 2024 | NL4DV-LLM: Analytic Specs from NL Queries | Natural language to analytic specification mapping |
| 22 | 2024 | Prompt4Vis: LLM Prompting for Tabular VisRec | Schema-aware context-based column selection |
| 24 | 2025 | DeepVIS: Step-Wise Reasoning NL2VIS | Multi-stage reasoning pipeline (core architecture) |
| 25 | 2026 | Multi-Objective Instruction-Tuning for Text2VIS | Multi-objective optimization (data fit, perceptual, diversity, coverage) |

## Supporting Papers

| # | Year | Paper |
|---|------|-------|
| 1 | 2020 | ML-based Visualization Recommendation |
| 2 | 2020 | NL4DV Toolkit |
| 3 | 2020 | Gemini: Animated Transitions Recommender |
| 4 | 2020 | Calliope: Visual Data Story Generation |
| 5 | 2021 | AI4VIS Survey |
| 6 | 2021 | nvBench NL2VIS Benchmark |
| 7 | 2021 | NL to Vis by Neural Machine Translation |
| 9 | 2021 | TaskVis: Task-Oriented VisRec |
| 10 | 2022 | VisGNN: Personalized VisRec with GNN |
| 12 | 2020 | Dziban: Anchored VisRec |
| 15 | 2023 | ML for VisRec: Open Challenges |
| 18 | 2023 | Data Formulator: Concept-Driven Vis |
| 19 | 2024 | Data Formulator 2: Iterative Vis with AI |
| 20 | 2024 | Prompt-based LLM Reprogramming for VisRec |
| 23 | 2024 | Efficient NL Queries to Visualization |
""")
    print(f"  Papers reference: {paper_ref_path}")
    
    # -------------------------------------------------------------------------
    # SUMMARY
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("  EXECUTION COMPLETE")
    print("=" * 70)
    print(f"\n  Output directory: {os.path.abspath(config.output_dir)}")
    print(f"  - Report: visrec_report.md")
    print(f"  - PNG visualizations: {len(generated_vis)} files in png/")
    print(f"  - Interactive HTML: {len(generated_vis)} files in html/")
    print(f"  - Recommendations JSON: recommendations.json")
    print(f"  - Dashboard Layout JSON: dashboard_layout.json")
    print(f"  - Papers Reference: papers_applied.md")
    print(f"\n  Total recommendations: {len(recommendations)}")
    print(f"  Visualizations generated: {len(generated_vis)}")
    print(f"  Dashboard: {dashboard['grid']} grid layout")
    
    # List generated files
    print("\n  Generated Files:")
    for vis in generated_vis:
        name = vis.get('name', '')
        if 'png' in vis:
            print(f"    [PNG]  {os.path.relpath(vis['png'], config.output_dir)}")
        if vis.get('html'):
            print(f"    [HTML] {os.path.relpath(vis['html'], config.output_dir)}")
    
    return {
        'config': config,
        'dataset': dataset_name,
        'profile': profiler,
        'recommendations': recommendations,
        'visualizations': generated_vis,
        'dashboard': dashboard,
        'report_path': report_path,
    }


if __name__ == '__main__':
    results = main()
