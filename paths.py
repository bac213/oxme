# -*- coding: utf-8 -*-
"""Single source of truth for all OXME ML-factory paths (zero hardcoded legacy paths).

Environment overrides:
  OXME_ROOT      Root of the standalone ML repo (default: directory containing this file)
  OXME_APP_REPO  Optional sibling product app monorepo (default: <OXME_ROOT>/../rwkk)
"""
from __future__ import annotations

import os
from pathlib import Path

OXME_ROOT: Path = Path(os.environ.get("OXME_ROOT") or Path(__file__).resolve().parent).resolve()
APP_REPO: Path = Path(os.environ.get("OXME_APP_REPO") or (OXME_ROOT.parent / "rwkk")).resolve()

# --- Optional Sibling Product App Integration Points (set OXME_APP_REPO; read-only unless publishing) ---
APP_MODELS_DIR: Path = APP_REPO / "packages" / "agent-assets" / "models"
APP_RAG_PACK: Path = APP_REPO / "packages" / "agent-assets" / "subcircuits" / "distilled-rag-pack.json"
APP_EDA_CORE_DIR: Path = APP_REPO / "packages" / "eda-core"
APP_EDA_CLI_EXE: Path = APP_EDA_CORE_DIR / "target" / "release" / "eda-core-cli.exe"
APP_ORT_PYTHON: Path = APP_REPO / ".venv-ort" / "Scripts" / "python.exe"

# --- Models ---
MODELS_DIR: Path = OXME_ROOT / "models"
PROD_MODELS_MIRROR: Path = MODELS_DIR / "production"
BACKUP_20261222_DIR: Path = MODELS_DIR / "backup_20261222"
PARENT_CKPTS_DIR: Path = MODELS_DIR / "parent_ckpts"
NEXT5_RUNS_DIR: Path = MODELS_DIR / "next5_runs"
NEXT5_OUT_DIR: Path = NEXT5_RUNS_DIR / "out"
NEXT5_PGIX_DIR: Path = NEXT5_RUNS_DIR / "pgix_candidates"
NEXT5_BLIND200_CACHE: Path = NEXT5_RUNS_DIR / "blind200_cache"

# --- Next6 Runs (Structured Output Root) ---
NEXT6_RUNS_DIR: Path = MODELS_DIR / "next6_runs"
NEXT6_OUT_DIR: Path = NEXT6_RUNS_DIR / "out"
NEXT6_PGIX_DIR: Path = NEXT6_RUNS_DIR / "pgix_candidates"
NEXT6_BLIND200_CACHE: Path = NEXT6_RUNS_DIR / "blind200_cache"
NEXT6_LOGS_DIR: Path = NEXT6_RUNS_DIR / "logs"

BUNDLES_TMP_DIR: Path = OXME_ROOT / ".bundles_tmp"
NEXT6_BUNDLES_DIR: Path = BUNDLES_TMP_DIR / "next6"

# --- V4 Runs (Audited Pure-Permissive Dual-Track Output Root) ---
V4_RUNS_DIR: Path = MODELS_DIR / "v4_runs"
V4_OUT_DIR: Path = V4_RUNS_DIR / "out"
V4_APACHE2_PCB_OUT_DIR: Path = V4_RUNS_DIR / "out_apache2_pcb"
V4_APACHE2_PCB_LOGS_DIR: Path = V4_RUNS_DIR / "logs_apache2_pcb"
V4_PGIX_DIR: Path = V4_RUNS_DIR / "pgix_candidates"
V4_BLIND200_CACHE: Path = V4_RUNS_DIR / "blind200_cache"
V4_LOGS_DIR: Path = V4_RUNS_DIR / "logs"
V4_BUNDLES_DIR: Path = BUNDLES_TMP_DIR / "v4"

# --- V1.0.0 Clean-Cut Dual-License From-Scratch Base Suite ---
LEGACY_WEIGHTS_DIR: Path = OXME_ROOT / "legacy_weights"
V1_RUNS_DIR: Path = MODELS_DIR / "v1_runs"
V1_APACHE2_OUT_DIR: Path = V1_RUNS_DIR / "apache2"
V1_APACHE2_LOGS_DIR: Path = V1_RUNS_DIR / "logs_apache2"
V1_GPL3_OUT_DIR: Path = V1_RUNS_DIR / "gpl3"
V1_GPL3_LOGS_DIR: Path = V1_RUNS_DIR / "logs_gpl3"
V1_BUNDLES_DIR: Path = BUNDLES_TMP_DIR / "v1"
V5_RUNS_DIR: Path = V1_RUNS_DIR
V5_APACHE2_OUT_DIR: Path = V1_APACHE2_OUT_DIR
V5_APACHE2_LOGS_DIR: Path = V1_APACHE2_LOGS_DIR
V5_GPL3_OUT_DIR: Path = V1_GPL3_OUT_DIR
V5_GPL3_LOGS_DIR: Path = V1_GPL3_LOGS_DIR
V5_BUNDLES_DIR: Path = V1_BUNDLES_DIR

# --- Source Code ---
SRC_DIR: Path = OXME_ROOT / "src"
CORE_DIR: Path = SRC_DIR / "core"
CORE_SENSE_DIR: Path = CORE_DIR / "sense"
CORE_DRAFT_DIR: Path = CORE_DIR / "draft"
CORE_DRAFT_V3_SRC: Path = CORE_DRAFT_DIR / "v3_src"
CORE_DRAFT_SCH_LIB: Path = CORE_DRAFT_DIR / "sch_lib"
CORE_MACRO_DIR: Path = CORE_DIR / "macro"
CORE_MICRO_DIR: Path = CORE_DIR / "micro"
CORE_RAG_DIR: Path = CORE_DIR / "rag"
PIPELINES_DIR: Path = SRC_DIR / "pipelines"
NEXT6_PIPELINES_DIR: Path = PIPELINES_DIR / "next6"
V4_PIPELINES_DIR: Path = PIPELINES_DIR / "v4"
V5_PIPELINES_DIR: Path = PIPELINES_DIR / "v5"
DATA_OPS_DIR: Path = SRC_DIR / "data_ops"

# --- Datasets (Single Source of Truth) ---
DATASETS_DIR: Path = OXME_ROOT / "datasets"
DS_SENSE_DIR: Path = DATASETS_DIR / "sense"
DS_DRAFT_DIR: Path = DATASETS_DIR / "draft"
DS_DRAFT_JUDGE_DIR: Path = DATASETS_DIR / "draft_judge"
DS_MACRO_DIR: Path = DATASETS_DIR / "macro"
DS_MICRO_DIR: Path = DATASETS_DIR / "micro"
DS_MICRO_GRPO_DIR: Path = DS_MICRO_DIR / "grpo"
DS_MICRO_DAGGER_HIST_DIR: Path = DS_MICRO_DIR / "dagger_hist"
DS_MICRO_BENCHMARKS_DIR: Path = DS_MICRO_DIR / "benchmarks"
DS_RAG_DIR: Path = DATASETS_DIR / "rag"
DS_RAG_V3_OUT_DIR: Path = DS_RAG_DIR / "v3_outputs"
DS_RAW_CAD_DIR: Path = DATASETS_DIR / "raw_cad"

# --- Isolated v4 Project-Level Corpus (Zero-Chunking 1-Project-1-Session Annotation Factory) ---
V4_CORPUS_DIR: Path = DATASETS_DIR / "v4_project_corpus"
V4_WORKSPACES_DIR: Path = V4_CORPUS_DIR / "workspaces"
V4_ANNOTATIONS_DIR: Path = V4_CORPUS_DIR / "annotations"
V4_ANCHORS_DIR: Path = V4_CORPUS_DIR / "anchors"
V4_VAL_LOGS_DIR: Path = V4_CORPUS_DIR / "validation_logs"
V4_EXPORTS_DIR: Path = V4_CORPUS_DIR / "exports"
V4_ANNOT_SRC_DIR: Path = DATA_OPS_DIR / "v4_project_annot"
V4_GPL3_EXT_DIR: Path = DATASETS_DIR / "v4_gpl3_extension"

# --- Top-Level Dual-License Release Zones (Strict One-Way Isolation: apache2 -> gpl3 ONLY) ---
SCHEMAS_DIR: Path = OXME_ROOT / "schemas"
RELEASE_APACHE2_DIR: Path = OXME_ROOT / "apache2"
RELEASE_GPL3_DIR: Path = OXME_ROOT / "gpl3"

# --- Research ---
RESEARCH_DIR: Path = OXME_ROOT / "research"
PAPERS_DIR: Path = RESEARCH_DIR / "papers"
PAPER_NOTES_NEXT6_DIR: Path = RESEARCH_DIR / "paper_notes_next6"
REPORTS_DIR: Path = RESEARCH_DIR / "reports"
