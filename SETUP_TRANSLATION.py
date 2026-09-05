"""
HausaTREx Translation Setup Guide
Step-by-step guide to creating the Hausa dataset.

Author: Bilal Mubarak Idris
"""

# ============================================================
# STEP 1: Get OpenAI API Key
# ============================================================
# 1. Go to https://platform.openai.com/api-keys
# 2. Sign in or create account
# 3. Click "Create new secret key"
# 4. Copy the key (starts with "sk-...")
# 5. Add credits ($5 is enough for ~5000 translations)

# ============================================================
# STEP 2: Set Your API Key
# ============================================================
# Replace YOUR_API_KEY below with your actual key

YOUR_API_KEY = "sk-..."  # <-- PASTE YOUR KEY HERE

# ============================================================
# STEP 3: Run This Script
# ============================================================
# Open terminal and run:
# cd "C:\Users\Bilal Mubarak Idris\Desktop\Search result papers\Knowing When Not to Answer Language-Aware Uncertainty and Verification for Reliable LLMs in Low-Resource Hausa\hausa_hd_abstention"
# python scripts/setup_translation.py

# ============================================================
# STEP 4: Validate Translations (You as Native Speaker)
# ============================================================
# After translation, run:
# python scripts/validate_hausatx.py --mode interactive
