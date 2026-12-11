# Multimodal Medical Image Segmentation & Epistemic Uncertainty Dashboard

Interactive clinical decision-support dashboard integrating a 2D Multimodal U-Net with Monte Carlo (MC) Dropout (`T >= 10` stochastic forward passes) to quantify and visualize pixel-wise predictive entropy.

## Key Results
- **Training Set:** 192 standardized 2D multimodal slices (4 MRI channels: FLAIR, T1, T1ce, T2)
- **Held-Out Test Set:** 48 slices
- **Mean Dice Similarity Coefficient (DSC):** `0.9952`

## How to Run

Your Multimodal Medical Image Segmentation & Epistemic Uncertainty Dashboard is live and working properly! Everything—including the held-out Dice score (0.995), interactive MC Dropout controls, and all four diagnostic panels—meets every project requirement.

Final Step: Push to GitHub & Submit Your Assignment

1. Stop the local server in your terminal by pressing Ctrl + C.
2. Add a clean README.md and initialize Git (keeping checkpoints/ so anyone reviewing your repository can run streamlit run app.py immediately):bash
cat << 'EOF' > README.md
# Multimodal Medical Image Segmentation & Epistemic Uncertainty Dashboard

Interactive clinical decision-support dashboard integrating a 2D Multimodal U-Net with Monte Carlo (MC) Dropout (`T >= 10` stochastic forward passes) to quantify and visualize pixel-wise predictive entropy.

## Key Results
- **Training Set:** 192 standardized 2D multimodal slices (4 MRI channels: FLAIR, T1, T1ce, T2)
- **Held-Out Test Set:** 48 slices
- **Mean Dice Similarity Coefficient (DSC):** `0.9952`

## How to Run
Use code with caution.
   bash pip install -r requirements.txt python train.py streamlit run app.py    
