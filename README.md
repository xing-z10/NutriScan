# NutriScan: Does Depth Help Nutrition Estimation Generalize to Unseen Foods?

CS7150 Deep Learning term project · Na Yin, Xing Zhou

We predict calories, mass, fat, carbs and protein from one overhead photo of a dish, and test whether depth helps a model on foods it never saw in training (held-out category: fruit).

- Proposal: [`Proposal_Depth_Unseen_Foods - Na & Xing.pdf`](Proposal_Depth_Unseen_Foods%20-%20Na%20&%20Xing.pdf)
- Results: [`report/Results_EN.docx`](report/Results_EN.docx)

## Result

Depth makes the model more accurate, but it does not help it generalize to unseen food.

| Model | Calorie error, seen → unseen |
|---|---|
| A: photo | 18.4% → 27.4% |
| B: photo + depth (4th channel) | 18.3% → 29.0% |
| B+: photo + depth (two-branch fusion) | 16.6% → 26.4% |

## Project structure

```
src/            code (see below)
slurm/          job script for 18 training runs on the HPC
splits/         seen/unseen data split (fruit.json)
results/runs/   training outputs and analysis (tables, figures)
report/         results report
```

| Script | What it does |
|---|---|
| `make_splits.py` | Build the seen/unseen split |
| `download_n5k.py` | Download Nutrition5k photos and depth images |
| `preprocess.py` | Resize images and clean depth |
| `train.py` | Train one model (with `dataset.py`, `models.py`) |
| `evaluate.py` | Compute errors, gaps and confidence intervals |
| `plots.py`, `case_study.py` | Make the report figures |

## How to run

On the Explorer HPC, from the repo root, on a compute node:

```bash
# 1. Environment
module load anaconda3/2024.06
conda create --prefix=<env path> python=3.11 -y
source activate <env path>
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# 2. Data
python src/download_n5k.py --out ../nutriscan/raw
python src/preprocess.py --raw ../nutriscan/raw --out ../nutriscan/processed

# 3. Train (set BASE in slurm/run_phase1.sh first)
mkdir -p logs
sbatch --array=0-7 slurm/run_phase1.sh
sbatch --array=8-17 slurm/run_phase1.sh   # after the first batch, max 8 jobs submitted

# 4. Analyse
python src/evaluate.py --runs ../nutriscan/runs
python src/plots.py --runs ../nutriscan/runs
```

## Current Stage

### 1. How We Did It
- **Data:** Nutrition5k, about 3,500 cafeteria dishes. Each has an overhead photo, a depth image and weighed nutrition labels. We cleaned the data first: fixed depth units, removed broken files and zero labels, and grouped repeated scans of the same plate.
- **Split:** We held out fruit. The *unseen* model never sees fruit in training; the *seen* model sees half of the fruit dishes. Both training sets are the same size, and both are tested on the same other half (286 scans). We split by plate, so no plate is in both training and testing.
- **Models:** All three use an ImageNet-pretrained network to predict calories, mass, fat, carbs and protein.
  - A: photo only
  - B: photo + depth as a 4th input channel
  - B+: separate photo and depth branches, merged at the end
- **Training:** 3 models × 2 settings × 3 seeds = 18 runs on the HPC, for each held-out food (fruit, then egg).
- **Evaluation:** We measure how much worse each model gets on unseen fruit (the "gap") and whether depth makes the gap smaller. We also split the calorie error into portion (mass) and food type (calories per gram). All results have 95% confidence intervals.

### 2. Findings
**Depth makes the model more accurate, but it does not help it handle foods it has never seen.**
1. **Unseen food is harder.** Without fruit in training, calorie error rises by about 9 to 11 points for every model (photo only: 18.4% → 27.4%).
2. **Depth does not close the gap (RQ1).** Models with depth lose about the same accuracy on unseen fruit as the photo-only model.
3. **The gap comes from food type (RQ2).** On new food, the model mainly fails to tell calories per gram. This error is about twice the portion error, and depth cannot fix it.
4. **Depth helps portion size, if fused well.** B+ lowers mass error by about 2 to 3 points on seen and unseen fruit. B (depth as a 4th channel) hurts food recognition instead.
5. **Phase 2 is not needed.** If real depth does not help on unseen food, depth estimated from a photo is unlikely to.
6. **The findings hold for a second food (egg).** We repeated the experiment with egg as the held-out food. The gap is larger (calorie error +14.4 points for the photo-only model), depth again does not shrink it, and food-type error is again the main cause (about 2.5 times the portion error). Depth improves mass estimates even more here (B+: 4.2 points better on unseen egg). The test set is smaller (73 plates), so confidence intervals are wider.

| Held-out food | Test plates | Calorie gap, A | Depth effect, A vs B+ | Food-type gap / portion gap |
|---|---|---|---|---|
| Fruit | 165 | +8.9 | -0.9 [-3.3, 1.8] | 0.16 / 0.07 |
| Egg | 73 | +14.4 | +1.1 [-0.9, 3.0] | 0.21 / 0.09 |

### 3. Next Steps
1. Write the final report (results for fruit and egg already drafted).
2. Prepare the presentation with our figures.
