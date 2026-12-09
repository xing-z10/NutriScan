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
6. **The findings hold for a second food (egg).** Repeating the experiment with egg as the held-out food gives the same conclusions (see below).

### 3. Fruit vs. Egg
Both use the same code and the same calculation. Errors are compared in percent, because egg dishes have about twice the calories of fruit dishes (353 vs. 167 kcal on average).

| | Fruit | Egg |
|---|---|---|
| Test set | 286 scans, 165 plates | 160 scans, 73 plates |
| Calorie gap, A (unseen - seen) | +8.9 pts | +14.4 pts |
| Depth effect, A vs. B+ (calorie gap) | -0.9 [-3.3, 1.8] | +1.1 [-0.9, 3.0] |
| Food-type gap / portion gap, A | 0.16 / 0.07 | 0.21 / 0.09 |
| B+ vs. A, mass error on unseen food | 2.2 pts better | 4.2 pts better |

**Same in both:**
- Unseen food is clearly harder.
- Depth does not shrink the gap.
- The gap comes mostly from food type (calories per gram).
- B+ improves portion estimates and beats B.

**Different:**
- **Egg is harder.** Most egg dishes are breakfast plates with bacon and sausage. Holding out egg also removes most of these foods from training, so "unseen" covers more than egg alone.
- **Depth helps portion more on egg** (4.2 vs. 2.2 points for B+), and even B helps here.
- **Depth hurts food recognition more on egg.** Both B and B+ are significantly worse than A at calories per gram on unseen egg, which cancels their gain in mass.
- **Egg has a smaller test set** (73 vs. 165 plates), so its confidence intervals are wider.

### 4. This Branch's Experiment
**`exp4-categories`: More held-out categories (done).** With only fruit and egg held out, we cannot tell whether "depth does not close the gap" holds for other foods. This branch adds two more categories and reruns the main experiment (A, B, B+ x unseen/seen x 3 seeds = 18 runs per food). No code changes: only two new split files, made with the same rules (threshold 0.3, seed 42, all 11 checks pass).

| Held-out food | Ingredients | Test set | Test kcal/g | Train kcal/g |
|---|---|---|---|---|
| Fruit (done) | apple, berries, melons, ... | 286 scans, 165 plates | 0.57 | 1.22 |
| Egg (done) | egg whites, scrambled eggs, ... | 160 scans, 73 plates | 1.20 | 1.11 |
| Seafood | cod, fish, salmon, shrimp, tuna, tuna salad | 99 scans, 48 plates | 1.16 | 1.10 |
| Chicken | chicken, chicken breast/thighs, chicken salad, grilled chicken | 139 scans, 68 plates | 1.38 | 1.03 |

(kcal/g is the median per scan.)
- Chicken is denser than the training food while fruit is lighter, so together they test both directions.
- Seafood has the smallest test set (48 plates), so its confidence intervals will be wide.
- Few-shot and foundation runs are not repeated. The oracle analysis (exp 1, `src/oracle.py` from `exp1-oracle`) needs no training and was run on these predictions.

Results (calorie % error, seed-averaged, 95% plate bootstrap CI, * = CI excludes 0):

| Held-out food | Gap A | Gap B | Gap B+ | Depth effect A-B / A-B+ | B+ better than A on unseen |
|---|---|---|---|---|---|
| Fruit | +8.9 * | +10.7 * | +9.8 * | -1.8 / -0.9 | +1.0 |
| Egg | +14.4 * | +15.4 * | +13.3 * | -1.1 / +1.1 | +2.0 |
| Seafood | +0.4 | +3.6 * | +1.2 | -3.2 * / -0.8 | +2.6 * |
| Chicken | +5.8 * | +4.5 | +6.4 * | +1.3 / -0.6 | +3.6 * |

- **Depth never closes the gap.** The depth effect is not significantly positive for any of the four foods.
- **Unseen error is similar for all four foods** (A: 26.4-29.2%). The gaps differ because the seen error differs: seafood stays at 26.0% even when seen (only 95 seen scans, mixed dishes such as fish, shrimp and tuna salad), so its gap is near zero. A small gap here does not mean better generalization.
- **Where there is a gap, it still comes from food type.** On chicken the food-type gap is about twice the portion gap (log kcal/g 0.09 vs. log mass 0.04 for A), and the true-type oracle removes 58% (A) and 46% (B+) of the gap; the true-portion oracle removes none.
- **Depth does help accuracy on seafood and chicken,** in both settings: B+ beats A on unseen seafood (+2.6) and unseen chicken (+3.6), and by a similar amount on seen food (+3.4, +4.3). This is a portion gain, not better generalization. One possible reason it shows here but not on fruit and egg is their smaller food-type error on unseen food (log kcal/g 0.23-0.25 vs. 0.34-0.35); we have not tested this. B+ is still slightly worse than A at food type (log kcal/g, -0.03 on seafood).
- **Phase 2 trigger:** it fires for seafood and chicken, but the trigger only compares unseen errors and does not subtract the gain on seen food. Since the depth effect on the gap is not significant for any food, we still do not run Phase 2.
- **Caveats:** seafood has the smallest test set (48 plates); its B+ gain has a CI of [0.2, 5.0]. The egg breakfast-plate explanation is still untested.

Run on Explorer:
```bash
sbatch --export=ALL,CATEGORY=seafood slurm/run_phase1.sh
sbatch --export=ALL,CATEGORY=chicken slurm/run_phase1.sh
```

### 5. Next Steps
1. Add the four-food table to the final report and presentation.
2. Write the final report and prepare the presentation.
