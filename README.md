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
