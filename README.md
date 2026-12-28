# SVLensBench

Compare structural variant predictions on the same records. Select review lists using a fixed number of records or distinct loci, examine evidence on shared and method-specific selections, and score genotype calls including abstentions.

[Input contracts and model training](docs/guide.md)

## Install

Run these commands from a fresh checkout with Python 3.9 or later. Scoring uses the standard library. The optional training commands need NumPy and PyTorch.

```sh
python -m pip install .
python -m svlensbench --help
python -m svlensbench counts examples/pooled_counts.tsv
python -m svlensbench score genotype examples/genotype.tsv --methods A B --draws 1000
python -m svlensbench score review examples/review.tsv --methods A B --unit locus --gap 500 --slots 2
```

The small panels in these commands are synthetic. The counts example pools the same eight observations as the genotype example. Method A calls one of two heterozygotes correctly and leaves one observation uncalled. Pooled scores can differ from equal-sample means. For a real-data example, follow the Arabidopsis walkthrough below.

## Try the public Arabidopsis example

The [SurVIndel2 experiments repository](https://github.com/kensung-lab/survindel2_paper_experiments) provides Manta and DELLY calls for Alo-0. Download just these two files to a separate directory. On an offline machine, copy them over before running the last two commands.

```sh
base=https://raw.githubusercontent.com/kensung-lab/survindel2_paper_experiments/HEAD/callers-results/Alo-0
mkdir -p demo
curl -fL "$base/manta.DEL.vcf.gz" -o demo/manta.gz
curl -fL "$base/delly.DEL.vcf.gz" -o demo/delly.gz
python examples/plant.py demo/manta.gz demo/delly.gz > demo/panel.tsv
python -m svlensbench score review demo/panel.tsv --methods quality shorter --unit locus --gap 500 --fraction 0.05 > demo/review.json
```

The example uses passing deletions spanning at least 50 bases. It gives a Manta proposal a concordance label of 1 if any eligible DELLY proposal has both endpoints within 100 bases on the same chromosome. Multiple Manta calls may match the same DELLY call. The two ranking controls use Manta QUAL and negative deletion length. A low score requests review, so the second control prioritizes long deletions.

We obtained 2,327 scored proposals, 2,293 distinct breakpoint clusters and 114 review slots per ranking. The lists contained 24 and 20 unmatched proposals respectively. Inspect `samples.plant.scores` for the method results. This example measures agreement between callers. Independent evidence would be needed to determine which proposals require correction.

The generator prints SHA-256 digests of the input files to standard error. Our benchmark used these snapshots.

| Input | SHA-256 |
| --- | --- |
| Manta | `1d1c558fdc77454df4f567985e88573a59366b5b84dc2c6f3d3eeb16bc767e85` |
| DELLY | `07dfebe50d3f386333f327471f2b5650959ee5fadabe4ac3e67d7377b70c1ea4` |

## Choose the downstream question

| Task argument | Target | Method column | Main readout |
| --- | --- | --- | --- |
| `review` | Catalogue agreement for a fixed caller | Agreement score | AUROC and discordant records per 100 slots |
| `genotype` | Diploid dosage of a supplied allele | Genotype or no-call | Macro F1, heterozygote recall, false ALT rate |
| `presence` | Binary allele presence | Binary call or no-call | Balanced accuracy |
| `fusion` | Reported partner pairs versus matched controls | Logit | AUROC and optional pairing accuracy |
| `expression` | Expression outlier association | Association score | Average precision |
| `cnv` | Supplied coding CNV category | Positive-class score | AUROC |
| `repeat` | Repeat context at a supplied breakpoint | Repeat score | AUROC |
| `insertion` | Supplementary family or subfamily labels | Class or no-call | Macro F1 |

Run one analysis per panel and split. Keep the upstream calls and candidate set fixed. With `score`, every method uses the same sample–record keys. The output includes pairwise differences in column order. A positive difference means that the first method's value is larger. Smaller values are preferable for errors and abstentions.

## Train a head on frozen features

```sh
python -m pip install '.[train]'
python examples/toy_features.py demo/features
python -m svlensbench fit genotype demo/features/fit.npz demo/head.npz
python -m svlensbench predict demo/head.npz demo/features/apply.npz
python -m unittest discover -s tests -v
```

These commands fit a local model on synthetic feature arrays. The model interface accepts precomputed embeddings from a user-chosen checkpoint. The genotype readout implements the separate input projections and hidden layer used in the study. The other tasks expose a common retrainable classifier for controlled comparisons. Use the original programs to obtain specialist predictions. No pretrained model, aligner, upstream caller, human sequence or site-level human data are distributed here.

The results may contain input sample and record identifiers. Keep outputs, model files and logs in your own secure workspace. External software, data and model checkpoints retain their original terms.
