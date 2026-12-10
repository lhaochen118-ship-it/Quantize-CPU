# Research master plan (CPU-only, NeurIPS 2027)

- `Quantization_CPU_NeurIPS_Breakthrough_Research_Master_Plan.pdf`: the merged plan (in Vietnamese), 92 pages.
  - Parts I–VI (sections 1–46): the selection-aware quantization plan.
  - Part VII (sections 47–56): its merge with Research Master Plan V1.0 ("Quantization Beyond Average Distortion"). Part VII records where the two plans agree and disagree, then gives the merged protocol, experiment mapping and gates. It supersedes sections 23, 29, 32, 34 and 42 where they differ.
  - Appendix: V1.0, unmodified (last 30 pages).
- `src/`: markdown sources (p0–p7), in order.
- `sims/`: Level-1 CPU simulations cited as `sim:<file>`. They import `qvs` from `experiments/vector_search/` on the `cpu-research` branch; set `QVS_PATH` to that directory.
- `build/`: CSS, render script and the original V1.0 PDF used for the appendix.

Rebuild:

```bash
cat src/p0_front.md src/p1_foundation.md src/p2_discovery.md src/p3_methods.md src/p4_experiments.md src/p5_neurips.md src/p6_handbook.md src/p7_merge.md > /tmp/master.md
pandoc /tmp/master.md -t html5 --standalone --toc --toc-depth=2 --css build/style.css --embed-resources -o /tmp/master.html
node build/render.js /tmp/master.html /tmp/main.pdf
python3 -c "from pypdf import PdfWriter; w=PdfWriter(); [w.append(f) for f in ['/tmp/main.pdf','build/v1_0_original.pdf']]; w.write('Quantization_CPU_NeurIPS_Breakthrough_Research_Master_Plan.pdf')"
```
