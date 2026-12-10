# Research master plan (CPU-only, NeurIPS 2027)

- `Quantization_CPU_NeurIPS_Breakthrough_Research_Master_Plan.pdf`: the full plan (in Vietnamese), Parts I–VI, 46 sections.
- `src/`: markdown sources (p0–p6), in order.
- `sims/`: Level-1 CPU simulations cited in the document as `sim:<file>`. They import `qvs` from `experiments/vector_search/` on the `cpu-research` branch; set `QVS_PATH` to that directory.
- `build/`: rebuild the PDF:

```bash
cat src/p0_front.md src/p1_foundation.md src/p2_discovery.md src/p3_methods.md src/p4_experiments.md src/p5_neurips.md src/p6_handbook.md > /tmp/master.md
pandoc /tmp/master.md -t html5 --standalone --toc --toc-depth=2 --css build/style.css --embed-resources -o /tmp/master.html
node build/render.js /tmp/master.html "$PWD/Quantization_CPU_NeurIPS_Breakthrough_Research_Master_Plan.pdf"
```
